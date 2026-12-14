"""F4(b) CNN fine-tuned on CelebA-Spoof crops (binary: attack vs bona fide)."""
import io
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ..data.celeba_spoof import SPOOF_TYPES
from ..utils import ensure_dir, load_json, save_json
from .metrics import choose_threshold, eer, pad_metrics

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_model(backbone, pretrained=True):
    w = "DEFAULT" if pretrained else None
    if backbone in ("mobilenet_v3_large", "mobilenet_v3_small"):
        m = getattr(tvm, backbone)(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
    elif backbone == "resnet18":
        m = tvm.resnet18(weights=w)
        m.fc = nn.Linear(m.fc.in_features, 1)
    else:
        raise ValueError(backbone)
    return m


class RandomJPEG:
    """Re-compression augmentation: kiosk cameras and phone uploads are JPEG-compressed."""

    def __init__(self, p=0.3, quality=(40, 95)):
        self.p, self.q = p, quality

    def __call__(self, img):
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=random.randint(*self.q))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class WebcamSim:
    """v3: simulate a cheap kiosk webcam / phone camera (dark or backlit scene, sensor noise, low resolution,
    colour cast, heavy JPEG). Applied to live AND attack images alike, so "degraded" never means "live"."""

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        a = np.asarray(img).astype(np.float32) / 255.0
        if random.random() < 0.6:                                   # low light: gamma > 1 darkens, plus gain
            a = a ** random.uniform(1.0, 2.2) * random.uniform(0.45, 1.0)
        if random.random() < 0.4:                                   # white-balance / colour cast
            a = a * np.array([random.uniform(0.85, 1.15) for _ in range(3)], np.float32)
        h, w = a.shape[:2]
        if random.random() < 0.5:                                   # low-res sensor: downscale then upscale
            f = random.uniform(0.3, 0.7)
            small = cv2.resize(a, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
            a = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        if random.random() < 0.5:                                   # sensor noise (stronger in the dark)
            a = a + np.random.normal(0, random.uniform(0.01, 0.05), a.shape).astype(np.float32)
        img = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
        return RandomJPEG(0.7, (25, 80))(img)


def make_transform(size, train, webcam_p=0.0):
    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(),
            T.RandomApply([T.ColorJitter(0.3, 0.3, 0.3, 0.03)], p=0.8),
            T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.2),
            RandomJPEG(0.3),
            *([WebcamSim(webcam_p)] if webcam_p > 0 else []),
            T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])


class CropDataset(Dataset):
    def __init__(self, paths, labels, tf):
        self.paths, self.labels, self.tf = [str(p) for p in paths], list(labels), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), torch.tensor(float(self.labels[i]))


@torch.no_grad()
def predict_loader(model, loader, device, tta_flip=False):
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        p = torch.sigmoid(model(x).float())
        if tta_flip:
            p = (p + torch.sigmoid(model(torch.flip(x, dims=[3])).float())) / 2
        out.append(p.squeeze(1).cpu().numpy())
    return np.concatenate(out)


def predict_paths(model, paths, size, device, batch_size=128, num_workers=4, tta_flip=False):
    dl = DataLoader(CropDataset(paths, [0] * len(paths), make_transform(size, False)),
                    batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return predict_loader(model, dl, device, tta_flip)


def type_balanced_weights(labels, types, type_weights=None):
    """Half of the sampling mass on bona fide, the other half split over attack types: equally by default,
    or in proportion to `type_weights` ({"pc": 3.0, ...}; missing types weigh 1.0) — v3 screen-replay focus."""
    labels, types = np.asarray(labels).astype(int), np.asarray(types).astype(int)
    tw = {k: float(v) for k, v in (type_weights or {}).items()}
    w = np.zeros(len(labels), np.float64)
    live = labels == 0
    w[live] = 0.5 / max(live.sum(), 1)
    att_types = np.unique(types[~live])
    mass = {int(t): tw.get(SPOOF_TYPES.get(int(t), str(t)), 1.0) for t in att_types}
    total = sum(mass.values())
    for t in att_types:
        m = (~live) & (types == t)
        w[m] = 0.5 * mass[int(t)] / (total * m.sum())
    return w


def train_cnn(cfg, train_paths, train_labels, val_paths, val_labels, device, train_types=None, val_types=None):
    c = cfg["pad"]["cnn"]
    out_dir = ensure_dir(Path(cfg["paths"]["models_dir"]) / "pad")
    size, nw = c["input_size"], cfg["compute"]["num_workers"]
    balance, tta = bool(c.get("balance_types", False)), bool(c.get("tta_flip", False))
    type_weights = c.get("type_weights") or {}
    webcam_p = float(c.get("webcam_aug", 0.0) or 0.0)
    smooth = float(c.get("label_smoothing", 0.0) or 0.0)
    select_by = c.get("select_by", "eer")              # eer | acer_iso (worst-type APCER, validation only)
    if select_by not in ("eer", "acer_iso"):
        raise ValueError(select_by)
    if select_by == "acer_iso" and val_types is None:
        raise ValueError("select_by=acer_iso needs the spoof type of every validation image")
    rule, tgt = cfg["pad"]["threshold_rule"], cfg["pad"]["bpcer_target"]
    g = torch.Generator()
    g.manual_seed(cfg["seed"])
    ds = CropDataset(train_paths, train_labels, make_transform(size, True, webcam_p))
    if balance:
        if train_types is None:
            raise ValueError("balance_types needs the spoof type of every training image")
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.as_tensor(type_balanced_weights(train_labels, train_types, type_weights)), num_samples=len(ds),
            replacement=True, generator=g)
        tr = DataLoader(ds, batch_size=c["batch_size"], sampler=sampler, num_workers=nw, drop_last=True,
                        pin_memory=device == "cuda")
    else:
        tr = DataLoader(ds, batch_size=c["batch_size"], shuffle=True, num_workers=nw, drop_last=True,
                        pin_memory=device == "cuda", generator=g)
    va = DataLoader(CropDataset(val_paths, val_labels, make_transform(size, False)),
                    batch_size=c["batch_size"] * 2, shuffle=False, num_workers=nw)
    model = build_model(c["backbone"]).to(device)
    y = np.asarray(train_labels)
    ratio = 1.0 if balance else (y == 0).sum() / max((y == 1).sum(), 1)   # sampler already balances
    pos_weight = torch.tensor(ratio, device=device, dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c["epochs"] * len(tr))
    use_amp = bool(c["amp"]) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0, best, history = time.time(), None, []
    for epoch in range(c["epochs"]):
        model.train()
        losses = []
        for x, t in tr:
            x, t = x.to(device, non_blocking=True), t.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if smooth > 0:                                   # v3: soft targets -> less saturated scores
                t = t * (1 - smooth) + 0.5 * smooth
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = crit(model(x).squeeze(1), t)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        s = predict_loader(model, va, device, tta)
        v_eer, v_thr = eer(s, val_labels)
        m = pad_metrics(s, val_labels, v_thr)
        minutes = (time.time() - t0) / 60
        rec = {"epoch": epoch + 1, "loss": float(np.mean(losses)), "val_eer": v_eer,
               "val_acer": m["acer"], "minutes": minutes}
        if val_types is not None:                            # validation per-type APCER at the deployed rule
            mv = pad_metrics(s, val_labels, choose_threshold(s, val_labels, rule, tgt), val_types, SPOOF_TYPES)
            rec.update(val_bpcer=mv["bpcer"], val_apcer_max_pai=mv["apcer_max_pai"],
                       val_acer_iso=mv["acer_iso_max"],
                       val_apcer_per_type={k: v["apcer"] for k, v in mv["apcer_per_type"].items()})
        history.append(rec)
        print(history[-1])
        key = rec["val_acer_iso"] if select_by == "acer_iso" else v_eer
        if best is None or key < best:
            best = key
            torch.save({"backbone": c["backbone"], "input_size": size, "state_dict": model.state_dict(),
                        "epoch": epoch + 1, "val_eer": v_eer, "tta_flip": tta, "balance_types": balance,
                        "select_by": select_by, "select_value": key,
                        "n_train": len(train_paths)}, out_dir / "cnn_best.pt")
        if minutes > c["max_gpu_minutes"]:
            print(f"stopping: GPU budget of {c['max_gpu_minutes']} min reached")
            break
    minutes = (time.time() - t0) / 60
    log_path = Path(cfg["paths"]["results_dir"]) / "compute_log.json"
    log = load_json(log_path, {})
    log["pad_cnn"] = {"device": device, "n_train": len(train_paths), "balance_types": balance, "tta_flip": tta, "gpu_minutes" if device == "cuda" else "cpu_minutes": minutes,
                      "type_weights": type_weights, "webcam_aug": webcam_p, "label_smoothing": smooth,
                      "select_by": select_by, "best_epoch_value": best,
                      "history": history,
                      "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None}
    save_json(log_path, log)
    return history


class PadCNN:
    """Inference wrapper for in-memory BGR crops (kiosk)."""

    def __init__(self, ckpt_path, device="cpu"):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.model = build_model(ck["backbone"], pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval().to(device)
        self.size, self.device = ck["input_size"], device
        self.tta = bool(ck.get("tta_flip", False))
        self.mean = torch.tensor(MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(STD).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, crops_bgr, batch=64):
        out = []
        for i in range(0, len(crops_bgr), batch):
            arr = np.stack([cv2.resize(c, (self.size, self.size))[:, :, ::-1] for c in crops_bgr[i:i + batch]])
            x = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
            x = ((x - self.mean) / self.std).to(self.device)
            p = torch.sigmoid(self.model(x))
            if self.tta:
                p = (p + torch.sigmoid(self.model(torch.flip(x, dims=[3])))) / 2
            out.append(p.squeeze(1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)
