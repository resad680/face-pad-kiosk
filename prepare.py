"""Step 1: download models (+ optionally LFW), build and hash split lists (C4), cache detections/crops.

    python prepare.py --only models lfw celeba lcc [--download-lfw] [--force-splits]
"""
import multiprocessing as mp
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import time

import _bootstrap  # noqa: F401
from fvpad.align import ARCFACE_DST, crop_square
from fvpad.config import base_parser, load_config
from fvpad.data import celeba_spoof as cs
from fvpad.data import lcc_fasd, lfw
from fvpad.detect import YuNetDetector, build_detector, pick_main_face
from fvpad.models import ensure_arcface, ensure_yunet
from fvpad.utils import (ensure_dir, imread, imwrite, read_lines, seed_everything, update_hashes,
                         write_lines)

class ProgressLog:
    """Plain progress lines (one per ~5%) - readable in Kaggle's log tab, unlike tqdm's \\r updates."""

    def __init__(self, total, name):
        self.total, self.name, self.n, self.t0 = total, name, 0, time.time()
        self.every = max(1, total // 20)
        print(f"{name}: {total} items", flush=True)

    def step(self):
        self.n += 1
        if self.n % self.every == 0 or self.n == self.total:
            el = time.time() - self.t0
            eta = el / self.n * (self.total - self.n)
            print(f"{self.name}: {self.n}/{self.total} ({100*self.n/self.total:.0f}%) "
                  f"elapsed {el/60:.1f} min, eta {eta/60:.1f} min", flush=True)


# ------------------------------------------------------------------ crop workers
_DET = None


def _init_worker(model_path, score, nms, max_side):
    global _DET
    import cv2
    cv2.setNumThreads(1)
    _DET = YuNetDetector(model_path, score, nms, max_side)


def _crop_job(job):
    src, dst, bb_root, bb_key, scale, size = job
    img = imread(src)
    if img is None:
        return dst, "unreadable"
    f = pick_main_face(_DET.detect(img), img.shape, "largest")
    if f is not None:
        bbox, source = f.bbox, "yunet"
    else:
        bbox = cs.read_bbox(bb_root, bb_key, img.shape) if bb_root else None
        source = "bbox_file"
        if bbox is None:                      # keep the sample (dropping it would bias the metrics)
            H, W = img.shape[:2]
            side = min(H, W) / scale
            bbox, source = np.array([(W - side) / 2, (H - side) / 2, side, side]), "full_image"
    imwrite(dst, crop_square(img, bbox, scale, size))
    return dst, source


def run_crops(cfg, jobs, workers):
    dc = cfg["detection"]
    yunet = str(ensure_yunet(cfg["paths"]["models_dir"]))
    todo = [j for j in jobs if not Path(j[1]).exists()]
    sources = {}
    if todo:
        # "spawn" (not fork): forking a parent that already ran OpenCV can deadlock the workers
        ctx = mp.get_context("spawn")
        log = ProgressLog(len(todo), "crops")
        with ctx.Pool(workers, initializer=_init_worker,
                      initargs=(yunet, dc["score_threshold"], dc["nms_threshold"], dc["max_side"])) as pool:
            for dst, src in pool.imap_unordered(_crop_job, todo, chunksize=32):
                sources[dst] = src
                log.step()
    return sources


# ------------------------------------------------------------------ steps
def step_models(cfg):
    md = cfg["paths"]["models_dir"]
    ensure_yunet(md)
    for m in [cfg["embedding"]["model"], *cfg["embedding"].get("ablation_models", [])]:
        ensure_arcface(md, m)


def download_lfw(cfg):
    d = ensure_dir(Path(cfg["paths"]["lfw_dir"]).parent)
    for name, url in lfw.LFW_URLS.items():
        dst = d / name
        if not dst.exists():
            print("downloading", url)
            urllib.request.urlretrieve(url, dst)
    if not Path(cfg["paths"]["lfw_dir"]).exists():
        with tarfile.open(d / "lfw.tgz") as t:
            t.extractall(d)


def step_lfw(cfg, force):
    sd, cache = Path(cfg["paths"]["splits_dir"]), ensure_dir(cfg["paths"]["cache_dir"])
    if force or not (sd / "lfw_view2_pairs.tsv").exists():
        pairs = lfw.load_pairs(cfg["paths"]["lfw_pairs"])
        write_lines(sd / "lfw_view2_pairs.tsv", [f"{a}\t{b}\t{s}\t{f}" for a, b, s, f in pairs])
        g, k, u = lfw.openset_protocol(cfg["paths"]["lfw_dir"], cfg["seed"])
        write_lines(sd / "lfw_openset_gallery.txt", g)
        write_lines(sd / "lfw_openset_known_probes.txt", k)
        write_lines(sd / "lfw_openset_unknown_probes.txt", u)
        print(f"LFW: 6000 pairs, gallery {len(g)}, known probes {len(k)}, unknown probes {len(u)}")
    det_file = cache / "lfw_det.npz"
    if det_file.exists() and not force:
        return
    det = build_detector("yunet", cfg)
    paths = [p for imgs in lfw.list_lfw(cfg["paths"]["lfw_dir"]).values() for p in imgs]
    root = Path(cfg["paths"]["lfw_dir"])
    bbox = np.zeros((len(paths), 4), np.float32)
    lmk = np.zeros((len(paths), 5, 2), np.float32)
    score = np.zeros(len(paths), np.float32)
    found = np.zeros(len(paths), bool)
    log = ProgressLog(len(paths), "detect LFW")
    for i, p in enumerate(paths):
        log.step()
        img = imread(root / p)
        f = pick_main_face(det.detect(img), img.shape, "center")
        if f is not None:
            bbox[i], lmk[i], score[i], found[i] = f.bbox, f.landmarks, f.score, True
        else:   # LFW faces are centred in the 250x250 frame: fall back to a centred template
            off = (np.array(img.shape[1::-1]) - 112) / 2
            bbox[i], lmk[i] = [off[0], off[1], 112, 112], ARCFACE_DST + off
    np.savez(det_file, paths=np.array(paths, dtype=object), bbox=bbox, lmk=lmk, score=score, detected=found)
    print(f"LFW detection rate (YuNet): {found.mean():.4f} ({(~found).sum()} fallbacks)")


def _manifest(path, rows):
    header = "crop\tlabel\ttype\tillum\tenv\tsubject\tsrc\tdet_source"
    write_lines(path, [header] + ["\t".join(str(v) for v in r) for r in rows])


def step_celeba(cfg, force, workers):
    sd, cache = Path(cfg["paths"]["splits_dir"]), Path(cfg["paths"]["cache_dir"])
    root = Path(cfg["paths"]["celeba_spoof_root"])
    c = cfg["celeba_spoof"]
    names = ["train", "val", "test"]
    if force or not all((sd / f"celeba_spoof_{n}.tsv").exists() for n in names):
        splits = cs.build_subset(root, c["n_train"], c["n_test"], c["val_subject_frac"],
                                 c["max_per_subject"], c["exclude_train_types"], cfg["seed"])
        for n, rows in zip(names, splits):
            write_lines(sd / f"celeba_spoof_{n}.tsv", ["\t".join(str(v) for v in r) for r in rows])
            print(f"CelebA-Spoof {n}: {len(rows)} images, {len({r[5] for r in rows})} subjects, "
                  f"attack ratio {np.mean([r[1] for r in rows]):.2f}")
    n_extra = int(c.get("n_train_extra", 0) or 0)
    if n_extra > 0:
        f_extra = sd / "celeba_spoof_train_extra.tsv"
        if not f_extra.exists():
            used = {l.split("\t")[5] for n in names for l in read_lines(sd / f"celeba_spoof_{n}.tsv")}
            rows = cs.build_extra(root, used, n_extra, c["max_per_subject"], c["exclude_train_types"], cfg["seed"])
            assert not ({r[5] for r in rows} & used), "extra subjects overlap existing splits"
            write_lines(f_extra, ["\t".join(str(v) for v in r) for r in rows])
            print(f"CelebA-Spoof train_extra: {len(rows)} images, {len({r[5] for r in rows})} new subjects "
                  f"(train/val/test files unchanged)")
        names = names + ["train_extra"]
    pc = cfg["pad"]
    for n in names:
        rows = [l.split("\t") for l in read_lines(sd / f"celeba_spoof_{n}.tsv")]
        jobs, out = [], []
        for i, (key, lab, t, il, en, subj) in enumerate(rows):
            rel = f"celeba_spoof/{n}/{i:06d}.jpg"
            jobs.append((str(root / key), str(cache / rel), str(root), key, pc["crop_scale"], pc["crop_size"]))
            out.append([rel, lab, t, il, en, subj, key])
        src = run_crops(cfg, jobs, workers)
        old = _old_sources(cache / f"celeba_spoof_{n}_crops.tsv")
        _manifest(cache / f"celeba_spoof_{n}_crops.tsv",
                  [r + [src.get(str(cache / r[0]), old.get(r[0], "cached"))] for r in out])


def _old_sources(path):
    if not path.exists():
        return {}
    return {l.split("\t")[0]: l.split("\t")[-1] for l in read_lines(path)[1:]}


def step_lcc(cfg, force, workers):
    sd, cache = Path(cfg["paths"]["splits_dir"]), Path(cfg["paths"]["cache_dir"])
    root = Path(cfg["paths"]["lcc_fasd_root"])
    if force or not (sd / "lcc_fasd_test.tsv").exists():
        rows = lcc_fasd.build_list(root, cfg["lcc_fasd"]["subsets"], cfg["lcc_fasd"]["max_images"], cfg["seed"])
        write_lines(sd / "lcc_fasd_test.tsv", [f"{r}\t{l}" for r, l in rows])
        print(f"LCC-FASD: {len(rows)} images, attack ratio {np.mean([l for _, l in rows]):.2f}")
    rows = [l.split("\t") for l in read_lines(sd / "lcc_fasd_test.tsv")]
    pc, jobs, out = cfg["pad"], [], []
    for i, (rel_src, lab) in enumerate(rows):
        rel = f"lcc_fasd/{i:06d}.jpg"
        jobs.append((str(root / rel_src), str(cache / rel), None, None, pc["crop_scale"], pc["crop_size"]))
        out.append([rel, lab, int(lab), -1, -1, "lcc", rel_src])
    src = run_crops(cfg, jobs, workers)
    old = _old_sources(cache / "lcc_fasd_test_crops.tsv")
    _manifest(cache / "lcc_fasd_test_crops.tsv",
              [r + [src.get(str(cache / r[0]), old.get(r[0], "cached"))] for r in out])


def main():
    p = base_parser(__doc__)
    p.add_argument("--only", nargs="*", default=["models", "lfw", "celeba", "lcc"])
    p.add_argument("--download-lfw", action="store_true")
    p.add_argument("--force-splits", action="store_true", help="regenerate split lists (breaks C4 hashes!)")
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    seed_everything(cfg["seed"])
    workers = a.workers or cfg["compute"]["num_workers"]
    ensure_dir(cfg["paths"]["splits_dir"])
    if "models" in a.only:
        step_models(cfg)
    if a.download_lfw:
        download_lfw(cfg)
    if "lfw" in a.only:
        step_lfw(cfg, a.force_splits)
    if "celeba" in a.only:
        step_celeba(cfg, a.force_splits, workers)
    if "lcc" in a.only:
        step_lcc(cfg, a.force_splits, workers)
    for line in update_hashes(cfg["paths"]["splits_dir"]):
        print(line)
    print("Commit splits/ (incl. SHA256SUMS) BEFORE any tuning (C4).")


if __name__ == "__main__":
    main()
