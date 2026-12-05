"""Small shared helpers: seeding, hashing of split files, image IO, timing."""
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import cv2
import numpy as np


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dir(p):
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def imread(path):
    """Unicode-safe cv2.imread (Windows paths with non-ASCII characters)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite(path, img, quality=95):
    path = Path(path)
    ensure_dir(path.parent)
    ext = (path.suffix or ".jpg").lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError(f"cannot encode {path}")
    buf.tofile(str(path))


def write_lines(path, lines):
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for line in lines:
            f.write(line + "\n")


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f if l.strip()]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_files(splits_dir):
    d = Path(splits_dir)
    return sorted(p for p in d.iterdir() if p.suffix in {".txt", ".tsv"})


def update_hashes(splits_dir):
    """Write splits/SHA256SUMS (C4). Commit this file before any tuning."""
    lines = [f"{sha256_file(p)}  {p.name}" for p in split_files(splits_dir)]
    write_lines(Path(splits_dir) / "SHA256SUMS", lines)
    return lines


def verify_hashes(splits_dir, strict=True):
    sums = Path(splits_dir) / "SHA256SUMS"
    if not sums.exists():
        msg = f"[C4] {sums} not found - run prepare.py first."
        if strict:
            raise FileNotFoundError(msg)
        print("WARNING:", msg)
        return False
    bad = []
    for line in read_lines(sums):
        digest, name = line.split("  ", 1)
        p = Path(splits_dir) / name
        if not p.exists() or sha256_file(p) != digest:
            bad.append(name)
    if bad:
        msg = f"[C4] split files changed since hashing: {bad}"
        if strict:
            raise RuntimeError(msg)
        print("WARNING:", msg)
        return False
    return True


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def save_json(path, obj):
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def latency_stats(times_ms):
    t = np.asarray(times_ms, dtype=np.float64)
    return {"n": int(t.size), "mean_ms": float(t.mean()), "p95_ms": float(np.percentile(t, 95)),
            "fps_from_mean": float(1000.0 / t.mean())}


def hardware_info():
    info = {"platform": platform.platform(), "processor": platform.processor(),
            "cpu_count": os.cpu_count(), "python": platform.python_version()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    return info


def resolve_device(cfg):
    dev = cfg["compute"].get("device", "auto")
    if dev == "auto":
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return dev


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.ms = (time.perf_counter() - self.t0) * 1000.0
