"""LCC-FASD: unseen cross-dataset test set (never used for training or tuning)."""
from pathlib import Path

import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def build_list(root, subsets, max_images=None, seed=0):
    root = Path(root)
    dirs = []
    for s in subsets or []:
        hits = [root / s] if (root / s).exists() else [p for p in root.rglob(s) if p.is_dir()]
        dirs.extend(hits[:1])
    if not dirs:
        dirs = [root]
    rows = []
    for d in dirs:
        for p in sorted(d.rglob("*")):
            if p.suffix.lower() not in IMG_EXT:
                continue
            parts = [x.lower() for x in p.relative_to(root).parts[:-1]]
            if "real" in parts:
                lab = 0
            elif "spoof" in parts:
                lab = 1
            else:
                continue
            rows.append((p.relative_to(root).as_posix(), lab))
    rows = sorted(set(rows))
    if max_images and len(rows) > max_images:
        idx = np.random.RandomState(seed).choice(len(rows), max_images, replace=False)
        rows = [rows[i] for i in sorted(idx)]
    return rows
