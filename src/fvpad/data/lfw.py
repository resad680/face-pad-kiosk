"""LFW: View 2 pairs, attributes (Kumar et al.) and the open-set protocol defined in the brief."""
import csv
from pathlib import Path

import numpy as np

from ..utils import read_lines

LFW_URLS = {
    "lfw.tgz": "https://vis-www.cs.umass.edu/lfw/lfw.tgz",
    "pairs.txt": "https://vis-www.cs.umass.edu/lfw/pairs.txt",
    "lfw_attributes.txt": "https://www.cs.columbia.edu/CAVE/databases/pubfig/download/lfw_attributes.txt",
}


def lfw_rel(name, num):
    return f"{name}/{name}_{int(num):04d}.jpg"


def parse_rel(rel):
    name, num = Path(rel).stem.rsplit("_", 1)
    return name, int(num)


def load_pairs(pairs_path):
    """Returns [(rel1, rel2, issame, fold)] for the 6,000 View 2 pairs (10 folds)."""
    p = Path(pairs_path)
    if p.suffix.lower() == ".csv":
        pairs = _load_pairs_csv(p)
    else:
        lines = read_lines(p)
        n_folds, n = [int(v) for v in lines[0].split()[:2]]
        pairs, i = [], 1
        for fold in range(n_folds):
            for _ in range(n):
                name, a, b = lines[i].split()
                pairs.append((lfw_rel(name, a), lfw_rel(name, b), 1, fold))
                i += 1
            for _ in range(n):
                n1, a, n2, b = lines[i].split()
                pairs.append((lfw_rel(n1, a), lfw_rel(n2, b), 0, fold))
                i += 1
    for f in range(10):
        pos = sum(1 for p_ in pairs if p_[3] == f and p_[2] == 1)
        if pos != 300:
            raise ValueError(f"fold {f} has {pos} positive pairs (expected 300) - check pairs file order")
    return pairs


def _load_pairs_csv(p):
    """Kaggle's pairs.csv keeps the pairs.txt order: matched rows have 3 fields, mismatched 4."""
    rows = []
    with open(p, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            row = [c.strip() for c in row if c.strip()]
            if row:
                rows.append(row)
    if len(rows) != 6000:
        raise ValueError(f"expected 6000 pairs, got {len(rows)}")
    pairs = []
    for k, row in enumerate(rows):
        fold = k // 600
        if len(row) == 3:
            pairs.append((lfw_rel(row[0], row[1]), lfw_rel(row[0], row[2]), 1, fold))
        elif len(row) == 4:
            pairs.append((lfw_rel(row[0], row[1]), lfw_rel(row[2], row[3]), 0, fold))
        else:
            raise ValueError(f"bad pairs.csv row {row}")
    return pairs


def list_lfw(lfw_dir):
    """{identity: [rel paths]} sorted."""
    out = {}
    for d in sorted(Path(lfw_dir).iterdir()):
        if d.is_dir():
            imgs = sorted(f"{d.name}/{p.name}" for p in d.glob("*.jpg"))
            if imgs:
                out[d.name] = imgs
    return out


def openset_protocol(lfw_dir, seed):
    """Gallery = one (seeded) image of each identity with >=2 images; known probes = the rest;
    unknown probes = all images of single-image identities."""
    rng = np.random.RandomState(seed)
    gallery, known, unknown = [], [], []
    for name, imgs in list_lfw(lfw_dir).items():
        if len(imgs) >= 2:
            g = int(rng.randint(len(imgs)))
            gallery.append(imgs[g])
            known.extend(i for k, i in enumerate(imgs) if k != g)
        else:
            unknown.extend(imgs)
    return gallery, known, unknown


def load_attributes(path):
    """{(name, num): {attribute: score}} from lfw_attributes.txt."""
    out, header = {}, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                parts = line.lstrip("#").strip().split("\t")
                if parts and parts[0] == "person":
                    header = parts
                continue
            vals = line.rstrip("\n").split("\t")
            if header is None or len(vals) < 3:
                continue
            key = (vals[0].replace(" ", "_"), int(vals[1]))
            out[key] = {h: float(v) for h, v in zip(header[2:], vals[2:])}
    return out
