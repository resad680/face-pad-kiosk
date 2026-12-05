"""CelebA-Spoof: subject-disjoint subset of the official intra-dataset train/test lists."""
import json
from pathlib import Path

import numpy as np

# label index 40 = spoof type, 41 = illumination, 42 = environment
SPOOF_TYPES = {0: "live", 1: "photo", 2: "poster", 3: "A4", 4: "face_mask", 5: "upper_body_mask",
               6: "region_mask", 7: "pc", 8: "pad", 9: "phone", 10: "3d_mask"}


def load_labels(root, split):
    p = Path(root) / "metas" / "intra_test" / f"{split}_label.json"
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def subject_of(key):
    return key.split("/")[2]          # Data/<split>/<subject>/<live|spoof>/<file>


def _group(labels, exclude_types):
    by_subj = {}
    for k, v in labels.items():
        t = int(v[40])
        if t in exclude_types:
            continue
        by_subj.setdefault(subject_of(k), []).append((k, int(t > 0), t, int(v[41]), int(v[42])))
    return by_subj


def _sample(by_subj, n_target, max_per_subject, rng):
    subjects = sorted(by_subj)
    rng.shuffle(subjects)
    chosen, total = [], 0
    for s in subjects:
        items = sorted(by_subj[s])
        live = [i for i in items if i[1] == 0]
        spoof = [i for i in items if i[1] == 1]
        k_live = min(len(live), max_per_subject // 2)
        k_spoof = min(len(spoof), max_per_subject - k_live)
        k_live = min(len(live), max_per_subject - k_spoof)
        pick = [live[i] for i in sorted(rng.choice(len(live), k_live, replace=False))] if k_live else []
        pick += [spoof[i] for i in sorted(rng.choice(len(spoof), k_spoof, replace=False))] if k_spoof else []
        chosen.append((s, pick))
        total += len(pick)
        if total >= n_target:
            break
    return chosen


def build_subset(root, n_train, n_test, val_subject_frac, max_per_subject, exclude_train_types, seed):
    """Rows: (rel_key, label[1=attack], spoof_type, illumination, environment, subject)."""
    rng = np.random.RandomState(seed)
    train_by = _group(load_labels(root, "train"), set(exclude_train_types))
    test_by = _group(load_labels(root, "test"), set())
    # Some subject IDs appear in both official folders. Test stays official; any ID that also
    # appears in test is removed from the training pool so test subjects are never trained on.
    overlap = sorted(set(train_by) & set(test_by))
    for s in overlap:
        del train_by[s]
    print(f"CelebA-Spoof: {len(overlap)} subject IDs appear in both train and test folders "
          f"-> removed from the training pool (test kept official). e.g. {overlap[:5]}")
    n_pool = int(round(n_train / (1.0 - val_subject_frac)))
    chosen = _sample(train_by, n_pool, max_per_subject, rng)
    n_val_subj = max(1, int(round(len(chosen) * val_subject_frac)))
    val_c, train_c = chosen[:n_val_subj], chosen[n_val_subj:]
    test_c = _sample(test_by, n_test, max_per_subject, rng)

    def rows(c):
        return [(k, lab, t, il, en, s) for s, items in c for (k, lab, t, il, en) in items]

    tr, va, te = rows(train_c), rows(val_c), rows(test_c)
    st, sv, ss = ({r[5] for r in x} for x in (tr, va, te))
    assert not (st & sv) and not (st & ss) and not (sv & ss), "subjects overlap between splits"
    return tr, va, te


def build_extra(root, used_subjects, n_extra, max_per_subject, exclude_train_types, seed):
    """Extra training rows from official-train subjects that are in none of the existing splits
    and never appear in the official test folder. Existing val/test files are not touched (C4)."""
    rng = np.random.RandomState(seed + 1000)
    train_by = _group(load_labels(root, "train"), set(exclude_train_types))
    test_ids = set(_group(load_labels(root, "test"), set()))
    for s in set(used_subjects) | test_ids:
        train_by.pop(s, None)
    chosen = _sample(train_by, n_extra, max_per_subject, rng)
    return [(k, lab, t, il, en, s) for s, items in chosen for (k, lab, t, il, en) in items]


def read_bbox(root, rel_key, img_shape):
    """CelebA-Spoof *_BB.txt boxes are given on a 224x224 scale."""
    p = (Path(root) / rel_key).with_suffix("")
    p = Path(str(p) + "_BB.txt")
    if not p.exists():
        return None
    vals = p.read_text().split()
    if len(vals) < 4:
        return None
    x, y, w, h = [float(v) for v in vals[:4]]
    H, W = img_shape[:2]
    return np.array([x * W / 224, y * H / 224, w * W / 224, h * H / 224], np.float32)
