"""LFW verification (A1), open-set identification (A2) and attribute slices (A5)."""
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .align import align_face, crop_square
from .data.lfw import parse_rel
from .embed import ArcFaceEmbedder
from .models import ensure_arcface
from .utils import imread


# ---------------------------------------------------------------- thresholds
def threshold_at_far(neg_scores, far):
    """Smallest threshold t such that the fraction of negatives with score >= t is <= far."""
    neg = np.sort(np.asarray(neg_scores, dtype=np.float64))[::-1]
    k = int(np.floor(far * len(neg)))
    if k >= len(neg):
        return float(neg[-1])
    return float(np.nextafter(neg[k], np.inf))


def best_threshold_acc(scores, labels):
    """Threshold maximising accuracy of the rule `same if score >= t`."""
    s = np.asarray(scores, np.float64)
    y = np.asarray(labels).astype(int)
    order = np.argsort(s)
    ss, ys = s[order], y[order]
    n = len(s)
    cum_pos = np.concatenate([[0], np.cumsum(ys)])
    i = np.arange(n + 1)
    tp = ys.sum() - cum_pos
    tn = i - cum_pos
    acc = (tp + tn) / n
    b = int(np.argmax(acc))
    if b == 0:
        thr = ss[0] - 1e-6
    elif b == n:
        thr = ss[-1] + 1e-6
    else:
        thr = (ss[b - 1] + ss[b]) / 2
    return float(thr), float(acc[b])


# ---------------------------------------------------------------- A1
def kfold_verification(sims, labels, folds, fars=(0.01,)):
    """Standard 10-fold View 2 protocol: thresholds chosen on 9 folds, applied to the 10th."""
    sims, labels, folds = np.asarray(sims), np.asarray(labels).astype(int), np.asarray(folds)
    accs, pred, acc_thr = [], np.zeros(len(sims), bool), []
    tar = {f: [] for f in fars}
    rfar = {f: [] for f in fars}
    for k in np.unique(folds):
        te, tr = folds == k, folds != k
        thr, _ = best_threshold_acc(sims[tr], labels[tr])
        acc_thr.append(thr)
        p = sims[te] >= thr
        pred[te] = p
        accs.append(np.mean(p == labels[te].astype(bool)))
        for f in fars:
            t = threshold_at_far(sims[tr][labels[tr] == 0], f)
            tar[f].append(np.mean(sims[te][labels[te] == 1] >= t))
            rfar[f].append(np.mean(sims[te][labels[te] == 0] >= t))
    out = {"accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
           "acc_threshold_mean": float(np.mean(acc_thr)),
           "tar_at_far": {f"{f:g}": {"tar_mean": float(np.mean(tar[f])), "tar_std": float(np.std(tar[f])),
                                     "realised_far_mean": float(np.mean(rfar[f]))} for f in fars}}
    return out, pred


def global_thresholds(sims, labels, fars):
    """Thresholds fitted on all 6,000 pairs - used only as the demo's operating point."""
    sims, labels = np.asarray(sims), np.asarray(labels).astype(int)
    out = {"acc": best_threshold_acc(sims, labels)[0]}
    for f in fars:
        out[f"far_{f:g}"] = threshold_at_far(sims[labels == 0], f)
    return out


# ---------------------------------------------------------------- A2
def openset_eval(G, g_ids, P, p_ids, U, far, seed=0):
    """Detection-and-identification rate at a false-alarm rate on unknown probes."""
    g_ids, p_ids = np.asarray(g_ids), np.asarray(p_ids)
    S = P @ G.T
    top = S.argmax(1)
    top_s = S[np.arange(len(P)), top]
    correct = g_ids[top] == p_ids
    u_max = (U @ G.T).max(1)

    thr = threshold_at_far(u_max, far)
    res = {"n_gallery": int(len(G)), "n_known_probes": int(len(P)), "n_unknown_probes": int(len(U)),
           "rank1_closed_set": float(correct.mean()),
           "oracle": {"threshold": thr, "dir": float(np.mean(correct & (top_s >= thr))),
                      "far": float(np.mean(u_max >= thr))}}
    # honest variant: threshold from one half of the unknowns, evaluated on the other half
    perm = np.random.RandomState(seed).permutation(len(U))
    a, b = perm[: len(U) // 2], perm[len(U) // 2:]
    thr_a = threshold_at_far(u_max[a], far)
    res["held_out"] = {"threshold": thr_a, "dir": float(np.mean(correct & (top_s >= thr_a))),
                       "far": float(np.mean(u_max[b] >= thr_a))}
    return res, {"correct": correct, "top_s": top_s, "top": top, "u_max": u_max}


# ---------------------------------------------------------------- A5
def slice_eval(pairs, correct, attrs, slices, thr, gap_flag_pp):
    """Accuracy on pairs where either image has the attribute vs pairs where neither has it."""
    out = {}
    for key, col in slices.items():
        inside, outside = [], []
        for (a, b, _, _), c in zip(pairs, correct):
            ka, kb = attrs.get(parse_rel(a)), attrs.get(parse_rel(b))
            if ka is None or kb is None or col not in ka:
                continue
            (inside if (ka[col] > thr or kb[col] > thr) else outside).append(c)
        if inside and outside:
            ai, ao = float(np.mean(inside)), float(np.mean(outside))
            gap = (ao - ai) * 100
            out[key] = {"attribute": col, "n_in": len(inside), "n_out": len(outside), "acc_in": ai,
                        "acc_out": ao, "gap_pp": gap, "needs_analysis": gap > gap_flag_pp}
        else:
            out[key] = {"attribute": col, "n_in": len(inside), "n_out": len(outside), "note": "no data"}
    return out


# ---------------------------------------------------------------- embeddings
def embed_lfw(cfg, model_name, align=True, flip=True):
    """Embeds every LFW image using the cached detections from prepare.py; cached on disk."""
    cache = Path(cfg["paths"]["cache_dir"])
    f = cache / f"lfw_emb_{model_name}_{'align' if align else 'noalign'}_{'flip' if flip else 'noflip'}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return {p: e for p, e in zip(z["paths"], z["emb"])}
    det = np.load(cache / "lfw_det.npz", allow_pickle=True)
    paths = list(det["paths"])
    emb_model = ArcFaceEmbedder(ensure_arcface(cfg["paths"]["models_dir"], model_name),
                                threads=cfg["compute"]["cpu_threads"])
    bs, out = cfg["embedding"]["batch_size"], []
    root = Path(cfg["paths"]["lfw_dir"])
    for i in tqdm(range(0, len(paths), bs), desc=f"embed LFW {model_name} align={align}"):
        crops = []
        for j in range(i, min(i + bs, len(paths))):
            img = imread(root / paths[j])
            crops.append(align_face(img, det["lmk"][j]) if align
                         else crop_square(img, det["bbox"][j], 1.1, 112))
        out.append(emb_model(crops, flip=flip))
    emb = np.concatenate(out)
    np.savez(f, paths=np.array(paths, dtype=object), emb=emb)
    return dict(zip(paths, emb))
