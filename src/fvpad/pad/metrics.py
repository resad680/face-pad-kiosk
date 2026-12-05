"""ISO/IEC 30107-3 metrics. Score convention: higher = more likely an attack."""
import numpy as np
from sklearn.metrics import roc_curve

from ..verification import threshold_at_far


def pad_metrics(scores, labels, thr, types=None, type_names=None):
    scores = np.asarray(scores, np.float64)
    labels = np.asarray(labels).astype(int)
    pred_attack = scores >= thr
    bona, att = labels == 0, labels == 1
    bpcer = float(np.mean(pred_attack[bona])) if bona.any() else float("nan")
    apcer = float(np.mean(~pred_attack[att])) if att.any() else float("nan")
    per = {}
    if types is not None:
        types = np.asarray(types)
        for t in np.unique(types[att]):
            m = att & (types == t)
            name = type_names.get(int(t), str(t)) if type_names else str(t)
            per[name] = {"apcer": float(np.mean(~pred_attack[m])), "n": int(m.sum())}
    apcer_max = max(v["apcer"] for v in per.values()) if per else apcer
    return {"threshold": float(thr), "n_bona": int(bona.sum()), "n_attack": int(att.sum()),
            "bpcer": bpcer, "apcer": apcer, "apcer_max_pai": apcer_max,
            "acer": (apcer + bpcer) / 2, "acer_iso_max": (apcer_max + bpcer) / 2,
            "apcer_per_type": per}


def eer(scores, labels):
    fpr, tpr, thr = roc_curve(np.asarray(labels).astype(int), np.asarray(scores))
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


def choose_threshold(scores, labels, rule="eer", bpcer_target=0.05):
    """Chosen on VALIDATION scores only (C4)."""
    if rule == "eer":
        return eer(scores, labels)[1]
    if rule == "bpcer":
        bona = np.asarray(scores)[np.asarray(labels) == 0]
        return threshold_at_far(bona, bpcer_target)
    raise ValueError(rule)
