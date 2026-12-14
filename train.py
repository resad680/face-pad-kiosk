"""Step 2: train the PAD cues on CelebA-Spoof train, pick thresholds/fusion on validation only.

    python train.py --stage all          # classical -> cnn -> fusion
    python train.py --stage classical    # laptop CPU is fine
    python train.py --stage cnn          # Kaggle GPU (<= 1.5 GPU-h)
    python train.py --stage fusion
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from fvpad.config import base_parser, load_config
from fvpad.pad.classical import train_fft_lr, train_lbp_svm
from fvpad.pad.features import feature_params, features_from_paths
from fvpad.pad.fusion import all_combos, fit_fusion
from fvpad.data.celeba_spoof import SPOOF_TYPES
from fvpad.pad.metrics import choose_threshold, eer, pad_metrics
from fvpad.pad.scorer import PadScorer, available_cues, pad_dir
from fvpad.utils import ensure_dir, resolve_device, save_json, seed_everything, verify_hashes


def read_manifest(cfg, name):
    cache = Path(cfg["paths"]["cache_dir"])
    df = pd.read_csv(cache / f"{name}_crops.tsv", sep="\t", dtype={"subject": str})
    df["path"] = [str(cache / c) for c in df["crop"]]
    return df


def cached_features(cfg, df, kind, tag):
    f = Path(cfg["paths"]["cache_dir"]) / f"feat_{kind}_{tag}.npy"
    if f.exists():
        X = np.load(f)
        if len(X) == len(df):
            return X
    X = features_from_paths(df["path"].tolist(), kind, feature_params(cfg, kind), cfg["compute"]["num_workers"])
    np.save(f, X)
    return X


def stage_classical(cfg, tr, va):
    out = ensure_dir(pad_dir(cfg))
    for kind, trainer, fname in (("lbp", train_lbp_svm, "lbp_svm.joblib"), ("fft", train_fft_lr, "fft_lr.joblib")):
        Xtr = cached_features(cfg, tr, kind, "celeba_train")
        Xva = cached_features(cfg, va, kind, "celeba_val")
        model = trainer(Xtr, tr["label"].values, C=cfg["pad"][kind]["C"], seed=cfg["seed"])
        joblib.dump(model, out / fname)
        s = model.decision_function(Xva) if kind == "lbp" else model.predict_proba(Xva)[:, 1]
        print(f"{kind}: val EER = {eer(s, va['label'].values)[0]:.4f}")


def stage_cnn(cfg, tr, va):
    from fvpad.pad.cnn import train_cnn
    device = resolve_device(cfg)
    if device != "cuda":
        print("WARNING: training the CNN on CPU will be slow; use Kaggle GPU.")
    if int(cfg["celeba_spoof"].get("n_train_extra", 0) or 0) > 0:
        ex = read_manifest(cfg, "celeba_spoof_train_extra")
        assert not set(ex["subject"]) & set(va["subject"]), "extra/val subjects overlap"
        tr = pd.concat([tr, ex], ignore_index=True)
        print(f"CNN training set: {len(tr)} images (incl. {len(ex)} extra)")
    train_cnn(cfg, tr["path"].tolist(), tr["label"].values, va["path"].tolist(), va["label"].values, device,
              train_types=tr["type"].values, val_types=va["type"].values)


def stage_fusion(cfg, va):
    cues = available_cues(cfg)
    if not cues:
        raise RuntimeError("no PAD cue trained yet")
    scorer = PadScorer(cfg, cues=cues)
    S = scorer.cue_scores_paths(va["path"].tolist())
    y, groups = va["label"].values, va["subject"].values
    rule, tgt = cfg["pad"]["threshold_rule"], cfg["pad"]["bpcer_target"]
    thresholds, fusions, report = {}, {}, {}
    types = va["type"].values

    def per_type(scores, thr):                       # validation-only view of the ISO worst-type APCER
        m = pad_metrics(scores, y, thr, types, SPOOF_TYPES)
        return {"val_bpcer": m["bpcer"], "val_apcer_max_pai": m["apcer_max_pai"],
                "val_apcer_per_type": {k: v["apcer"] for k, v in m["apcer_per_type"].items()}}

    for c in cues:
        thresholds[c] = choose_threshold(S[c], y, rule, tgt)
        report[c] = {"val_eer": eer(S[c], y)[0], **per_type(S[c], thresholds[c])}
    for combo in all_combos(cues):
        X = np.stack([S[p] for p in combo.split("+")], axis=1)
        model, oof = fit_fusion(X, y, groups, cfg["seed"])
        fusions[combo] = model
        thresholds[combo] = choose_threshold(oof, y, rule, tgt)
        report[combo] = {"val_eer_oof": eer(oof, y)[0], **per_type(oof, thresholds[combo]),
                         "weights": model[-1].coef_.ravel().tolist()}
    joblib.dump(fusions, pad_dir(cfg) / "fusion.joblib")
    save_json(pad_dir(cfg) / "thresholds.json", thresholds)
    save_json(Path(cfg["paths"]["results_dir"]) / "pad_validation.json",
              {"rule": rule, "thresholds": thresholds, "report": report})
    for k, v in report.items():
        print(k, {q: (round(x, 4) if isinstance(x, float) else x) for q, x in v.items() if q != "val_apcer_per_type"})


def main():
    p = base_parser(__doc__)
    p.add_argument("--stage", default="all", choices=["all", "classical", "cnn", "fusion"])
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    seed_everything(cfg["seed"])
    verify_hashes(cfg["paths"]["splits_dir"])
    tr, va = read_manifest(cfg, "celeba_spoof_train"), read_manifest(cfg, "celeba_spoof_val")
    assert not set(tr["subject"]) & set(va["subject"]), "train/val subjects overlap"
    if a.stage in ("all", "classical"):
        stage_classical(cfg, tr, va)
    if a.stage in ("all", "cnn"):
        stage_cnn(cfg, tr, va)
    if a.stage in ("all", "fusion"):
        stage_fusion(cfg, va)


if __name__ == "__main__":
    main()
