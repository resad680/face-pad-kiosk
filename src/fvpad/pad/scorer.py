"""Loads every trained PAD component and produces per-cue and fused attack scores."""
from pathlib import Path

import joblib
import numpy as np

from ..utils import load_json, resolve_device
from .features import feature_params, features_from_images, features_from_paths

CUE_FILES = {"lbp": "lbp_svm.joblib", "fft": "fft_lr.joblib", "cnn": "cnn_best.pt"}


def pad_dir(cfg):
    return Path(cfg["paths"]["models_dir"]) / "pad"


def available_cues(cfg):
    return sorted(c for c, f in CUE_FILES.items() if (pad_dir(cfg) / f).exists())


def _classical_score(model, X):
    if hasattr(model, "decision_function") and not hasattr(model, "predict_proba"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


class PadScorer:
    def __init__(self, cfg, cues=None, device=None):
        self.cfg, d = cfg, pad_dir(cfg)
        self.cues = sorted(cues or available_cues(cfg))
        missing = [c for c in self.cues if not (d / CUE_FILES[c]).exists()]
        if missing:
            raise FileNotFoundError(f"PAD components not trained yet: {missing} (run train.py)")
        self.device = device or resolve_device(cfg)
        self.models = {}
        for c in self.cues:
            if c == "cnn":
                from .cnn import PadCNN
                self.models[c] = PadCNN(d / CUE_FILES[c], self.device)
            else:
                self.models[c] = joblib.load(d / CUE_FILES[c])
        self.thresholds = load_json(d / "thresholds.json", {})
        self.fusions = joblib.load(d / "fusion.joblib") if (d / "fusion.joblib").exists() else {}

    def cue_scores_images(self, crops, cues=None):
        out = {}
        for c in cues or self.cues:
            if c == "cnn":
                out[c] = self.models[c](crops)
            else:
                X = features_from_images(crops, c, feature_params(self.cfg, c))
                out[c] = _classical_score(self.models[c], X)
        return out

    def cue_scores_paths(self, paths, cues=None):
        out, nw = {}, self.cfg["compute"]["num_workers"]
        for c in cues or self.cues:
            if c == "cnn":
                from .cnn import predict_paths
                m = self.models[c]
                out[c] = predict_paths(m.model, paths, m.size, self.device, num_workers=nw, tta_flip=m.tta)
            else:
                X = features_from_paths(paths, c, feature_params(self.cfg, c), n_jobs=nw)
                out[c] = _classical_score(self.models[c], X)
        return out

    def combine(self, cue_scores, combo):
        parts = combo.split("+")
        if len(parts) == 1:
            return np.asarray(cue_scores[parts[0]])
        X = np.stack([cue_scores[p] for p in parts], axis=1)
        return self.fusions[combo].predict_proba(X)[:, 1]

    def threshold(self, combo):
        if combo not in self.thresholds:
            raise KeyError(f"no validation threshold for {combo}; run `train.py --stage fusion`")
        return float(self.thresholds[combo])

    def score_images(self, crops, combo):
        return self.combine(self.cue_scores_images(crops, combo.split("+")), combo)
