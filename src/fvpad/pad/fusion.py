"""Score-level fusion of PAD cues (logistic regression on standardised cue scores)."""
from itertools import combinations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def combo_name(cues):
    return "+".join(sorted(cues))


def all_combos(cues):
    cues = sorted(cues)
    return [combo_name(c) for k in range(2, len(cues) + 1) for c in combinations(cues, k)]


def fit_fusion(X, y, groups, seed=0):
    """Returns the fitted fuser and out-of-fold val scores (used to pick the threshold
    without scoring the same samples the fuser was fitted on)."""
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    n_splits = max(2, min(5, len(np.unique(groups))))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = cross_val_predict(model, X, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
    model.fit(X, y)
    return model, np.asarray(oof)
