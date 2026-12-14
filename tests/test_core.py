"""Fast unit tests (no datasets needed):  python -m pytest -q tests"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fvpad.align import ARCFACE_DST, align_face, crop_square, umeyama_similarity  # noqa: E402
from fvpad.data import celeba_spoof as cs  # noqa: E402
from fvpad.data.lfw import load_pairs  # noqa: E402
from fvpad.pad.features import fft_features, lbp_color_features  # noqa: E402
from fvpad.pad.metrics import eer, pad_metrics  # noqa: E402
from fvpad.privacy import EncryptedGallery, EventLog, get_key  # noqa: E402
from fvpad.verification import (best_threshold_acc, kfold_verification, openset_eval,  # noqa: E402
                                threshold_at_far)


def test_threshold_at_far():
    neg = np.linspace(0, 1, 1000)
    t = threshold_at_far(neg, 0.01)
    assert np.mean(neg >= t) <= 0.01
    assert np.mean(neg >= t) >= 0.009


def test_best_threshold_acc_separable():
    s = np.r_[np.zeros(50), np.ones(50)]
    y = np.r_[np.zeros(50), np.ones(50)]
    t, acc = best_threshold_acc(s, y)
    assert acc == 1.0 and 0 < t <= 1


def test_kfold():
    rng = np.random.RandomState(0)
    y = np.tile(np.r_[np.ones(300), np.zeros(300)], 10)
    s = np.where(y == 1, rng.normal(0.7, 0.05, y.size), rng.normal(0.1, 0.05, y.size))
    res, pred = kfold_verification(s, y, np.repeat(np.arange(10), 600), (0.01,))
    assert res["accuracy_mean"] > 0.999 and res["tar_at_far"]["0.01"]["tar_mean"] > 0.99


def test_openset():
    rng = np.random.RandomState(0)
    G = rng.normal(size=(20, 64))
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    P = G + 0.05 * rng.normal(size=G.shape)
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    U = rng.normal(size=(200, 64))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    ids = [f"id{i}" for i in range(20)]
    res, _ = openset_eval(G, ids, P, ids, U, 0.01)
    assert res["oracle"]["dir"] > 0.95 and res["oracle"]["far"] <= 0.01


def test_pad_metrics():
    scores = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.95])
    labels = np.array([0, 0, 1, 1, 1, 0])
    types = np.array([0, 0, 1, 2, 2, 0])
    m = pad_metrics(scores, labels, 0.5, types, {1: "photo", 2: "A4"})
    assert abs(m["bpcer"] - 1 / 3) < 1e-9          # one bona fide (0.95) rejected
    assert abs(m["apcer"] - 1 / 3) < 1e-9          # one attack (0.3) accepted
    assert m["apcer_per_type"]["A4"]["apcer"] == 0.5 and m["apcer_max_pai"] == 0.5
    assert 0 <= eer(scores, labels)[0] <= 0.5


def test_umeyama_and_align():
    ang, sc, t = 0.3, 1.7, np.array([20.0, -5.0])
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    src = ARCFACE_DST.astype(np.float64)
    dst = sc * src @ R.T + t
    M = umeyama_similarity(src, dst)
    assert np.allclose(M[:, :2], sc * R, atol=1e-6) and np.allclose(M[:, 2], t, atol=1e-6)
    img = np.random.RandomState(0).randint(0, 255, (250, 250, 3), np.uint8)
    assert align_face(img, ARCFACE_DST + 60).shape == (112, 112, 3)
    assert crop_square(img, [200, 200, 100, 100], 1.5, 224).shape == (224, 224, 3)


def test_features():
    img = np.random.RandomState(0).randint(0, 255, (224, 224, 3), np.uint8)
    assert lbp_color_features(img, 8, (1, 2), 64).shape == (6 * 2 * 59,)
    assert fft_features(img, 128, 32).shape == (35,)


def test_privacy(tmp_path):
    key = get_key(True)
    g = EncryptedGallery(key, tmp_path / "g.enc")
    e = np.ones(512, np.float32) / np.sqrt(512)
    g.enroll("alice", e)
    raw = (tmp_path / "g.enc").read_bytes()
    assert b"alice" not in raw                     # encrypted at rest
    g2 = EncryptedGallery(key, tmp_path / "g.enc")
    assert g2.ids() == ["alice"] and np.allclose(g2.matrix()[1][0], e)
    assert g2.delete("alice") and g2.ids() == []
    log = EventLog(tmp_path / "log.csv")
    log.add("bob", 0.8, 0.1, "checked_in")
    log.add("bob", 0.8, 0.1, "checked_in")
    log.export_attendance(tmp_path / "att.csv")
    assert len((tmp_path / "att.csv").read_text().strip().splitlines()) == 2
    assert log.delete("bob") == 2


def test_lfw_pairs(tmp_path):
    lines = ["10\t300"]
    for f in range(10):
        lines += [f"A_{f}\t1\t2"] * 300 + [f"A_{f}\t1\tB_{f}\t1"] * 300
    (tmp_path / "pairs.txt").write_text("\n".join(lines))
    pairs = load_pairs(tmp_path / "pairs.txt")
    assert len(pairs) == 6000 and pairs[0] == ("A_0/A_0_0001.jpg", "A_0/A_0_0002.jpg", 1, 0)


def test_celeba_subset_disjoint(tmp_path):
    rng = np.random.RandomState(0)
    for split, subjects in (("train", range(60)), ("test", range(50, 80))):   # 50-59 in both
        lab = {}
        for s in subjects:
            for i in range(30):
                t = 0 if i < 10 else int(rng.randint(1, 11))
                v = [0] * 44
                v[40], v[41], v[42], v[43] = t, 1, 1, int(t > 0)
                lab[f"Data/{split}/s{s}/{'live' if t == 0 else 'spoof'}/{i}.jpg"] = v
        d = tmp_path / "metas" / "intra_test"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{split}_label.json").write_text(json.dumps(lab))
    tr, va, te = cs.build_subset(tmp_path, 400, 200, 0.1, 20, [3], 0)
    assert len(tr) > 300 and len(te) >= 200
    shared = {f"s{i}" for i in range(50, 60)}
    assert not ({r[5] for r in tr + va} & shared)          # shared IDs never trained on
    assert all(r[2] != 3 for r in tr + va)
    assert not ({r[5] for r in tr} & {r[5] for r in va})


def test_celeba_extra_and_balancing(tmp_path):
    import numpy as np
    rng = np.random.RandomState(1)
    for split, subjects in (("train", range(120)), ("test", range(110, 140))):
        lab = {}
        for s in subjects:
            for i in range(20):
                t = 0 if i < 8 else int(rng.randint(1, 11))
                v = [0] * 44
                v[40] = t
                lab[f"Data/{split}/s{s}/{'live' if t == 0 else 'spoof'}/{i}.jpg"] = v
        d = tmp_path / "metas" / "intra_test"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{split}_label.json").write_text(json.dumps(lab))
    tr, va, te = cs.build_subset(tmp_path, 600, 200, 0.1, 20, [], 0)
    used = {r[5] for r in tr + va + te}
    ex = cs.build_extra(tmp_path, used, 400, 20, [], 0)
    ex_s = {r[5] for r in ex}
    assert len(ex) >= 400 and not (ex_s & used) and not (ex_s & {f"s{i}" for i in range(110, 140)})
    from fvpad.pad.cnn import type_balanced_weights
    labels = np.r_[np.zeros(60), np.ones(40)]
    types = np.r_[np.zeros(60), np.ones(30), np.full(10, 2)]
    w = type_balanced_weights(labels, types)
    assert abs(w[labels == 0].sum() - 0.5) < 1e-9
    assert abs(w[types == 1].sum() - 0.25) < 1e-9 and abs(w[types == 2].sum() - 0.25) < 1e-9


def test_type_weights_v3():
    """v3: per-type sampling weights; an empty dict must equal the v2 equal-type balancing."""
    import pytest
    pytest.importorskip("torch")
    from fvpad.pad.cnn import type_balanced_weights
    labels = np.r_[np.zeros(40), np.ones(60)]
    types = np.r_[np.zeros(40), np.full(30, 1), np.full(30, 7)]       # 1 = photo, 7 = pc
    assert np.allclose(type_balanced_weights(labels, types), type_balanced_weights(labels, types, {}))
    w = type_balanced_weights(labels, types, {"pc": 3.0})
    assert abs(w.sum() - 1) < 1e-9 and abs(w[labels == 0].sum() - 0.5) < 1e-9
    assert abs(w[types == 7].sum() / w[types == 1].sum() - 3.0) < 1e-9
