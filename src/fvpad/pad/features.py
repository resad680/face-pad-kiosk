"""F4(a) colour-texture LBP features and the optional F4 frequency (FFT / moire) cue."""
import cv2
import numpy as np
from joblib import Parallel, delayed
from skimage.feature import local_binary_pattern

from ..utils import imread


def lbp_color_features(face_bgr, P=8, radii=(1, 2), size=64):
    """Uniform LBP histograms on each channel of HSV and YCbCr (Boulkenafet et al., 2016)."""
    img = cv2.resize(face_bgr, (size, size), interpolation=cv2.INTER_AREA)
    spaces = (cv2.cvtColor(img, cv2.COLOR_BGR2HSV), cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb))
    n_bins = P * (P - 1) + 3
    feats = []
    for cs in spaces:
        for c in range(3):
            ch = cs[..., c]
            for r in radii:
                lbp = local_binary_pattern(ch, P, r, method="nri_uniform")
                h, _ = np.histogram(lbp, bins=n_bins, range=(0, n_bins))
                feats.append(h / max(h.sum(), 1))
    return np.concatenate(feats).astype(np.float32)


def fft_features(face_bgr, size=128, n_bins=32):
    """Radial log-spectrum profile + high-frequency peak statistics (recaptured screens/prints
    show moire peaks and a different high-frequency fall-off)."""
    g = cv2.cvtColor(cv2.resize(face_bgr, (size, size), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = (g - g.mean()) / (g.std() + 1e-6)
    win = np.outer(np.hanning(size), np.hanning(size)).astype(np.float32)
    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g * win))))
    yy, xx = np.indices(mag.shape)
    r = np.hypot(yy - size / 2, xx - size / 2) / (size / 2)
    edges = np.linspace(0, 1, n_bins + 1)
    prof = np.array([mag[(r >= a) & (r < b)].mean() for a, b in zip(edges[:-1], edges[1:])])
    prof = prof - prof[0]
    hi = mag[(r > 0.5) & (r < 1.0)]
    lo = mag[(r > 0.05) & (r < 0.25)]
    extra = [hi.mean() / (lo.mean() + 1e-6), hi.max() / (hi.mean() + 1e-6), hi.std()]
    return np.concatenate([prof, extra]).astype(np.float32)


def _from_path(path, kind, params):
    img = imread(path)
    if img is None:
        raise IOError(path)
    return FEATURES[kind](img, **params)


FEATURES = {"lbp": lbp_color_features, "fft": fft_features}


def feature_params(cfg, kind):
    p = cfg["pad"][kind]
    if kind == "lbp":
        return {"P": p["P"], "radii": tuple(p["radii"]), "size": p["size"]}
    return {"size": p["size"], "n_bins": p["n_bins"]}


def features_from_paths(paths, kind, params, n_jobs=4):
    feats = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(_from_path)(str(p), kind, params) for p in paths)
    return np.stack(feats)


def features_from_images(images, kind, params):
    return np.stack([FEATURES[kind](im, **params) for im in images])
