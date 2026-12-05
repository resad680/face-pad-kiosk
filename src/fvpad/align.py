"""F2: 5-point similarity-transform alignment to the ArcFace 112x112 template."""
import cv2
import numpy as np

ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def order_landmarks(lmk):
    """Ensure image-left eye / mouth corner come first (template order)."""
    l = np.asarray(lmk, np.float32).copy()
    if l[0, 0] > l[1, 0]:
        l[[0, 1]] = l[[1, 0]]
    if l[3, 0] > l[4, 0]:
        l[[3, 4]] = l[[4, 3]]
    return l


def umeyama_similarity(src, dst):
    """Least-squares similarity transform (rotation, uniform scale, translation)."""
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    n = src.shape[0]
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    cov = dc.T @ sc / n
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    scale = np.trace(np.diag(S) @ D) / ((sc ** 2).sum() / n)
    t = mu_d - scale * R @ mu_s
    M = np.zeros((2, 3))
    M[:, :2] = scale * R
    M[:, 2] = t
    return M


def align_face(img, landmarks, size=112):
    dst = ARCFACE_DST * (size / 112.0)
    M = umeyama_similarity(order_landmarks(landmarks), dst)
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)


def crop_square(img, bbox, scale=1.0, size=112, border=cv2.BORDER_REPLICATE):
    """Square crop around a bbox (used for the no-alignment ablation and PAD crops)."""
    x, y, w, h = [float(v) for v in bbox[:4]]
    cx, cy = x + w / 2, y + h / 2
    s = max(int(round(max(w, h) * scale)), 2)
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    H, W = img.shape[:2]
    pad = max(0, -x0, -y0, x0 + s - W, y0 + s - H)
    if pad > 0:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, border)
        x0 += pad
        y0 += pad
    crop = img[y0:y0 + s, x0:x0 + s]
    interp = cv2.INTER_AREA if s > size else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interp)
