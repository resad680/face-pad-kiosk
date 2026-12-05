"""F1: face detectors - classical (Haar, HOG) and deep (YuNet)."""
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .models import ensure_yunet


@dataclass
class Face:
    bbox: np.ndarray                    # x, y, w, h in original image pixels
    score: float
    landmarks: Optional[np.ndarray] = None   # (5, 2): eyes, nose, mouth corners


def _downscale(img, max_side):
    h, w = img.shape[:2]
    if max_side and max(h, w) > max_side:
        s = max_side / max(h, w)
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
        return img, s
    return img, 1.0


class YuNetDetector:
    name = "yunet"

    def __init__(self, model_path, score_thr=0.6, nms_thr=0.3, max_side=640):
        self.det = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), score_thr, nms_thr, 5000)
        self.max_side = max_side

    def detect(self, img):
        small, s = _downscale(img, self.max_side)
        h, w = small.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(small)
        if faces is None:
            return []
        return [Face(bbox=f[:4].astype(np.float32) / s, score=float(f[14]),
                     landmarks=f[4:14].reshape(5, 2).astype(np.float32) / s) for f in faces]


class HaarDetector:
    name = "haar"

    XML = "haarcascade_frontalface_default.xml"

    def __init__(self, max_side=640):
        if not hasattr(cv2, "CascadeClassifier"):
            raise ImportError("this OpenCV build has no Haar cascades (use opencv-python 4.x as pinned)")
        self.c = None
        for xml in self._candidates():
            c = cv2.CascadeClassifier(str(xml))
            if not c.empty():
                self.c = c
                break
        if self.c is None:
            raise ImportError(f"{self.XML} not found in this OpenCV install (pip install opencv-python==4.10.0.84)")
        self.max_side = max_side

    @classmethod
    def _candidates(cls):
        from pathlib import Path
        out = []
        data_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
        if data_dir:
            out.append(Path(data_dir) / cls.XML)
        pkg = Path(cv2.__file__).parent
        out += sorted(pkg.rglob(cls.XML))
        for root in ("/usr/share/opencv4", "/usr/share/opencv", "/usr/local/share/opencv4"):
            if Path(root).exists():
                out += sorted(Path(root).rglob(cls.XML))
        return [p for p in out if p.exists()]

    def detect(self, img):
        small, s = _downscale(img, self.max_side)
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        rects = self.c.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        return [Face(bbox=np.array(r, np.float32) / s, score=1.0) for r in rects]


class HOGDetector:
    """dlib HOG + linear SVM. Optional: `pip install dlib`."""
    name = "hog"

    def __init__(self, max_side=640):
        try:
            import dlib
        except ImportError as e:
            raise ImportError("HOG needs dlib (`pip install dlib`); skipped") from e
        self.d = dlib.get_frontal_face_detector()
        self.max_side = max_side

    def detect(self, img):
        small, s = _downscale(img, self.max_side)
        rects = self.d(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), 0)
        return [Face(bbox=np.array([r.left(), r.top(), r.width(), r.height()], np.float32) / s, score=1.0)
                for r in rects]


def build_detector(name, cfg):
    dc = cfg["detection"]
    if name == "yunet":
        return YuNetDetector(ensure_yunet(cfg["paths"]["models_dir"]), dc["score_threshold"],
                             dc["nms_threshold"], dc["max_side"])
    if name == "haar":
        return HaarDetector(dc["max_side"])
    if name == "hog":
        return HOGDetector(dc["max_side"])
    raise ValueError(f"unknown detector {name}")


def pick_main_face(faces, shape, mode="largest"):
    """Choose one face: 'largest' for kiosk/PAD, 'center' for LFW (subject is centred)."""
    if not faces:
        return None
    h, w = shape[:2]
    if mode == "center":
        def key(f):
            cx, cy = f.bbox[0] + f.bbox[2] / 2, f.bbox[1] + f.bbox[3] / 2
            d = np.hypot((cx - w / 2) / w, (cy - h / 2) / h)
            return f.score - 2.0 * d
    else:
        def key(f):
            return f.bbox[2] * f.bbox[3] * max(f.score, 1e-3)
    return max(faces, key=key)
