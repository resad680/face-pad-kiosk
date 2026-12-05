"""Download pretrained weights (academic-use licences, see README)."""
import urllib.request
import zipfile
from pathlib import Path

from .utils import ensure_dir

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
INSIGHTFACE_PACKS = {
    "buffalo_l": ("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
                  "w600k_r50.onnx"),
    "buffalo_s": ("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip",
                  "w600k_mbf.onnx"),
}


def _download(url, dst):
    dst = Path(dst)
    ensure_dir(dst.parent)
    print(f"downloading {url}")
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    if tmp.stat().st_size < 10_000:   # Git-LFS pointer or an HTML error page, not a model
        head = tmp.read_bytes()[:200]
        tmp.unlink()
        raise IOError(f"download from {url} returned {len(head)}+ bytes, not a model file: {head!r}")
    tmp.rename(dst)
    return dst


def ensure_yunet(models_dir):
    p = Path(models_dir) / "face_detection_yunet_2023mar.onnx"
    if not p.exists():
        _download(YUNET_URL, p)
    return p


def ensure_arcface(models_dir, pack):
    url, rec_name = INSIGHTFACE_PACKS[pack]
    d = Path(models_dir) / pack
    found = list(d.rglob(rec_name)) if d.exists() else []
    if not found:
        z = _download(url, Path(models_dir) / f"{pack}.zip")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(d)
        z.unlink()
        found = list(d.rglob(rec_name))
    if not found:
        raise FileNotFoundError(f"{rec_name} not found inside {pack}")
    return found[0]
