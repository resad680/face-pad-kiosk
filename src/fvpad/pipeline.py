"""Kiosk pipeline: detection -> liveness (PAD) -> alignment -> embedding -> 1:1 / 1:N matching."""
import time
from pathlib import Path

import cv2
import numpy as np

from .align import align_face, crop_square
from .detect import build_detector, pick_main_face
from .embed import ArcFaceEmbedder
from .models import ensure_arcface
from .pad.fusion import combo_name
from .utils import load_json


def resolve_match_threshold(cfg, model_name):
    v = cfg["demo"]["match_threshold"]
    if v != "auto":
        return float(v)
    th = load_json(Path(cfg["paths"]["results_dir"]) / "verification_thresholds.json", {})
    key = f"far_{cfg['verification']['kiosk_far']:g}"
    if model_name in th and key in th[model_name]:
        return float(th[model_name][key])
    print(f"WARNING: no LFW threshold for {model_name} yet (run evaluate.py --tasks verification); using 0.35")
    return 0.35


class KioskPipeline:
    def __init__(self, cfg, gallery, load_pad=True):
        self.cfg = cfg
        try:
            import torch
            torch.set_num_threads(cfg["compute"]["cpu_threads"])
        except ImportError:
            pass
        self.detector = build_detector(cfg["detection"]["default"], cfg)
        self.model_name = cfg["demo"].get("embedding_model") or cfg["embedding"]["model"]
        self.embedder = ArcFaceEmbedder(ensure_arcface(cfg["paths"]["models_dir"], self.model_name),
                                        threads=cfg["compute"]["cpu_threads"])
        self.flip = cfg["embedding"]["flip_test"]
        self.match_thr = resolve_match_threshold(cfg, self.model_name)
        self.gallery = gallery
        self.pad = None
        if load_pad:
            from .pad.scorer import PadScorer
            self.combo = combo_name(cfg["pad"]["cues"])
            self.pad = PadScorer(cfg, cues=cfg["pad"]["cues"], device="cpu")
            self.pad_thr = self.pad.threshold(self.combo)
        self.pad_scale, self.pad_size = cfg["pad"]["crop_scale"], cfg["pad"]["crop_size"]

    def embed_face(self, img, face):
        crop = align_face(img, face.landmarks) if face.landmarks is not None else crop_square(img, face.bbox, 1.1)
        return self.embedder([crop], flip=self.flip)[0]

    def liveness(self, img, face):
        crop = crop_square(img, face.bbox, self.pad_scale, self.pad_size)
        s = float(self.pad.score_images([crop], self.combo)[0])
        return s, s >= self.pad_thr

    def analyse(self, img, check_liveness=True, claimed_id=None, stop_on_attack=True):
        t, res = {}, {}
        t0 = time.perf_counter()
        face = pick_main_face(self.detector.detect(img), img.shape, "largest")
        t["detect_ms"] = (time.perf_counter() - t0) * 1000
        res.update(face=face, timings=t, spoof_score=None, match_score=None, identity=None)
        if face is None:
            res["status"] = "no_face"
            return self._done(res, t0)
        if check_liveness and self.pad is not None:
            t1 = time.perf_counter()
            res["spoof_score"], attack = self.liveness(img, face)
            t["pad_ms"] = (time.perf_counter() - t1) * 1000
            if attack and stop_on_attack:
                res["status"] = "spoof_rejected"
                return self._done(res, t0)
        t1 = time.perf_counter()
        emb = self.embed_face(img, face)
        t["embed_ms"] = (time.perf_counter() - t1) * 1000
        res["embedding"] = emb
        t1 = time.perf_counter()
        labels, M = self.gallery.matrix()
        if len(labels) == 0:
            res["status"] = "empty_gallery"
        elif claimed_id is not None:
            m = labels == claimed_id
            if not m.any():
                res["status"] = "unknown_claim"
            else:
                s = float((M[m] @ emb).max())
                res.update(match_score=s, identity=claimed_id,
                           status="verified" if s >= self.match_thr else "not_verified")
        else:
            sims = M @ emb
            best = {}
            for lab, s in zip(labels, sims):
                best[lab] = max(best.get(lab, -1.0), float(s))
            who, s = max(best.items(), key=lambda kv: kv[1])
            res["match_score"] = s
            if s >= self.match_thr:
                res.update(identity=who, status="identified")
            else:
                res.update(identity="unknown", status="unknown")
        t["match_ms"] = (time.perf_counter() - t1) * 1000
        return self._done(res, t0)

    @staticmethod
    def _done(res, t0):
        res["timings"]["total_ms"] = (time.perf_counter() - t0) * 1000
        return res


COLORS = {"identified": (0, 200, 0), "verified": (0, 200, 0), "spoof_rejected": (0, 0, 255),
          "unknown": (0, 165, 255), "not_verified": (0, 165, 255)}


def annotate(img, res):
    out = img.copy()
    f = res.get("face")
    if f is not None:
        x, y, w, h = [int(v) for v in f.bbox]
        c = COLORS.get(res["status"], (200, 200, 200))
        cv2.rectangle(out, (x, y), (x + w, y + h), c, 2)
        label = res["status"]
        if res.get("identity"):
            label += f": {res['identity']}"
        if res.get("match_score") is not None:
            label += f" ({res['match_score']:.2f})"
        cv2.putText(out, label, (x, max(15, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)
        if res.get("spoof_score") is not None:
            cv2.putText(out, f"attack score {res['spoof_score']:.2f}", (x, y + h + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
    return out
