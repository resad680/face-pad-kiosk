"""Step 4 (C11, F5): Gradio kiosk - webcam detection -> liveness -> verification, attendance export.

    python demo.py            # http://127.0.0.1:7860
Session-only by default: embeddings live in memory with an ephemeral key; logs are deleted on exit.
"""
import atexit
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import gradio as gr
import pandas as pd

import _bootstrap  # noqa: F401
from fvpad.align import crop_square
from fvpad.config import base_parser, load_config
from fvpad.detect import pick_main_face
from fvpad.pipeline import KioskPipeline, annotate
from fvpad.privacy import EncryptedGallery, EventLog, get_key
from fvpad.utils import imread, seed_everything


def build(cfg):
    dcfg = cfg["demo"]
    session = dcfg["session_only"]
    gallery = EncryptedGallery(get_key(session), None if session else dcfg["gallery_path"])
    log = EventLog(None if session else dcfg["log_path"])
    tmp = Path(tempfile.mkdtemp(prefix="fvpad_"))
    if session:
        atexit.register(lambda: (gallery.wipe(), log.wipe(), [f.unlink() for f in tmp.glob("*")]))
    pipe = KioskPipeline(cfg, gallery)
    cooldown = dcfg["checkin_cooldown_s"]

    def to_bgr(rgb):
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def to_rgb(bgr):
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # ---- kiosk
    def kiosk(frame):
        if frame is None:
            return None, ""
        img = to_bgr(frame)
        r = pipe.analyse(img)
        msg = r["status"]
        if r["status"] == "identified":
            last = log.last_checkin(r["identity"])
            if last is None or (datetime.now() - last).total_seconds() > cooldown:
                log.add(r["identity"], r["match_score"], r["spoof_score"], "checked_in")
                msg = f"checked in: {r['identity']}"
            else:
                msg = f"already checked in: {r['identity']}"
        elif r["status"] in ("spoof_rejected", "unknown"):
            log.add(r["identity"] or "-", r["match_score"], r["spoof_score"], r["status"])
        msg += f"  |  {r['timings']['total_ms']:.0f} ms"
        return to_rgb(annotate(img, r)), msg

    # ---- enrolment (webcam snapshot or LFW image files for the viva)
    def enroll(user_id, files, snap, skip_live):
        user_id = (user_id or "").strip()
        if not user_id:
            return "Enter an ID first."
        imgs = [imread(f) for f in (files or [])]
        if snap is not None:
            imgs.append(to_bgr(snap))
        if not imgs:
            return "Provide at least one image."
        ok, notes = 0, []
        for i, img in enumerate(imgs):
            face = pick_main_face(pipe.detector.detect(img), img.shape, "largest")
            if face is None:
                notes.append(f"image {i + 1}: no face")
                continue
            if dcfg["require_liveness_on_enroll"] and not skip_live:
                s, attack = pipe.liveness(img, face)
                if attack:
                    notes.append(f"image {i + 1}: rejected as presentation attack ({s:.2f})")
                    continue
            gallery.enroll(user_id, pipe.embed_face(img, face))
            ok += 1
        return f"Enrolled {ok} template(s) for '{user_id}'. " + "; ".join(notes)

    # ---- 1:1 / 1:N on uploaded images
    def check(img_rgb, claimed):
        if img_rgb is None:
            return None, ""
        img = to_bgr(img_rgb)
        r = pipe.analyse(img, claimed_id=(claimed or "").strip() or None)
        txt = (f"status: {r['status']}\nidentity: {r['identity']}\nmatch score: {r['match_score']}\n"
               f"attack score: {r['spoof_score']}\nthreshold (match): {pipe.match_thr:.3f}\n"
               f"threshold (PAD, {pipe.combo}): {pipe.pad_thr:.3f}")
        return to_rgb(annotate(img, r)), txt

    # ---- liveness only (held-out spoof images at the viva)
    def liveness_batch(files):
        rows = []
        for f in files or []:
            img = imread(f)
            face = pick_main_face(pipe.detector.detect(img), img.shape, "largest") if img is not None else None
            if face is None:
                rows.append({"file": Path(f).name, "attack_score": None, "decision": "no face"})
                continue
            cue = pipe.pad.cue_scores_images([crop_square(img, face.bbox, pipe.pad_scale, pipe.pad_size)])
            s, attack = pipe.liveness(img, face)
            rows.append({"file": Path(f).name, "attack_score": round(s, 4),
                         "decision": "ATTACK" if attack else "bona fide",
                         **{f"{k}_score": round(float(v[0]), 4) for k, v in cue.items()}})
        return pd.DataFrame(rows)

    # ---- privacy
    def delete(user_id):
        user_id = (user_id or "").strip()
        had = gallery.delete(user_id)
        n = log.delete(user_id)
        return f"Deleted embeddings: {had}; deleted {n} log rows for '{user_id}'."

    def export():
        return log.export_attendance(tmp / f"attendance_{datetime.now():%Y%m%d_%H%M%S}.csv")

    def show_log():
        return pd.DataFrame(log.rows), ", ".join(gallery.ids()) or "(empty)"

    with gr.Blocks(title="Face kiosk - CSE437 P4") as app:
        gr.Markdown("## Face verification kiosk with liveness detection\n"
                    f"Embedding: `{pipe.model_name}` | PAD: `{pipe.combo}` | "
                    f"{'session-only (nothing persists)' if session else 'persistent encrypted store'}")
        with gr.Tab("Kiosk (webcam)"):
            with gr.Row():
                cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Camera")
                out = gr.Image(label="Result")
            status = gr.Textbox(label="Status")
            cam.stream(kiosk, inputs=cam, outputs=[out, status])
        with gr.Tab("Enrol"):
            uid = gr.Textbox(label="ID / name")
            files = gr.File(file_count="multiple", type="filepath", label="Images (e.g. LFW identity)")
            snap = gr.Image(sources=["webcam", "upload"], type="numpy", label="or snapshot")
            skip = gr.Checkbox(label="Skip liveness check (enrolling from dataset photos)", value=False)
            emsg = gr.Textbox(label="Result")
            gr.Button("Enrol").click(enroll, [uid, files, snap, skip], emsg)
        with gr.Tab("Verify / identify"):
            with gr.Row():
                q = gr.Image(sources=["upload", "webcam"], type="numpy", label="Probe")
                qa = gr.Image(label="Result")
            claim = gr.Textbox(label="Claimed ID (empty = 1:N identification)")
            qt = gr.Textbox(label="Details", lines=6)
            gr.Button("Run").click(check, [q, claim], [qa, qt])
        with gr.Tab("Liveness test"):
            lf = gr.File(file_count="multiple", type="filepath", label="Images")
            ltab = gr.Dataframe()
            gr.Button("Score").click(liveness_batch, lf, ltab)
        with gr.Tab("Privacy & attendance"):
            did = gr.Textbox(label="Delete my data: ID")
            dmsg = gr.Textbox(label="Result")
            gr.Button("Delete my data").click(delete, did, dmsg)
            ef = gr.File(label="Attendance CSV")
            gr.Button("Export attendance").click(export, None, ef)
            lt, gi = gr.Dataframe(label="Event log (IDs, timestamps, scores only)"), gr.Textbox(label="Enrolled IDs")
            gr.Button("Refresh").click(show_log, None, [lt, gi])
    return app


def main():
    p = base_parser(__doc__)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    seed_everything(cfg["seed"])
    build(cfg).launch(server_name=cfg["demo"]["host"], server_port=cfg["demo"]["port"])


if __name__ == "__main__":
    main()
