"""Step 4 (C11, F5): Gradio kiosk - webcam detection -> liveness -> verification, attendance export.

    python demo.py            # http://127.0.0.1:7860
Session-only by default: embeddings live in memory with an ephemeral key; logs are deleted on exit.

Demo-only sound/visual upgrade: the webcam tab smooths the attack score over
several frames (src/fvpad/kiosk_ui.py), shows a status banner, score bars and
step lights, and plays browser-generated Web Audio sounds on state
transitions. No pipeline code, threshold or reported number is affected.
"""
import atexit
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2
import gradio as gr
import pandas as pd

import _bootstrap  # noqa: F401
from fvpad.align import crop_square
from fvpad.config import base_parser, load_config
from fvpad.detect import pick_main_face
from fvpad.kiosk_ui import (KioskStateMachine, banner_html, draw_display_frame,
                            liveness_bar_html, similarity_bar_html, steps_html, ui_settings)
from fvpad.pipeline import KioskPipeline, annotate
from fvpad.privacy import EncryptedGallery, EventLog, get_key
from fvpad.utils import imread, seed_everything

# All sounds are synthesised in the browser with the Web Audio API
# (oscillators only) - no audio files, nothing to license or download.
SOUND_JS = """
window.__kioskCtx = window.__kioskCtx || null;
window.__kioskEnsure = function () {
  if (!window.__kioskCtx) {
    try { window.__kioskCtx = new (window.AudioContext || window.webkitAudioContext)(); } catch (e) {}
  }
  if (window.__kioskCtx && window.__kioskCtx.state === 'suspended') { window.__kioskCtx.resume(); }
};
document.addEventListener('pointerdown', function () { window.__kioskEnsure(); });
function __tone(freq, at, dur, type, vol) {
  const ctx = window.__kioskCtx; if (!ctx) return;
  const o = ctx.createOscillator(), g = ctx.createGain();
  o.type = type; o.frequency.value = freq;
  g.gain.setValueAtTime(0.0001, at);
  g.gain.exponentialRampToValueAtTime(vol, at + 0.02);
  g.gain.exponentialRampToValueAtTime(0.0001, at + dur);
  o.connect(g); g.connect(ctx.destination);
  o.start(at); o.stop(at + dur + 0.05);
}
window.__kioskPlay = function (evt, enabled) {
  if (!enabled || !evt) return;
  window.__kioskEnsure();
  const ctx = window.__kioskCtx; if (!ctx) return;
  const name = String(evt).split('#')[0];
  const t = ctx.currentTime + 0.02;
  if (name === 'face_detected') { __tone(880, t, 0.12, 'sine', 0.08); }
  else if (name === 'verified') { __tone(660, t, 0.15, 'sine', 0.15); __tone(990, t + 0.16, 0.22, 'sine', 0.15); }
  else if (name === 'spoof') { for (let i = 0; i < 3; i++) { __tone(180, t + i * 0.18, 0.12, 'square', 0.12); } }
  else if (name === 'unknown') { __tone(520, t, 0.15, 'sine', 0.13); __tone(330, t + 0.16, 0.25, 'sine', 0.13); }
  else if (name === 'prompt') { __tone(520, t, 0.18, 'sine', 0.05); }
};
"""

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def check_required_files(cfg):
    """Fail fast with a clear message (no traceback) if the model files the
    kiosk needs are not on disk yet."""
    models_dir = Path(cfg["paths"]["models_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    needed = [models_dir / "pad" / "cnn_best.pt",
              models_dir / "pad" / "thresholds.json",
              results_dir / "verification_thresholds.json"]
    missing = [p for p in needed if not p.exists()]
    if missing:
        print("Cannot start the kiosk - required file(s) missing:")
        for p in missing:
            print(f"  - {p}")
        print("The models/ files come from the Kaggle export.zip: unzip it next to the repo "
              "so that models/ sits in the repo root (models/ is NOT in git). "
              "results/ is committed in the repo - make sure your clone is up to date.")
        sys.exit(1)


def build(cfg):
    dcfg = cfg["demo"]
    ui = ui_settings(cfg)
    session = dcfg["session_only"]
    gallery = EncryptedGallery(get_key(session), None if session else dcfg["gallery_path"])
    log = EventLog(None if session else dcfg["log_path"])
    tmp = Path(tempfile.mkdtemp(prefix="fvpad_"))
    if session:
        atexit.register(lambda: (gallery.wipe(), log.wipe(), [f.unlink() for f in tmp.glob("*")]))
    pipe = KioskPipeline(cfg, gallery)
    cooldown = dcfg["checkin_cooldown_s"]
    machine = KioskStateMachine(pipe.pad_thr, pipe.match_thr,
                                smoothing_frames=ui["smoothing_frames"],
                                reset_after_s=ui["reset_after_s"],
                                ding_cooldown_s=ui["ding_cooldown_s"],
                                prompt_after_s=ui["prompt_after_s"])
    last_sound = [""]  # last emitted sound event; re-sent unchanged so .change only fires on new events

    def to_bgr(rgb):
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def to_rgb(bgr):
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def try_checkin(identity, match_score, spoof_score):
        """Log a check-in honouring the existing cooldown. Returns a note."""
        last = log.last_checkin(identity)
        if last is None or (datetime.now() - last).total_seconds() > cooldown:
            log.add(identity, match_score, spoof_score, "checked_in")
            return f"checked in: {identity}"
        return f"already checked in: {identity}"

    # ---- kiosk (webcam stream, sound + visual feedback)
    def kiosk(frame):
        if frame is None:
            view = machine.update(time.time(), False)
            return (None, banner_html(view.state), liveness_bar_html(None, pipe.pad_thr),
                    similarity_bar_html(None, pipe.match_thr), steps_html(view.state),
                    view.state, last_sound[0])
        img = to_bgr(frame)
        r = pipe.analyse(img, stop_on_attack=False)  # both scores always available
        known = r["status"] in ("identified", "verified")
        view = machine.update(time.time(), r["face"] is not None,
                              attack_score=r["spoof_score"],
                              identity=r["identity"] if known else None,
                              match_score=r["match_score"])
        note = ""
        if view.log_event == "checked_in":
            note = try_checkin(view.identity, r["match_score"], r["spoof_score"])
        elif view.log_event in ("spoof_rejected", "unknown"):
            log.add(r["identity"] or "-", r["match_score"], r["spoof_score"], view.log_event)
        if view.sound:
            last_sound[0] = view.sound
        msg = note or view.state
        if view.identity:
            msg = f"{msg}: {view.identity}"
        msg += f"  |  {r['timings']['total_ms']:.0f} ms"
        return (to_rgb(draw_display_frame(img, r["face"], view.state)),
                banner_html(view.state, view.identity),
                liveness_bar_html(view.smoothed_attack, pipe.pad_thr),
                similarity_bar_html(r["match_score"], pipe.match_thr),
                steps_html(view.state), msg, last_sound[0])

    # ---- enrolment (webcam snapshot, image files, a whole folder, or LFW images for the viva)
    def enroll(user_id, files, folder_files, snap, skip_live):
        user_id = (user_id or "").strip()
        if not user_id:
            return "Enter an ID first."
        paths = list(files or []) + [f for f in (folder_files or [])
                                     if Path(f).suffix.lower() in IMAGE_SUFFIXES]
        imgs = [imread(f) for f in paths]
        imgs = [im for im in imgs if im is not None]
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

    # ---- 1:1 / 1:N on uploaded images (both scores shown even for a spoof;
    #      the decision still stays "spoof")
    def check(img_rgb, claimed, add_attendance):
        if img_rgb is None:
            return None, ""
        img = to_bgr(img_rgb)
        r = pipe.analyse(img, claimed_id=(claimed or "").strip() or None, stop_on_attack=False)
        attack = r["spoof_score"] is not None and r["spoof_score"] >= pipe.pad_thr
        decision = "spoof" if attack else r["status"]
        note = ""
        if add_attendance and not attack and r["status"] in ("identified", "verified"):
            note = try_checkin(r["identity"], r["match_score"], r["spoof_score"])
        shown = dict(r)
        if attack:
            shown["status"] = "spoof_rejected"  # red box; decision stays spoof
        txt = (f"status: {r['status']}\ndecision: {decision}\nidentity: {r['identity']}\n"
               f"match score: {r['match_score']}\nattack score: {r['spoof_score']}\n"
               f"threshold (match): {pipe.match_thr:.3f}\n"
               f"threshold (PAD, {pipe.combo}): {pipe.pad_thr:.3f}")
        if note:
            txt += f"\nattendance: {note}"
        return to_rgb(annotate(img, shown)), txt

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

    with gr.Blocks(title="Face kiosk - CSE437 P4", js=SOUND_JS) as app:
        gr.Markdown("## Face verification kiosk with liveness detection\n"
                    f"Embedding: `{pipe.model_name}` | PAD: `{pipe.combo}` | "
                    f"{'session-only (nothing persists)' if session else 'persistent encrypted store'}")
        with gr.Tab("Kiosk (webcam)"):
            banner = gr.HTML(banner_html("no_face"))
            with gr.Row():
                cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Camera")
                out = gr.Image(label="Result")
            steps = gr.HTML(steps_html("no_face"))
            with gr.Row():
                live_bar = gr.HTML(liveness_bar_html(None, pipe.pad_thr))
                sim_bar = gr.HTML(similarity_bar_html(None, pipe.match_thr))
            status = gr.Textbox(label="Status")
            with gr.Row():
                sound_on = gr.Checkbox(label="Sound On/Off", value=ui["sound_enabled"])
                gr.Markdown("🔊 Click **Sound On** once to enable audio "
                            "(browsers block sound until you click).")
            sound_evt = gr.Textbox(visible=False)
            sound_on.change(None, inputs=None, js="() => { window.__kioskEnsure(); }")
            sound_evt.change(None, inputs=[sound_evt, sound_on],
                             js="(v, on) => { window.__kioskPlay(v, on); }")
            cam.stream(kiosk, inputs=cam,
                       outputs=[out, banner, live_bar, sim_bar, steps, status, sound_evt])
        with gr.Tab("Enrol"):
            uid = gr.Textbox(label="ID / name")
            files = gr.File(file_count="multiple", type="filepath", label="Images (e.g. LFW identity)")
            folder = gr.File(file_count="directory", type="filepath",
                             label="…or a whole folder of images (e.g. one LFW identity)")
            snap = gr.Image(sources=["webcam", "upload"], type="numpy", label="or snapshot")
            skip = gr.Checkbox(label="Skip liveness check (enrolling from dataset photos)", value=False)
            emsg = gr.Textbox(label="Result")
            gr.Button("Enrol").click(enroll, [uid, files, folder, snap, skip], emsg)
        with gr.Tab("Verify / identify"):
            with gr.Row():
                q = gr.Image(sources=["upload", "webcam"], type="numpy", label="Probe")
                qa = gr.Image(label="Result")
            claim = gr.Textbox(label="Claimed ID (empty = 1:N identification)")
            add_att = gr.Checkbox(label="Add to attendance", value=True)
            qt = gr.Textbox(label="Details", lines=7)
            gr.Button("Run").click(check, [q, claim, add_att], [qa, qt])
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
    check_required_files(cfg)
    seed_everything(cfg["seed"])
    build(cfg).launch(server_name=cfg["demo"]["host"], server_port=cfg["demo"]["port"])


if __name__ == "__main__":
    main()
