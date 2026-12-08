"""Step 4 (C11, F5): Gradio kiosk - webcam detection -> liveness -> verification, attendance export.

    python demo.py                                  # http://127.0.0.1:7860
    python demo.py --config configs/kiosk.yaml      # CNN-only liveness (deployed system)
    python demo.py --config configs/kiosk.yaml --share
        # also prints a public gradio.live URL for remote testing (demo.share
        # in the config does the same); share is OFF by default.

Session-only by default: embeddings live in memory with an ephemeral key; logs are deleted on exit.

Demo-only v2 interface: dark-glass layout (top bar with live status pills,
circular score gauges, step lights, session counters, attendance log view)
rendered by src/fvpad/kiosk_ui.py. The webcam tab smooths the attack score
over several frames, and plays browser-generated Web Audio sounds on state
transitions. No pipeline code, threshold or reported number is affected.
"""
import atexit
import sys
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from fvpad.align import crop_square
from fvpad.config import base_parser, load_config
from fvpad.detect import pick_main_face
from fvpad.kiosk_ui import (FpsMeter, KioskStateMachine, SessionCounters, draw_display_frame,
                            log_table_html, result_panel_html, topbar_html, ui_settings)
from fvpad.pipeline import KioskPipeline, annotate
from fvpad.privacy import EncryptedGallery, EventLog, get_key
from fvpad.utils import imread, seed_everything

# All sounds are synthesised in the browser with the Web Audio API
# (oscillators only) - no audio files, nothing to license or download.
# The AudioContext is created/resumed on the FIRST pointer-down anywhere on
# the page (browsers refuse audio before a user gesture), and the "Test
# sound" button next to the Sound toggle plays the verified chime on click
# so the user can confirm audio works.
SOUND_JS = """
window.__kioskCtx = window.__kioskCtx || null;
window.__kioskEnsure = function () {
  if (!window.__kioskCtx) {
    try { window.__kioskCtx = new (window.AudioContext || window.webkitAudioContext)(); } catch (e) {}
  }
  if (window.__kioskCtx && window.__kioskCtx.state === 'suspended') { window.__kioskCtx.resume(); }
};
document.addEventListener('pointerdown', function () { window.__kioskEnsure(); });
document.addEventListener('keydown', function () { window.__kioskEnsure(); });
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

# v2 dark-glass page styling (component colours only - layout is Gradio's).
KIOSK_CSS = """
.gradio-container { background: #070d18 !important; }
.gradio-container .label-wrap, .gradio-container label { color: #8fb0d0 !important; }
.gradio-container .tab-nav button { color: #b9cfe4 !important; }
.gradio-container .tab-nav button.selected { color: #ffffff !important; border-color: #1667c4 !important; }
.gradio-container .block { border-color: rgba(130,175,225,.16) !important; }
footer { display: none !important; }
"""

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
_DETECTOR_LABELS = {"yunet": "YuNet", "haar": "Haar", "hog": "HOG"}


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
    fps_meter = FpsMeter()
    counters = SessionCounters()
    det_label = _DETECTOR_LABELS.get(str(cfg["detection"]["default"]).lower(),
                                     str(cfg["detection"]["default"]).title())
    last_sound = [""]  # last emitted sound event; re-sent unchanged so .change only fires on new events
    last_log_html = [log_table_html(log.rows)]

    def topbar(fps=None, sound_on=None):
        return topbar_html(det_label, pipe.model_name, pipe.combo, fps,
                           ui["sound_enabled"] if sound_on is None else sound_on)

    def to_bgr(frame):
        """Webcam/upload frame (RGB) -> BGR, tolerating grey/RGBA/float input."""
        a = np.asarray(frame)
        if a.dtype != np.uint8:
            a = (np.clip(a, 0, 1) * 255).astype(np.uint8) if a.max() <= 1.0 \
                else np.clip(a, 0, 255).astype(np.uint8)
        if a.ndim == 2:
            return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        if a.shape[2] == 4:
            return cv2.cvtColor(a, cv2.COLOR_RGBA2BGR)
        return cv2.cvtColor(a, cv2.COLOR_RGB2BGR)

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
    def kiosk(frame, sound_flag=True):
        now = time.time()
        fps = fps_meter.tick(now)
        bar = topbar(fps, sound_flag)
        valid = isinstance(frame, np.ndarray) and frame.ndim in (2, 3) and frame.size > 0
        if not valid:
            view = machine.update(now, False)
            if view.sound:
                last_sound[0] = view.sound
            return (None, result_panel_html(view.state, None, None, None,
                                            pipe.pad_thr, pipe.match_thr),
                    bar, counters.counters_html(), last_log_html[0],
                    view.state, last_sound[0])
        img = to_bgr(frame)
        err = None
        try:
            r = pipe.analyse(img, stop_on_attack=False)  # both scores always available
        except Exception as e:  # never let one bad frame kill the stream
            traceback.print_exc()
            err = f"error: {e}"
            r = {"face": None, "spoof_score": None, "match_score": None,
                 "identity": None, "status": "no_face", "timings": {"total_ms": 0.0}}
        known = r["status"] in ("identified", "verified")
        view = machine.update(now, r["face"] is not None,
                              attack_score=r["spoof_score"],
                              identity=r["identity"] if known else None,
                              match_score=r["match_score"])
        note = ""
        if view.log_event == "checked_in":
            note = try_checkin(view.identity, r["match_score"], r["spoof_score"])
        elif view.log_event in ("spoof_rejected", "unknown"):
            log.add(r["identity"] or "-", r["match_score"], r["spoof_score"], view.log_event)
        if view.log_event:
            counters.record(view.log_event)
            last_log_html[0] = log_table_html(log.rows)
        if view.sound:
            last_sound[0] = view.sound
        msg = err or note or view.state
        if view.identity and view.identity not in msg:
            msg = f"{msg}: {view.identity}"
        msg += f"  |  {r['timings']['total_ms']:.0f} ms"
        return (to_rgb(draw_display_frame(img, r["face"], view.state)),
                result_panel_html(view.state, view.identity, view.smoothed_attack,
                                  r["match_score"], pipe.pad_thr, pipe.match_thr),
                bar, counters.counters_html(), last_log_html[0], msg, last_sound[0])

    # ---- enrolment (webcam snapshot, image files, a whole folder, or LFW images
    #      for the viva). A GENERATOR: every step yields a visible status line,
    #      and every exit path - success or failure - ends with a clear message
    #      in the status box, so a click can never be a silent no-op.
    def enroll(user_id, files, folder_files, snap, skip_live):
        def ids_now():
            return ", ".join(gallery.ids()) or "(empty)"
        try:
            user_id = (user_id or "").strip()
            if not user_id:
                yield "❌ Enrol failed: enter an ID first (step 0/4).", ids_now()
                return
            yield f"1/4 · ID received: '{user_id}' — collecting images…", ids_now()
            paths = list(files or []) + [f for f in (folder_files or [])
                                         if Path(f).suffix.lower() in IMAGE_SUFFIXES]
            imgs = [imread(f) for f in paths]
            imgs = [im for im in imgs if im is not None]
            if snap is not None:
                imgs.append(to_bgr(snap))
            if not imgs:
                yield (f"❌ Enrol failed for '{user_id}': provide at least one image "
                       f"(image files, a folder, or a webcam snapshot)."), ids_now()
                return
            yield f"2/4 · {len(imgs)} image(s) loaded — detecting faces…", ids_now()
            ok, notes = 0, []
            for i, img in enumerate(imgs):
                face = pick_main_face(pipe.detector.detect(img), img.shape, "largest")
                if face is None:
                    notes.append(f"image {i + 1}: no face found")
                    yield (f"3/4 · image {i + 1}: ⚠️ no face found — skipped "
                           f"({ok} saved so far)…"), ids_now()
                    continue
                yield f"3/4 · image {i + 1}: face detected — checking liveness…", ids_now()
                if dcfg["require_liveness_on_enroll"] and not skip_live:
                    s, attack = pipe.liveness(img, face)
                    if attack:
                        notes.append(f"image {i + 1}: rejected as presentation attack ({s:.2f})")
                        yield (f"3/4 · image {i + 1}: ❌ rejected as presentation attack "
                               f"({s:.2f}) — skipped…"), ids_now()
                        continue
                gallery.enroll(user_id, pipe.embed_face(img, face))
                ok += 1
                yield f"3/4 · image {i + 1}: embedding saved ✓ ({ok} so far)…", ids_now()
            if ok:
                tail = (" Notes: " + "; ".join(notes)) if notes else ""
                yield (f"4/4 · ✅ Enrolled {ok} template(s) for '{user_id}'. "
                       f"Now try the Kiosk tab.{tail}"), ids_now()
            else:
                yield (f"❌ Enrol failed for '{user_id}': no usable face. "
                       + "; ".join(notes)), ids_now()
        except Exception as e:  # a visible message, never silence
            traceback.print_exc()
            yield f"❌ Enrol failed: {e}", ids_now()

    # ---- 1:1 / 1:N on uploaded images (both scores shown even for a spoof;
    #      the decision still stays "spoof")
    def check(img_rgb, claimed, add_attendance):
        if img_rgb is None:
            return None, ""
        try:
            img = to_bgr(img_rgb)
            r = pipe.analyse(img, claimed_id=(claimed or "").strip() or None, stop_on_attack=False)
        except Exception as e:
            traceback.print_exc()
            return None, f"error: {e}"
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

    with gr.Blocks(title="Face Verification & Liveness Kiosk", js=SOUND_JS, css=KIOSK_CSS) as app:
        topbar_view = gr.HTML(topbar())
        gr.Markdown(f"Embedding: `{pipe.model_name}` | PAD: `{pipe.combo}` | "
                    f"{'session-only (nothing persists)' if session else 'persistent encrypted store'}")
        with gr.Tab("Kiosk (webcam)"):
            with gr.Row():
                with gr.Column(scale=3):
                    cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Live Camera")
                    out = gr.Image(label="Result — face guide, brackets and box are drawn here")
                with gr.Column(scale=2):
                    panel = gr.HTML(result_panel_html("no_face", None, None, None,
                                                      pipe.pad_thr, pipe.match_thr))
            with gr.Row():
                log_view = gr.HTML(last_log_html[0])
                with gr.Column():
                    gr.HTML('<div style="font-weight:700;font-size:13.5px;color:#eaf3fd;'
                            'padding:2px 2px 8px">📊 THIS SESSION — live counters</div>')
                    counters_view = gr.HTML(counters.counters_html())
            status = gr.Textbox(label="Status")
            with gr.Row():
                sound_on = gr.Checkbox(label="Sound On/Off", value=ui["sound_enabled"])
                test_btn = gr.Button("🔊 Test sound")
                gr.Markdown("Sounds play on state changes. If you hear nothing, click "
                            "**Test sound** once — browsers only allow audio after a click.")
            sound_evt = gr.Textbox(visible=False)
            sound_on.change(None, inputs=None, js="() => { window.__kioskEnsure(); }")
            test_btn.click(None, inputs=None,
                           js="() => { window.__kioskEnsure(); window.__kioskPlay('verified#test', true); }")
            sound_evt.change(None, inputs=[sound_evt, sound_on],
                             js="(v, on) => { window.__kioskPlay(v, on); }")
            cam.stream(kiosk, inputs=[cam, sound_on],
                       outputs=[out, panel, topbar_view, counters_view, log_view, status, sound_evt])
        with gr.Tab("Enrol"):
            with gr.Row():
                with gr.Column(scale=3):
                    uid = gr.Textbox(label="ID / name")
                    snap = gr.Image(sources=["webcam", "upload"], type="numpy",
                                    label="Snapshot (webcam or upload)", height=300)
                    skip = gr.Checkbox(label="Skip liveness check (enrolling from dataset photos)",
                                       value=False)
                    enrol_btn = gr.Button("Enrol", variant="primary")
                with gr.Column(scale=2):
                    files = gr.File(file_count="multiple", type="filepath",
                                    label="…or upload image files (e.g. an LFW identity)")
                    folder = gr.File(file_count="directory", type="filepath",
                                     label="…or a whole folder of images")
                    emsg = gr.Textbox(label="Enrol status — every step shows here", lines=4)
                    eids = gr.Textbox(label="Enrolled IDs (watch your ID appear here)")
            enrol_btn.click(enroll, [uid, files, folder, snap, skip], [emsg, eids])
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
    p.add_argument("--share", action="store_true",
                   help="also create a public gradio.live URL for remote testing "
                        "(same as demo.share: true in the config; off by default)")
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    check_required_files(cfg)
    seed_everything(cfg["seed"])
    share = bool(a.share or ui_settings(cfg)["share"])
    if share:
        print("Share link enabled: a public gradio.live URL will be printed below. "
              "Anyone with the link can open the kiosk while it runs.")
    build(cfg).launch(server_name=cfg["demo"]["host"], server_port=cfg["demo"]["port"],
                      share=share)


if __name__ == "__main__":
    main()
