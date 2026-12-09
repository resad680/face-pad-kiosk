"""Custom web kiosk - the v2 design (face-kiosk-interface-v2.html) as a real,
fully wired page, served by FastAPI on the SAME pipeline as demo.py.

    python webui.py --config configs/kiosk.yaml     # http://127.0.0.1:7860

This is an ADDITIVE alternative front-end: demo.py (Gradio) is untouched and
keeps working. Everything below the HTTP layer mirrors demo.py exactly -
same config loading, same KioskPipeline / EncryptedGallery / EventLog
construction, same KioskStateMachine smoothing, same thresholds
(pipe.pad_thr / pipe.match_thr), same check-in cooldown, same enrol steps
and messages, same delete/export behaviour. No pipeline code, threshold or
reported number is affected.

Privacy (F5) is unchanged: frames are analysed in memory and never saved;
the log holds only ID / timestamp / scores / decision; embeddings live in
the existing encrypted gallery. The face-mesh drawn over the camera feed is
a decorative visual overlay only - the real detector returns 5 landmarks.

Sounds are synthesised in the browser with the Web Audio API (oscillators
only, the same note patterns as demo.py) - no audio files.
"""
import atexit
import base64
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import Body, FastAPI, File, Form, UploadFile
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse,
                               Response)

import _bootstrap  # noqa: F401
from fvpad.config import base_parser, load_config
from fvpad.detect import pick_main_face
from fvpad.kiosk_ui import (FpsMeter, KioskStateMachine, SessionCounters,
                            ui_settings)
from fvpad.pipeline import KioskPipeline
from fvpad.privacy import EncryptedGallery, EventLog, get_key
from fvpad.utils import seed_everything

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
_DETECTOR_LABELS = {"yunet": "YuNet", "haar": "Haar", "hog": "HOG"}


def check_required_files(cfg):
    """Fail fast with a clear message (no traceback) if the model files the
    kiosk needs are not on disk yet. (Same check as demo.py.)"""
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


def decode_image(data):
    """Raw image bytes -> BGR array (what the pipeline expects), or None."""
    if not data:
        return None
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    return img


def decode_data_url(data):
    """A base64 JPEG data URL (or bare base64) -> BGR array, or None."""
    if not data or not isinstance(data, str):
        return None
    if "," in data:
        data = data.split(",", 1)[1]
    try:
        raw = base64.b64decode(data)
    except Exception:
        return None
    return decode_image(raw)


def build_app(cfg):
    dcfg = cfg["demo"]
    ui = ui_settings(cfg)
    session = dcfg["session_only"]
    gallery = EncryptedGallery(get_key(session), None if session else dcfg["gallery_path"])
    log = EventLog(None if session else dcfg["log_path"])
    tmp = Path(tempfile.mkdtemp(prefix="fvpad_webui_"))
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
    lock = threading.Lock()  # the state machine / gallery / log are not thread-safe
    page_html = render_page(det_label, pipe.model_name, pipe.combo,
                            pipe.pad_thr, pipe.match_thr, ui["sound_enabled"])

    def counters_dict():
        return {"total": counters.total, "granted": counters.granted,
                "spoof": counters.spoof, "unknown": counters.unknown}

    def log_rows(limit=8):
        return [dict(r) for r in log.rows[-limit:]]

    def try_checkin(identity, match_score, spoof_score):
        """Log a check-in honouring the existing cooldown. Returns a note."""
        last = log.last_checkin(identity)
        if last is None or (datetime.now() - last).total_seconds() > cooldown:
            log.add(identity, match_score, spoof_score, "checked_in")
            return f"checked in: {identity}"
        return f"already checked in: {identity}"

    # ---- one kiosk step: logic identical to demo.py's kiosk() handler,
    #      minus the Gradio rendering (the page renders from this JSON).
    def process_frame(img):
        now = time.time()
        fps = fps_meter.tick(now)
        if img is None:
            view = machine.update(now, False)
            return {"state": view.state, "identity": None,
                    "liveness_score": None, "attack_score": view.smoothed_attack,
                    "similarity_score": None,
                    "pad_thr": pipe.pad_thr, "match_thr": pipe.match_thr,
                    "liveness_threshold": 1.0 - pipe.pad_thr,
                    "face": None, "fps": fps, "counters": counters_dict(),
                    "log": log_rows(), "sound": view.sound,
                    "scan_have": len(machine.buf), "scan_need": machine.n,
                    "message": view.state, "total_ms": 0.0}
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
        msg = err or note or view.state
        if view.identity and view.identity not in msg:
            msg = f"{msg}: {view.identity}"
        msg += f"  |  {r['timings']['total_ms']:.0f} ms"
        face_rel = None
        if r["face"] is not None:
            h, w = img.shape[:2]
            x, y, bw, bh = [float(v) for v in r["face"].bbox]
            face_rel = {"x": x / w, "y": y / h, "w": bw / w, "h": bh / h}
        return {"state": view.state, "identity": view.identity,
                "liveness_score": None if view.smoothed_attack is None
                else 1.0 - view.smoothed_attack,
                "attack_score": view.smoothed_attack,
                "similarity_score": r["match_score"],
                "pad_thr": pipe.pad_thr, "match_thr": pipe.match_thr,
                "liveness_threshold": 1.0 - pipe.pad_thr,
                "face": face_rel, "fps": fps, "counters": counters_dict(),
                "log": log_rows(), "sound": view.sound,
                "scan_have": len(machine.buf), "scan_need": machine.n,
                "message": msg, "total_ms": r["timings"]["total_ms"]}

    # ---- enrolment: the same steps/messages as demo.py's enroll generator,
    #      collected into a list (images arrive as uploads, not paths).
    def run_enrol(user_id, file_imgs, folder_imgs, snap_img, skip_live):
        messages = []

        def ids_now():
            return gallery.ids()

        try:
            user_id = (user_id or "").strip()
            if not user_id:
                messages.append("❌ Enrol failed: enter an ID first (step 0/4).")
                return messages, ids_now()
            messages.append(f"1/4 · ID received: '{user_id}' — collecting images…")
            imgs = [im for im in list(file_imgs) + list(folder_imgs) if im is not None]
            if snap_img is not None:
                imgs.append(snap_img)
            if not imgs:
                messages.append(f"❌ Enrol failed for '{user_id}': provide at least one image "
                                f"(image files, a folder, or a webcam snapshot).")
                return messages, ids_now()
            messages.append(f"2/4 · {len(imgs)} image(s) loaded — detecting faces…")
            ok, notes = 0, []
            for i, img in enumerate(imgs):
                face = pick_main_face(pipe.detector.detect(img), img.shape, "largest")
                if face is None:
                    notes.append(f"image {i + 1}: no face found")
                    messages.append(f"3/4 · image {i + 1}: ⚠️ no face found — skipped "
                                    f"({ok} saved so far)…")
                    continue
                messages.append(f"3/4 · image {i + 1}: face detected — checking liveness…")
                if dcfg["require_liveness_on_enroll"] and not skip_live:
                    s, attack = pipe.liveness(img, face)
                    if attack:
                        notes.append(f"image {i + 1}: rejected as presentation attack ({s:.2f})")
                        messages.append(f"3/4 · image {i + 1}: ❌ rejected as presentation attack "
                                        f"({s:.2f}) — skipped…")
                        continue
                gallery.enroll(user_id, pipe.embed_face(img, face))
                ok += 1
                messages.append(f"3/4 · image {i + 1}: embedding saved ✓ ({ok} so far)…")
            if ok:
                tail = (" Notes: " + "; ".join(notes)) if notes else ""
                messages.append(f"4/4 · ✅ Enrolled {ok} template(s) for '{user_id}'. "
                                f"Now try the live camera above.{tail}")
            else:
                messages.append(f"❌ Enrol failed for '{user_id}': no usable face. "
                                + "; ".join(notes))
        except Exception as e:  # a visible message, never silence
            traceback.print_exc()
            messages.append(f"❌ Enrol failed: {e}")
        return messages, ids_now()

    app = FastAPI(title="Face Verification & Liveness Kiosk")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTMLResponse(page_html)

    @app.post("/api/frame")
    def api_frame(payload: dict = Body(...)):
        img = decode_data_url(payload.get("image"))
        with lock:
            return process_frame(img)

    @app.post("/api/enrol")
    def api_enrol(uid: str = Form(""), skip_liveness: bool = Form(False),
                  files: list[UploadFile] = File(default=[]),
                  folder_files: list[UploadFile] = File(default=[]),
                  snapshot: UploadFile = File(default=None)):
        file_imgs = [decode_image(f.file.read()) for f in files or []]
        folder_imgs = [decode_image(f.file.read()) for f in folder_files or []
                       if Path(f.filename or "").suffix.lower() in IMAGE_SUFFIXES]
        snap_img = decode_image(snapshot.file.read()) if snapshot is not None else None
        with lock:
            messages, ids = run_enrol(uid, file_imgs, folder_imgs, snap_img, skip_liveness)
        return {"messages": messages, "enrolled_ids": ids}

    @app.get("/api/state")
    def api_state():
        return {"enrolled_ids": gallery.ids(), "counters": counters_dict(),
                "log": log_rows(), "detector": det_label,
                "model_name": pipe.model_name, "combo": pipe.combo,
                "pad_thr": pipe.pad_thr, "match_thr": pipe.match_thr}

    @app.post("/api/delete")
    def api_delete(payload: dict = Body(...)):
        user_id = (payload.get("uid") or "").strip()
        with lock:
            had = gallery.delete(user_id)
            n = log.delete(user_id)
        return {"message": f"Deleted embeddings: {had}; deleted {n} log rows for '{user_id}'.",
                "enrolled_ids": gallery.ids(), "log": log_rows()}

    @app.get("/api/export")
    def api_export():
        path = log.export_attendance(tmp / f"attendance_{datetime.now():%Y%m%d_%H%M%S}.csv")
        return FileResponse(path, media_type="text/csv", filename=Path(path).name)

    # -- PWA (installable web app): manifest, runtime-drawn icons, worker --
    @app.get("/manifest.webmanifest")
    def pwa_manifest():
        return JSONResponse(PWA_MANIFEST, media_type="application/manifest+json")

    @app.get("/icon-192.png")
    def pwa_icon_192():
        return Response(_icon_png(192), media_type="image/png")

    @app.get("/icon-512.png")
    def pwa_icon_512():
        return Response(_icon_png(512), media_type="image/png")

    @app.get("/sw.js")
    def pwa_service_worker():
        return Response(SW_JS, media_type="application/javascript")

    return app


def render_page(det_label, model_name, combo, pad_thr, match_thr, sound_on):
    """The v2 design page with the live values baked in (real detector /
    embedding / PAD names and the pipeline's own thresholds - never
    hard-coded scores)."""
    return (PAGE_HTML
            .replace("%%DET_LABEL%%", str(det_label))
            .replace("%%MODEL_NAME%%", str(model_name))
            .replace("%%COMBO%%", str(combo))
            .replace("%%COMBO_UPPER%%", str(combo).upper())
            .replace("%%LIVE_THR%%", f"{1.0 - float(pad_thr):.2f}")
            .replace("%%MATCH_THR%%", f"{float(match_thr):.2f}")
            .replace("%%SOUND_ON%%", "true" if sound_on else "false")
            .replace("%%SOUND_LABEL%%", "ON" if sound_on else "OFF"))


def main():
    p = base_parser(__doc__)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    check_required_files(cfg)
    seed_everything(cfg["seed"])
    app = build_app(cfg)
    uvicorn.run(app, host=cfg["demo"]["host"], port=cfg["demo"]["port"])


# ---------------------------------------------------------------------------
# PWA support (installable web app): manifest, icons drawn at runtime with
# PIL (no binary assets in the repo) and a network-first service worker.
# ---------------------------------------------------------------------------
_PAGE_BG = "#070d18"          # the page's own body background

PWA_MANIFEST = {
    "name": "Face Verification & Liveness Kiosk",
    "short_name": "Face Kiosk",
    "start_url": "/",
    "scope": "/",
    "display": "standalone",
    "background_color": _PAGE_BG,
    "theme_color": _PAGE_BG,
    "icons": [
        {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png",
         "purpose": "any"},
        {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png",
         "purpose": "any"},
    ],
}

SW_JS = """// Face Kiosk service worker.
// Network-first for navigations and /api/ calls: the live UI, scores and
// session state must never be served stale. Only the static PWA assets
// (icons, manifest) are cached, purely as an offline fallback.
var CACHE = 'face-kiosk-v1';
var STATIC = ['/icon-192.png', '/icon-512.png', '/manifest.webmanifest'];

self.addEventListener('install', function (e) {
  e.waitUntil(
    caches.open(CACHE).then(function (c) { return c.addAll(STATIC); })
      .then(function () { return self.skipWaiting(); })
  );
});

self.addEventListener('activate', function (e) {
  e.waitUntil(
    caches.keys().then(function (keys) {
      return Promise.all(keys.map(function (k) {
        return k === CACHE ? null : caches.delete(k);
      }));
    }).then(function () { return self.clients.claim(); })
  );
});

self.addEventListener('fetch', function (e) {
  var path = new URL(e.request.url).pathname;
  if (STATIC.indexOf(path) !== -1) {
    e.respondWith(
      caches.match(e.request).then(function (hit) {
        return hit || fetch(e.request).then(function (res) {
          var copy = res.clone();
          caches.open(CACHE).then(function (c) { c.put(e.request, copy); });
          return res;
        });
      })
    );
    return;
  }
  if (e.request.mode === 'navigate') {
    // Network-first; the offline fallback is a plain message, never a
    // stale copy of the page.
    e.respondWith(fetch(e.request).catch(function () {
      return new Response('<!DOCTYPE html><title>Offline</title>' +
        '<body style="background:#070d18;color:#dce8f5;font-family:sans-serif;' +
        'text-align:center;padding-top:40vh">Face Kiosk is offline - ' +
        'check that the kiosk server is running.</body>',
        {headers: {'Content-Type': 'text/html'}});
    }));
    return;
  }
  // /api/* and everything else: straight to the network, never cached.
});
"""

_ICON_CACHE = {}


def _icon_png(size):
    """App icon drawn at runtime with PIL: a dark navy rounded square with
    the kiosk's cyan face guide (oval + landmark mesh + corner brackets).
    Drawn at 512 and downscaled for the smaller size; bytes are cached."""
    if size in _ICON_CACHE:
        return _ICON_CACHE[size]
    import io

    from PIL import Image, ImageDraw

    S = 512
    top, bot = (16, 38, 63), (7, 13, 24)          # navy gradient, top->bottom
    img = Image.new("RGB", (S, S))
    px = img.load()
    for y in range(S):
        t = y / (S - 1)
        row = tuple(round(a + (b - a) * t) for a, b in zip(top, bot))
        for x in range(S):
            px[x, y] = row
    d = ImageDraw.Draw(img, "RGBA")
    cyan, mesh = (111, 227, 255), (64, 165, 205)

    def P(fx, fy):
        return (fx * S, fy * S)

    pts = {"forehead": P(0.50, 0.28), "temple_l": P(0.335, 0.42),
           "temple_r": P(0.665, 0.42), "eye_l": P(0.425, 0.45),
           "eye_r": P(0.575, 0.45), "nose_top": P(0.50, 0.47),
           "nose_tip": P(0.50, 0.575), "cheek_l": P(0.365, 0.60),
           "cheek_r": P(0.635, 0.60), "mouth_l": P(0.445, 0.665),
           "mouth_c": P(0.50, 0.672), "mouth_r": P(0.555, 0.665),
           "chin": P(0.50, 0.755)}
    links = [("forehead", "temple_l"), ("forehead", "temple_r"),
             ("forehead", "eye_l"), ("forehead", "eye_r"),
             ("temple_l", "eye_l"), ("temple_r", "eye_r"),
             ("eye_l", "nose_top"), ("eye_r", "nose_top"),
             ("temple_l", "cheek_l"), ("temple_r", "cheek_r"),
             ("eye_l", "cheek_l"), ("eye_r", "cheek_r"),
             ("nose_top", "nose_tip"), ("cheek_l", "nose_tip"),
             ("cheek_r", "nose_tip"), ("nose_tip", "mouth_c"),
             ("cheek_l", "mouth_l"), ("cheek_r", "mouth_r"),
             ("mouth_l", "mouth_c"), ("mouth_c", "mouth_r"),
             ("mouth_l", "chin"), ("mouth_r", "chin"),
             ("cheek_l", "chin"), ("cheek_r", "chin")]
    for a, b in links:
        d.line([pts[a], pts[b]], fill=mesh + (170,), width=3)
    cx, cy, rx, ry = 0.50 * S, 0.5175 * S, 0.215 * S, 0.2725 * S
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=cyan, width=5)
    for p in pts.values():
        d.ellipse([p[0] - 7, p[1] - 7, p[0] + 7, p[1] + 7], fill=cyan)
    m, arm, w = 44, 60, 11                        # corner brackets
    for x0, y0, dx, dy in ((m, m, 1, 1), (S - m, m, -1, 1),
                           (m, S - m, 1, -1), (S - m, S - m, -1, -1)):
        d.line([(x0, y0), (x0 + dx * arm, y0)], fill=cyan, width=w)
        d.line([(x0, y0), (x0, y0 + dy * arm)], fill=cyan, width=w)
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1],
                                           radius=int(S * 0.22), fill=255)
    out = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    out.paste(img, (0, 0), mask)
    if size != S:
        out = out.resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, "PNG")
    _ICON_CACHE[size] = buf.getvalue()
    return _ICON_CACHE[size]


# ---------------------------------------------------------------------------
# The v2 interface (adapted from face-kiosk-interface-v2.html). Every number
# on this page comes from the server: scores/thresholds from the pipeline,
# FPS measured server-side, counters/log from the live session. The mesh
# drawn over the detected face box is a decorative overlay only.
# ---------------------------------------------------------------------------
PAGE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Face Verification &amp; Liveness Detection — Kiosk</title>
<link rel="manifest" href="/manifest.webmanifest">
<meta name="theme-color" content="#070d18">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<link rel="apple-touch-icon" href="/icon-192.png">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: "Segoe UI", system-ui, -apple-system, Roboto, sans-serif; background: #070d18; color: #dce8f5; }
  @keyframes scanmove { 0%{top:9%} 50%{top:89%} 100%{top:9%} }
  @keyframes blinkdot { 0%,100%{opacity:1} 50%{opacity:.25} }
  @keyframes prog { 0%{width:4%} 55%{width:72%} 100%{width:96%} }
  @keyframes pulse-ring { 0%{box-shadow:0 0 0 0 rgba(61,220,98,.45)} 100%{box-shadow:0 0 0 12px rgba(61,220,98,0)} }
  .wrap { max-width: 1060px; margin: 0 auto; padding: 14px; display: flex; flex-direction: column; gap: 12px; }
  .glass { background: linear-gradient(160deg, rgba(255,255,255,.055), rgba(255,255,255,.02)); border: 1px solid rgba(130,175,225,.16); border-radius: 16px; }
  .topbar { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 12px 16px; flex-wrap: wrap; }
  .brand { display: flex; align-items: center; gap: 12px; }
  .mark { width: 42px; height: 42px; border-radius: 12px; background: linear-gradient(135deg, #1667c4, #00b3c8); display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
  .brand h1 { font-size: 17.5px; font-weight: 800; letter-spacing: .2px; }
  .brand .sub { font-size: 11.5px; color: #8fb0d0; font-style: italic; }
  .pills { display: flex; gap: 7px; flex-wrap: wrap; }
  .pill { display: flex; align-items: center; gap: 6px; font-size: 11.5px; background: rgba(255,255,255,.06); border: 1px solid rgba(130,175,225,.2); border-radius: 999px; padding: 6px 11px; color: #c6daee; }
  .pill i { width: 7px; height: 7px; border-radius: 50%; background: #3ddc62; display: inline-block; }
  .pill b { color: #fff; }
  .preview { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .preview .lbl { font-size: 11.5px; color: #7e99b5; }
  .preview button { border: 1px solid rgba(130,175,225,.25); background: rgba(255,255,255,.04); color: #b9cfe4; font-size: 12px; padding: 6px 14px; border-radius: 999px; cursor: pointer; }
  .preview button.on { background: linear-gradient(135deg, #1667c4, #00a2b8); border-color: transparent; color: #fff; font-weight: 700; }
  .grid { display: grid; grid-template-columns: 1.35fr 1fr; gap: 12px; }
  .grid2 { display: grid; grid-template-columns: 1.65fr 1fr; gap: 12px; }
  @media (max-width: 880px) { .grid, .grid2 { grid-template-columns: 1fr; } }
  .chead { display: flex; align-items: center; justify-content: space-between; padding: 11px 15px; font-weight: 700; font-size: 13.5px; letter-spacing: .3px; }
  .camon { font-size: 11.5px; color: #3ddc62; font-weight: 600; }
  .camon i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #3ddc62; margin-right: 5px; animation: blinkdot 1.4s infinite; }
  .camoff { font-size: 11.5px; color: #ff8a8a; font-weight: 600; }
  .cambody { display: flex; }
  .rail { width: 74px; border-right: 1px solid rgba(130,175,225,.13); padding: 9px; display: flex; flex-direction: column; gap: 8px; }
  .rail .cell { border: 1px solid rgba(130,175,225,.16); border-radius: 9px; height: 56px; display: flex; align-items: center; justify-content: center; background: rgba(255,255,255,.02); }
  .rail .cap { font-size: 8.5px; color: #6f93b5; text-align: center; letter-spacing: .6px; }
  .camwrap { flex: 1; position: relative; min-height: 268px; aspect-ratio: 4/3; display: flex; align-items: center; justify-content: center; background: radial-gradient(ellipse at 50% 42%, #14304f 0%, #081426 74%); overflow: hidden; }
  .camwrap video { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: fill; }
  .guide { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; pointer-events: none; z-index: 2; }
  .facebox { position: absolute; display: none; z-index: 3; pointer-events: none; }
  .facebox .mesh { position: absolute; inset: 0; width: 100%; height: 100%; opacity: .85; }
  .corner { position: absolute; width: 24px; height: 24px; border: 0 solid #6fe3ff; z-index: 3; }
  .c-tl { top: 12px; left: 12px; border-top-width: 3px; border-left-width: 3px; }
  .c-tr { top: 12px; right: 12px; border-top-width: 3px; border-right-width: 3px; }
  .c-bl { bottom: 12px; left: 12px; border-bottom-width: 3px; border-left-width: 3px; }
  .c-br { bottom: 12px; right: 12px; border-bottom-width: 3px; border-right-width: 3px; }
  .facebox .corner { width: 18px; height: 18px; }
  .facebox .c-tl { top: -3px; left: -3px; } .facebox .c-tr { top: -3px; right: -3px; }
  .facebox .c-bl { bottom: -3px; left: -3px; } .facebox .c-br { bottom: -3px; right: -3px; }
  .scanline { position: absolute; left: 5%; right: 5%; height: 2px; background: #6fe3ff; box-shadow: 0 0 16px 4px rgba(111,227,255,.8); animation: scanmove 2.6s ease-in-out infinite; z-index: 2; }
  .camhint { position: absolute; bottom: 10px; left: 0; right: 0; text-align: center; font-size: 12px; color: #a9d4f5; z-index: 3; text-shadow: 0 1px 4px rgba(0,0,0,.7); }
  .lowlight { position: absolute; top: 10px; left: 50%; transform: translateX(-50%); background: rgba(224,169,46,.94); color: #231a00; font-size: 12px; font-weight: 700; padding: 6px 13px; border-radius: 999px; display: none; z-index: 4; box-shadow: 0 2px 10px rgba(0,0,0,.45); white-space: nowrap; }
  .thumbs { display: flex; gap: 8px; padding: 9px 11px; border-top: 1px solid rgba(130,175,225,.13); }
  .thumb { flex: 1; border: 1px solid rgba(130,175,225,.16); border-radius: 9px; height: 50px; display: flex; align-items: center; justify-content: center; background: rgba(255,255,255,.02); }
  .thumb.point { background-image: radial-gradient(#3f7fbd 1.1px, transparent 1.2px); background-size: 7px 7px; }
  .prow { display: flex; align-items: center; gap: 10px; padding: 10px 15px 13px; }
  .ptrack { flex: 1; height: 7px; border-radius: 4px; background: rgba(255,255,255,.08); overflow: hidden; }
  .pfill { height: 7px; border-radius: 4px; background: linear-gradient(90deg, #1667c4, #00c8d8); animation: prog 2.6s ease-in-out infinite; }
  .prow .pt { font-size: 11.5px; color: #8fb0d0; white-space: nowrap; }
  .cambtns { display: flex; gap: 8px; padding: 0 15px 14px; }
  .cambtns button { flex: 1; padding: 9px 6px; border-radius: 9px; font-size: 13px; font-weight: 700; cursor: pointer; border: 1px solid transparent; }
  .b-cap { background: linear-gradient(135deg, #1667c4, #00a2b8); color: #fff; }
  .b-stop { background: rgba(212,58,58,.16); color: #ff8a8a; border-color: rgba(212,58,58,.4) !important; }
  .b-clear { background: rgba(255,255,255,.05); color: #b9cfe4; border-color: rgba(130,175,225,.25) !important; }
  .statusbox { margin: 4px 15px 0; border-radius: 13px; padding: 15px; display: flex; align-items: center; gap: 14px; background: rgba(77,163,255,.13); border: 1px solid rgba(77,163,255,.35); color: #cfe6ff; }
  .statusbox .ic { width: 54px; height: 54px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 27px; font-weight: 800; color: #fff; flex-shrink: 0; background: #4da3ff; }
  .statusbox.ok .ic { animation: pulse-ring 1.6s ease-out infinite; }
  .statusbox .big { font-size: 21px; font-weight: 800; }
  .statusbox .small { font-size: 12.5px; opacity: .85; margin-top: 1px; }
  .gauges { display: flex; gap: 8px; padding: 14px 15px 2px; }
  .gauge { flex: 1; text-align: center; }
  .gauge .gl { font-size: 11.5px; color: #8fb0d0; margin-top: 5px; }
  .steps { display: flex; align-items: center; gap: 6px; padding: 12px 15px 2px; font-size: 11px; color: #8fb0d0; }
  .steps .dot { width: 10px; height: 10px; border-radius: 50%; background: rgba(255,255,255,.14); display: inline-block; flex-shrink: 0; }
  .steps .ln { flex: 1; border-top: 2px solid rgba(255,255,255,.1); }
  .drows { padding: 8px 15px 4px; }
  .drow { display: flex; align-items: center; gap: 10px; padding: 8.5px 2px; border-bottom: 1px solid rgba(130,175,225,.1); font-size: 13.5px; }
  .drow:last-child { border-bottom: none; }
  .drow .k { width: 92px; color: #8fb0d0; flex-shrink: 0; }
  .drow .v { font-weight: 600; color: #eef5fc; }
  .soundline { padding: 8px 15px 14px; font-size: 12px; color: #7e99b5; }
  .actions { display: flex; gap: 8px; padding: 0 15px 15px; }
  .actions button { flex: 1; padding: 8.5px 6px; border-radius: 9px; font-size: 12.5px; font-weight: 600; cursor: pointer; background: rgba(255,255,255,.05); color: #c6daee; border: 1px solid rgba(130,175,225,.25); }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th { text-align: left; padding: 8px 14px; color: #8fb0d0; border-bottom: 1px solid rgba(130,175,225,.13); font-size: 11.5px; letter-spacing: .4px; }
  td { padding: 8.5px 14px; border-bottom: 1px solid rgba(130,175,225,.07); color: #d5e4f2; }
  tr:last-child td { border-bottom: none; }
  .chip { font-size: 10.5px; font-weight: 700; padding: 3px 10px; border-radius: 999px; background: rgba(61,220,98,.14); color: #5eeaa0; border: 1px solid rgba(61,220,98,.3); }
  .chip.red { background: rgba(212,58,58,.13); color: #ff8a8a; border-color: rgba(212,58,58,.35); }
  .chip.amber { background: rgba(224,169,46,.13); color: #f2cd72; border-color: rgba(224,169,46,.35); }
  .exportbtn { background: rgba(255,255,255,.07); color: #dce8f5; border: 1px solid rgba(130,175,225,.25); font-size: 11.5px; font-weight: 600; padding: 6px 12px; border-radius: 8px; cursor: pointer; text-decoration: none; }
  .kpis { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; padding: 12px; }
  .kpi { background: rgba(255,255,255,.03); border: 1px solid rgba(130,175,225,.13); border-radius: 12px; padding: 12px 13px; }
  .kpi .n { font-size: 21px; font-weight: 800; }
  .kpi .c { font-size: 11px; color: #8fb0d0; margin-top: 2px; }
  .form { padding: 4px 15px 15px; display: flex; flex-direction: column; gap: 9px; font-size: 13px; }
  .form label { color: #8fb0d0; font-size: 12px; display: flex; flex-direction: column; gap: 5px; }
  .form input[type="text"] { background: rgba(255,255,255,.05); border: 1px solid rgba(130,175,225,.25); border-radius: 8px; color: #eef5fc; padding: 8px 10px; font-size: 13.5px; }
  .form input[type="file"] { color: #b9cfe4; font-size: 12.5px; }
  .form .chk { flex-direction: row; align-items: center; gap: 8px; color: #b9cfe4; font-size: 12.5px; }
  .form button { padding: 9px 6px; border-radius: 9px; font-size: 13px; font-weight: 700; cursor: pointer; border: 1px solid transparent; }
  .b-main { background: linear-gradient(135deg, #1667c4, #00a2b8); color: #fff; }
  .b-danger { background: rgba(212,58,58,.16); color: #ff8a8a; border-color: rgba(212,58,58,.4) !important; }
  .b-ghost { background: rgba(255,255,255,.05); color: #b9cfe4; border-color: rgba(130,175,225,.25) !important; }
  .msgs { background: rgba(0,0,0,.25); border: 1px solid rgba(130,175,225,.13); border-radius: 9px; padding: 9px 11px; font-size: 12.5px; line-height: 1.6; color: #cfe0f0; white-space: pre-wrap; min-height: 20px; }
  .foot { font-size: 11px; color: #637e9a; text-align: center; padding: 2px 0 4px; }
</style>
</head>
<body>
<div class="wrap">

  <!-- Top bar -->
  <div class="glass topbar">
    <div class="brand">
      <div class="mark">
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2"><path d="M4 8V6a2 2 0 0 1 2-2h2M16 4h2a2 2 0 0 1 2 2v2M20 16v2a2 2 0 0 1-2 2h-2M8 20H6a2 2 0 0 1-2-2v-2"/><circle cx="12" cy="10.5" r="3.2"/><path d="M6.5 19c.8-2.4 2.9-3.6 5.5-3.6s4.7 1.2 5.5 3.6"/></svg>
      </div>
      <div>
        <h1 id="t-brand">Face Verification &amp; Liveness Detection</h1>
        <div class="sub" id="t-brandsub">Recognize &bull; Verify &bull; Prevent Spoof</div>
      </div>
    </div>
    <div class="pills">
      <span class="pill"><i></i>Detector <b>%%DET_LABEL%%</b></span>
      <span class="pill"><i></i>Embedding <b>%%MODEL_NAME%%</b></span>
      <span class="pill"><i></i>PAD <b>%%COMBO_UPPER%%</b></span>
      <span class="pill">⚡ <b id="fpspill">—</b></span>
      <span class="pill">🔊 <span id="t-soundword">Sound</span> <b id="soundpill">%%SOUND_LABEL%%</b></span>
      <button class="pill" id="langtoggle" style="cursor:pointer;font:inherit;">🌐 <b id="langlabel">BN</b></button>
    </div>
  </div>

  <div class="preview">
    <span class="lbl" id="t-soundlabel">Sound:</span>
    <button id="soundtoggle" class="on">Toggle sound</button>
    <button id="testsound">🔊 Test sound</button>
    <span class="lbl" id="t-soundexplain">Sounds play on state changes. If you hear nothing, click Test sound once — browsers only allow audio after a click.</span>
  </div>

  <div class="grid">
    <!-- Camera -->
    <div class="glass">
      <div class="chead"><span id="t-livecam">📷&nbsp; LIVE CAMERA</span><span class="camon" id="camstate"><i></i>Starting camera…</span></div>
      <div class="cambody">
        <div class="rail">
          <div class="cell"><svg width="36" height="44" viewBox="0 0 44 52"><ellipse cx="22" cy="24" rx="15" ry="19" fill="none" stroke="#4da3ff" stroke-width="1.2"/><circle cx="16" cy="21" r="1.6" fill="#7cc0ff"/><circle cx="28" cy="21" r="1.6" fill="#7cc0ff"/><circle cx="22" cy="29" r="1.6" fill="#7cc0ff"/><path d="M15 38q7 5 14 0" stroke="#7cc0ff" fill="none"/></svg></div>
          <div class="cap">MESH</div>
          <div class="cell"><svg width="40" height="34" viewBox="0 0 48 40"><path d="M4 26 Q12 8 24 12 T44 20" stroke="#4da3ff" fill="none" stroke-width="1.4"/><path d="M4 32 Q16 18 28 24 T44 28" stroke="#2b5f94" fill="none" stroke-width="1.2"/></svg></div>
          <div class="cap">DEPTH</div>
          <div class="cell"><svg width="52" height="20" viewBox="0 0 62 22" preserveAspectRatio="none"><path d="M0 11 L8 11 L12 4 L17 18 L21 11 L30 11 L34 6 L39 16 L43 11 L62 11" stroke="#59c2ff" fill="none" stroke-width="1.4"/></svg></div>
          <div class="cap">SIGNAL</div>
        </div>
        <div class="camwrap" id="camwrap">
          <video id="video" autoplay playsinline muted></video>
          <div class="guide" id="guide">
            <svg width="172" height="208" viewBox="0 0 190 230">
              <defs><pattern id="dots" width="13" height="13" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1.3" fill="#3f7fbd"/></pattern></defs>
              <path d="M95 18 C130 18 142 52 140 92 C138 128 128 168 95 186 C62 168 52 128 50 92 C48 52 60 18 95 18 Z" fill="url(#dots)" stroke="#2b5f94"/>
              <path d="M50 92 H140 M58 60 L132 60 M62 128 L128 128 M95 18 V186 M66 40 L80 176 M124 40 L110 176" stroke="#27517c" stroke-width=".7"/>
              <circle cx="72" cy="86" r="3.4" fill="#8fd0ff"/><circle cx="118" cy="86" r="3.4" fill="#8fd0ff"/>
              <circle cx="95" cy="112" r="3.4" fill="#8fd0ff"/>
              <circle cx="79" cy="146" r="3" fill="#8fd0ff"/><circle cx="111" cy="146" r="3" fill="#8fd0ff"/>
              <path d="M72 86 L95 112 L118 86 M79 146 L95 112 L111 146" stroke="#59c2ff" stroke-width=".8" fill="none"/>
            </svg>
          </div>
          <div class="facebox" id="facebox">
            <svg class="mesh" viewBox="0 0 190 230" preserveAspectRatio="none">
              <path d="M95 18 C130 18 142 52 140 92 C138 128 128 168 95 186 C62 168 52 128 50 92 C48 52 60 18 95 18 Z" fill="rgba(63,127,189,.13)" stroke="#59c2ff" stroke-width="1.4"/>
              <path d="M50 92 H140 M58 60 L132 60 M62 128 L128 128 M95 18 V186 M66 40 L80 176 M124 40 L110 176" stroke="#59c2ff" stroke-width=".8" opacity=".7"/>
              <circle cx="72" cy="86" r="4" fill="#8fd0ff"/><circle cx="118" cy="86" r="4" fill="#8fd0ff"/>
              <circle cx="95" cy="112" r="4" fill="#8fd0ff"/>
              <circle cx="79" cy="146" r="3.4" fill="#8fd0ff"/><circle cx="111" cy="146" r="3.4" fill="#8fd0ff"/>
              <path d="M72 86 L95 112 L118 86 M79 146 L95 112 L111 146" stroke="#8fd0ff" stroke-width="1" fill="none"/>
            </svg>
            <div class="corner c-tl"></div><div class="corner c-tr"></div><div class="corner c-bl"></div><div class="corner c-br"></div>
            <div class="scanline"></div>
          </div>
          <div class="corner c-tl" data-guide="1"></div><div class="corner c-tr" data-guide="1"></div><div class="corner c-bl" data-guide="1"></div><div class="corner c-br" data-guide="1"></div>
          <div class="scanline" id="guidescan"></div>
          <div class="camhint" id="camhint">Scanning… mukh soja rakho, camera-r dike takao</div>
          <div class="lowlight" id="lowlight">💡 Low light — put a light in front of your face</div>
        </div>
      </div>
      <div class="thumbs">
        <div class="thumb"><svg width="52" height="26" viewBox="0 0 52 26"><path d="M4 13 Q26 -4 48 13 Q26 30 4 13Z" fill="none" stroke="#4da3ff"/><circle cx="26" cy="13" r="6" fill="none" stroke="#8fd0ff"/><circle cx="26" cy="13" r="2.4" fill="#8fd0ff"/></svg></div>
        <div class="thumb"><svg width="34" height="42" viewBox="0 0 34 42"><ellipse cx="17" cy="19" rx="11" ry="14" fill="#123a6b"/><ellipse cx="17" cy="19" rx="7" ry="10" fill="#1d6fb8"/><ellipse cx="17" cy="19" rx="3.6" ry="5.4" fill="#e0563a"/></svg></div>
        <div class="thumb point"></div>
        <div class="thumb"><svg width="34" height="42" viewBox="0 0 34 42"><ellipse cx="17" cy="19" rx="11" ry="14" fill="#5a6a7a"/><circle cx="13" cy="16" r="1.8" fill="#dfe7ee"/><circle cx="21" cy="16" r="1.8" fill="#dfe7ee"/><path d="M12 28q5 4 10 0" stroke="#dfe7ee" fill="none"/></svg></div>
      </div>
      <div class="prow" id="prow"><span class="pt" id="t-analysing">Analysing face…</span><div class="ptrack"><div class="pfill"></div></div><span class="pt">%%COMBO_UPPER%% cue</span></div>
      <div class="cambtns">
        <button class="b-cap" id="btncapture">📷&nbsp; Capture</button>
        <button class="b-stop" id="btnstop">■&nbsp; Stop</button>
        <button class="b-clear" id="btnclear">🗑&nbsp; Clear</button>
      </div>
    </div>

    <!-- Result -->
    <div class="glass">
      <div class="chead"><span id="t-result">✔&nbsp; VERIFICATION RESULT</span><span id="t-livedec" style="font-size:11px;font-weight:400;color:#8fb0d0;">live decision</span></div>
      <div class="statusbox" id="statusbox">
        <div class="ic" id="statusic">…</div>
        <div><div class="big" id="statusbig">Scanning…</div><div class="small" id="statussmall">Place your face inside the oval</div></div>
      </div>
      <div class="gauges">
        <div class="gauge">
          <svg width="86" height="86" viewBox="0 0 86 86">
            <circle cx="43" cy="43" r="35" fill="none" stroke="rgba(255,255,255,.08)" stroke-width="8"/>
            <circle id="ring1" cx="43" cy="43" r="35" fill="none" stroke="#4da3ff" stroke-width="8" stroke-linecap="round" stroke-dasharray="219.9" stroke-dashoffset="219.9" transform="rotate(-90 43 43)" style="transition:stroke-dashoffset .5s, stroke .3s;"/>
            <text id="ring1t" x="43" y="48" text-anchor="middle" fill="#eef5fc" font-size="15" font-weight="800">—</text>
          </svg>
          <div class="gl"><span id="t-gauge1">Liveness score</span><br><span id="gaugenote1" style="color:#637e9a;">pass ≥ %%LIVE_THR%%</span></div>
        </div>
        <div class="gauge">
          <svg width="86" height="86" viewBox="0 0 86 86">
            <circle cx="43" cy="43" r="35" fill="none" stroke="rgba(255,255,255,.08)" stroke-width="8"/>
            <circle id="ring2" cx="43" cy="43" r="35" fill="none" stroke="#4da3ff" stroke-width="8" stroke-linecap="round" stroke-dasharray="219.9" stroke-dashoffset="219.9" transform="rotate(-90 43 43)" style="transition:stroke-dashoffset .5s, stroke .3s;"/>
            <text id="ring2t" x="43" y="48" text-anchor="middle" fill="#eef5fc" font-size="15" font-weight="800">—</text>
          </svg>
          <div class="gl"><span id="t-gauge2">Similarity score</span><br><span id="gaugenote2" style="color:#637e9a;">match ≥ %%MATCH_THR%%</span></div>
        </div>
      </div>
      <div class="steps">
        <span class="dot" id="dot1"></span> <span id="t-step1">Detection</span>
        <span class="ln"></span>
        <span class="dot" id="dot2"></span> <span id="t-step2">Liveness</span>
        <span class="ln"></span>
        <span class="dot" id="dot3"></span> <span id="t-step3">Verification</span>
      </div>
      <div class="drows">
        <div class="drow"><span class="k" id="t-name">👤 Name</span><span class="v" id="rname">—</span></div>
        <div class="drow"><span class="k" id="t-id">🪪 ID</span><span class="v" id="rid">—</span></div>
        <div class="drow"><span class="k" id="t-livelab">🛡 Liveness</span><span class="v" id="rlive">—</span></div>
      </div>
      <div class="soundline" id="soundline">Sound: mukh pelei soft ding (880 Hz)</div>
      <div class="actions">
        <button id="goenrol">＋ Enrol new person</button>
        <button id="godelete">🗑 Delete my data</button>
      </div>
    </div>
  </div>

  <div class="grid2">
    <!-- Log -->
    <div class="glass">
      <div class="chead"><span id="t-log">📋&nbsp; ATTENDANCE LOG</span><a class="exportbtn" id="t-export" href="/api/export">⬇ Export CSV</a></div>
      <table>
        <thead><tr><th>#</th><th id="t-thid">ID</th><th id="t-thdt">DATE &amp; TIME</th><th id="t-thmatch">MATCH</th><th id="t-thattack">ATTACK</th><th id="t-thstatus">STATUS</th></tr></thead>
        <tbody id="logbody"><tr><td colspan="6" style="color:#8fb0d0;">No events yet this session.</td></tr></tbody>
      </table>
    </div>
    <!-- Session -->
    <div class="glass">
      <div class="chead"><span id="t-session">📊&nbsp; THIS SESSION</span><span id="t-livecount" style="font-size:11px;font-weight:400;color:#8fb0d0;">live counters</span></div>
      <div class="kpis">
        <div class="kpi"><div class="n" style="color:#6fc3ff;" id="k-total">0</div><div class="c" id="t-kpi1">Total scans</div></div>
        <div class="kpi"><div class="n" style="color:#3ddc62;" id="k-granted">0</div><div class="c" id="t-kpi2">Access granted</div></div>
        <div class="kpi"><div class="n" style="color:#ff8a8a;" id="k-spoof">0</div><div class="c" id="t-kpi3">Spoof rejected</div></div>
        <div class="kpi"><div class="n" style="color:#f2cd72;" id="k-unknown">0</div><div class="c" id="t-kpi4">Unknown</div></div>
      </div>
      <div id="t-sessionnote" style="padding:0 13px 13px;font-size:11.5px;color:#7e99b5;line-height:1.55;">Session counter gula ekhan thekei live. Log-e sudhu ID, time, score, decision; embedding encrypted, mukher chhobi save hoy na।</div>
    </div>
  </div>

  <div class="grid2">
    <!-- Enrol -->
    <div class="glass" id="enrolpanel">
      <div class="chead"><span id="t-enrol">＋&nbsp; ENROL</span><span id="t-enrolsub" style="font-size:11px;font-weight:400;color:#8fb0d0;">every step shows below</span></div>
      <div class="form">
        <label><span id="t-euid">ID / name</span> <input type="text" id="enrol-uid" placeholder="e.g. Resad"></label>
        <label><span id="t-esnap">Snapshot from the live camera</span>
          <button type="button" class="b-ghost" id="btnsnap">📸 Use current camera frame</button>
          <span id="snapnote" style="color:#7e99b5;font-size:11.5px;">No snapshot yet.</span>
        </label>
        <label><span id="t-efiles">…or upload image files</span> <input type="file" id="enrol-files" multiple accept="image/*"></label>
        <label><span id="t-efolder">…or a whole folder of images</span> <input type="file" id="enrol-folder" webkitdirectory></label>
        <label class="chk"><input type="checkbox" id="enrol-skip"> <span id="t-eskip">Skip liveness check (enrolling from dataset photos)</span></label>
        <button class="b-main" id="btnenrol">Enrol</button>
        <div class="msgs" id="enrol-msgs">Enrol status — every step shows here.</div>
        <div style="font-size:12.5px;color:#8fb0d0;"><span id="t-eids">Enrolled IDs:</span> <span id="enrolled-ids" style="color:#eef5fc;">(empty)</span></div>
      </div>
    </div>
    <!-- Privacy -->
    <div class="glass" id="deletepanel">
      <div class="chead"><span id="t-privacy">🔒&nbsp; PRIVACY</span><span id="t-privsub" style="font-size:11px;font-weight:400;color:#8fb0d0;">your data, your control</span></div>
      <div class="form">
        <label><span id="t-duid">Delete my data: ID</span> <input type="text" id="delete-uid" placeholder="ID to delete"></label>
        <button class="b-danger" id="btndelete">🗑 Delete my data</button>
        <div class="msgs" id="delete-msg">Embeddings for the ID and its log rows are removed.</div>
        <div id="t-dnote" style="font-size:11.5px;color:#7e99b5;line-height:1.55;">Session mode: nothing persists after the kiosk is closed. No face image is ever stored — only encrypted embeddings.</div>
      </div>
    </div>
  </div>

  <div class="foot" id="t-foot">Dark glass kiosk · embeddings encrypted · no face images stored</div>
</div>
<canvas id="capcanvas" width="640" height="480" style="display:none;"></canvas>

<script>
/* ---- Web Audio sounds: same oscillator note patterns as demo.py ---- */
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

/* ---- Kiosk wiring ---- */
(function(){
  var C = 219.9;
  var soundOn = %%SOUND_ON%%;
  var lastSound = "";
  var camOn = false, inFlight = false, stream = null, timer = null;
  var snapshotBlob = null;
  var video = document.getElementById('video');
  var canvas = document.getElementById('capcanvas');
  var ctx2d = canvas.getContext('2d');
  function $(id){ return document.getElementById(id); }

  /* Visual style per state (colours / icon / whether the guide scan shows).
     All TEXT comes from STR[lang] below so the BN/EN toggle can switch it. */
  var BANNERS = {
    verified: {bg:"rgba(61,220,98,.12)", bd:"rgba(61,220,98,.4)", ic:"#22a355", sym:"✓", ok:true, col:"#3ddc62", scan:false},
    spoof: {bg:"rgba(212,58,58,.12)", bd:"rgba(212,58,58,.42)", ic:"#d43a3a", sym:"✗", ok:false, col:"#ff6b6b", scan:false},
    unknown: {bg:"rgba(224,169,46,.12)", bd:"rgba(224,169,46,.42)", ic:"#e0a92e", sym:"!", ok:false, col:"#f2cd72", scan:false},
    scanning: {bg:"rgba(77,163,255,.13)", bd:"rgba(77,163,255,.35)", ic:"#4da3ff", sym:"…", ok:false, col:"#4da3ff", scan:true},
    no_face: {bg:"rgba(77,163,255,.13)", bd:"rgba(77,163,255,.35)", ic:"#4da3ff", sym:"…", ok:false, col:"#4da3ff", scan:true}
  };

  /* ---- BN/EN language toggle: every visible UI string lives here.
         Server-sent messages (enrol steps, delete result) are NOT in this
         dictionary and stay exactly as the server sends them. ---- */
  var STR = {
    en: {
      brand: "Face Verification & Liveness Detection",
      brandsub: "Recognize • Verify • Prevent Spoof",
      soundword: "Sound",
      livecam: "📷 LIVE CAMERA", result: "✔ VERIFICATION RESULT", livedec: "live decision",
      log: "📋 ATTENDANCE LOG", exportcsv: "⬇ Export CSV",
      session: "📊 THIS SESSION", livecount: "live counters",
      enrol: "＋ ENROL", enrolsub: "every step shows below",
      privacy: "🔒 PRIVACY", privsub: "your data, your control",
      step1: "Detection", step2: "Liveness", step3: "Verification",
      name: "👤 Name", idlabel: "🪪 ID", livelabel: "🛡 Liveness",
      gauge1: "Liveness score", gauge1note: "pass ≥ %%LIVE_THR%%",
      gauge2: "Similarity score", gauge2note: "match ≥ %%MATCH_THR%%",
      kpi1: "Total scans", kpi2: "Access granted", kpi3: "Spoof rejected", kpi4: "Unknown",
      thid: "ID", thdt: "DATE & TIME", thmatch: "MATCH", thattack: "ATTACK", thstatus: "STATUS",
      noevents: "No events yet this session.",
      sessionnote: "Session counters are live from here. The log holds only ID, time, score and decision; embeddings are encrypted and no face image is saved.",
      soundlabel: "Sound:", togglesound: "Toggle sound", testsound: "🔊 Test sound",
      soundexplain: "Sounds play on state changes. If you hear nothing, click Test sound once — browsers only allow audio after a click.",
      analysing: "Analysing face…",
      capturebtn: "📷&nbsp; Capture", stopbtn: "■&nbsp; Stop", startbtn: "▶&nbsp; Start", clearbtn: "🗑&nbsp; Clear",
      goenrol: "＋ Enrol new person", godelete: "🗑 Delete my data",
      cam_starting: "Starting camera…", cam_on: "Camera ON", cam_off: "Camera OFF",
      cam_blocked: "Camera blocked — allow camera access and reload",
      cam_unavailable: "Camera not available in this browser",
      lowlight: "💡 Low light — put a light in front of your face",
      realface: "Real Face", unknownword: "Unknown", empty: "(empty)",
      scanningcount: "Scanning… {h}/{n} — hold still",
      euid: "ID / name", esnap: "Snapshot from the live camera", snapbtn: "📸 Use current camera frame",
      snapnote: "No snapshot yet.", snapok: "Snapshot captured ✓ — it will be sent with Enrol.",
      snapfail: "Snapshot failed, try again.", camnotrun: "Camera is not running yet.",
      efiles: "…or upload image files", efolder: "…or a whole folder of images",
      eskip: "Skip liveness check (enrolling from dataset photos)",
      enrolbtn: "Enrol", enrolmsgs: "Enrol status — every step shows here.", enrolling: "Enrolling…",
      enrolreach: "❌ Enrol failed: could not reach the server.", eids: "Enrolled IDs:",
      duid: "Delete my data: ID", deletebtn: "🗑 Delete my data",
      deletemsgs: "Embeddings for the ID and its log rows are removed.",
      deletereach: "Delete failed: could not reach the server.",
      dnote: "Session mode: nothing persists after the kiosk is closed. No face image is ever stored — only encrypted embeddings.",
      foot: "Dark glass kiosk · embeddings encrypted · no face images stored",
      chip_checked_in: "Present", chip_spoof_rejected: "Spoof rejected", chip_unknown: "Unknown",
      states: {
        verified: {big: "Access Granted!", small: "Real Face • Known User", live: "Real Face Detected", hint: "Thank you! Attendance has been logged", sound: "Sound: success — 660→990 Hz ascending chime"},
        spoof: {big: "Access Denied!", small: "Spoof Attempt • Photo / Screen", live: "Spoof Detected", hint: "Try again with your real face", sound: "Sound: buzzer — 180 Hz ×3"},
        unknown: {big: "Unknown Person", small: "Real Face • Not in Gallery", live: "Real Face Detected", hint: "Please enrol first from the Enrol panel", sound: "Sound: 520→330 Hz descending tone"},
        scanning: {big: "Scanning…", small: "Analysing face…", live: "—", hint: "Scanning… keep your face straight and look at the camera", sound: "Sound: soft ding (880 Hz) when a face is found"},
        no_face: {big: "Scanning…", small: "Place your face inside the oval", live: "—", hint: "Scanning… keep your face straight and look at the camera", sound: "Sound: soft ding (880 Hz) when a face is found"}
      }
    },
    bn: {
      brand: "মুখ যাচাই ও লাইভনেস শনাক্তকরণ",
      brandsub: "চেনা • যাচাই • স্পুফ প্রতিরোধ",
      soundword: "শব্দ",
      livecam: "📷 লাইভ ক্যামেরা", result: "✔ যাচাইয়ের ফলাফল", livedec: "সরাসরি সিদ্ধান্ত",
      log: "📋 উপস্থিতির লগ", exportcsv: "⬇ CSV এক্সপোর্ট",
      session: "📊 এই সেশন", livecount: "সরাসরি কাউন্টার",
      enrol: "＋ নথিভুক্তি", enrolsub: "প্রতিটি ধাপ নিচে দেখা যাবে",
      privacy: "🔒 গোপনীয়তা", privsub: "আপনার ডেটা, আপনার নিয়ন্ত্রণ",
      step1: "শনাক্তকরণ", step2: "লাইভনেস", step3: "যাচাই",
      name: "👤 নাম", idlabel: "🪪 আইডি", livelabel: "🛡 লাইভনেস",
      gauge1: "লাইভনেস স্কোর", gauge1note: "পাস ≥ %%LIVE_THR%%",
      gauge2: "মিলের স্কোর", gauge2note: "মিল ≥ %%MATCH_THR%%",
      kpi1: "মোট স্ক্যান", kpi2: "প্রবেশ অনুমোদিত", kpi3: "স্পুফ বাতিল", kpi4: "অজ্ঞাত",
      thid: "আইডি", thdt: "তারিখ ও সময়", thmatch: "মিল", thattack: "আক্রমণ", thstatus: "অবস্থা",
      noevents: "এই সেশনে এখনো কোনো ইভেন্ট নেই।",
      sessionnote: "সেশন কাউন্টারগুলো এখান থেকেই লাইভ। লগে শুধু আইডি, সময়, স্কোর ও সিদ্ধান্ত থাকে; এমবেডিং এনক্রিপ্ট করা থাকে, মুখের ছবি সেভ হয় না।",
      soundlabel: "শব্দ:", togglesound: "শব্দ চালু/বন্ধ", testsound: "🔊 শব্দ পরীক্ষা",
      soundexplain: "অবস্থা বদলালে শব্দ বাজে। কিছু শুনতে না পেলে একবার শব্দ পরীক্ষা চাপুন — ব্রাউজার ক্লিকের পরই শব্দের অনুমতি দেয়।",
      analysing: "মুখ বিশ্লেষণ চলছে…",
      capturebtn: "📷&nbsp; ক্যাপচার", stopbtn: "■&nbsp; বন্ধ", startbtn: "▶&nbsp; চালু", clearbtn: "🗑&nbsp; মুছুন",
      goenrol: "＋ নতুন ব্যক্তি নথিভুক্ত করুন", godelete: "🗑 আমার ডেটা মুছুন",
      cam_starting: "ক্যামেরা চালু হচ্ছে…", cam_on: "ক্যামেরা চালু", cam_off: "ক্যামেরা বন্ধ",
      cam_blocked: "ক্যামেরা ব্লক — ক্যামেরার অনুমতি দিয়ে আবার লোড করুন",
      cam_unavailable: "এই ব্রাউজারে ক্যামেরা পাওয়া যায়নি",
      lowlight: "💡 আলো কম — মুখের সামনে আলো রাখুন",
      realface: "আসল মুখ", unknownword: "অজ্ঞাত", empty: "(খালি)",
      scanningcount: "স্ক্যান চলছে… {h}/{n} — স্থির থাকুন",
      euid: "আইডি / নাম", esnap: "লাইভ ক্যামেরা থেকে স্ন্যাপশট", snapbtn: "📸 বর্তমান ক্যামেরা ফ্রেম ব্যবহার করুন",
      snapnote: "এখনো স্ন্যাপশট নেওয়া হয়নি।", snapok: "স্ন্যাপশট নেওয়া হয়েছে ✓ — Enrol-এর সঙ্গে পাঠানো হবে।",
      snapfail: "স্ন্যাপশট ব্যর্থ, আবার চেষ্টা করুন।", camnotrun: "ক্যামেরা এখনো চালু হয়নি।",
      efiles: "…অথবা ছবির ফাইল আপলোড করুন", efolder: "…অথবা ছবির পুরো ফোল্ডার",
      eskip: "লাইভনেস চেক বাদ দিন (ডেটাসেটের ছবি থেকে নথিভুক্তি)",
      enrolbtn: "নথিভুক্ত করুন", enrolmsgs: "নথিভুক্তির অবস্থা — প্রতিটি ধাপ এখানে দেখা যাবে।", enrolling: "নথিভুক্ত হচ্ছে…",
      enrolreach: "❌ নথিভুক্তি ব্যর্থ: সার্ভারে পৌঁছানো যায়নি।", eids: "নথিভুক্ত আইডি:",
      duid: "আমার ডেটা মুছুন: আইডি", deletebtn: "🗑 আমার ডেটা মুছুন",
      deletemsgs: "আইডিটির এমবেডিং ও তার লগ সারি মুছে ফেলা হয়।",
      deletereach: "মুছতে ব্যর্থ: সার্ভারে পৌঁছানো যায়নি।",
      dnote: "সেশন মোড: কিয়স্ক বন্ধ করলে কিছুই থাকে না। মুখের ছবি কখনো সেভ হয় না — শুধু এনক্রিপ্ট করা এমবেডিং।",
      foot: "ডার্ক গ্লাস কিয়স্ক · এমবেডিং এনক্রিপ্ট করা · মুখের ছবি সেভ হয় না",
      chip_checked_in: "উপস্থিত", chip_spoof_rejected: "স্পুফ বাতিল", chip_unknown: "অজ্ঞাত",
      states: {
        verified: {big: "প্রবেশ অনুমোদিত!", small: "আসল মুখ • পরিচিত ব্যবহারকারী", live: "আসল মুখ শনাক্ত হয়েছে", hint: "ধন্যবাদ! উপস্থিতি লগ হয়ে গেছে", sound: "শব্দ: সাফল্যের সুর — 660→990 Hz"},
        spoof: {big: "প্রবেশ নাকচ!", small: "স্পুফ চেষ্টা • ছবি / স্ক্রিন", live: "স্পুফ শনাক্ত হয়েছে", hint: "আসল মুখ দিয়ে আবার চেষ্টা করুন", sound: "শব্দ: বাজার — 180 Hz ×৩"},
        unknown: {big: "অজ্ঞাত ব্যক্তি", small: "আসল মুখ • গ্যালারিতে নেই", live: "আসল মুখ শনাক্ত হয়েছে", hint: "আগে Enrol প্যানেল থেকে নথিভুক্ত করুন", sound: "শব্দ: 520→330 Hz নিম্নমুখী সুর"},
        scanning: {big: "স্ক্যান চলছে…", small: "মুখ বিশ্লেষণ চলছে…", live: "—", hint: "স্ক্যান চলছে… মুখ সোজা রাখুন, ক্যামেরার দিকে তাকান", sound: "শব্দ: মুখ পেলেই হালকা ডিং (880 Hz)"},
        no_face: {big: "স্ক্যান চলছে…", small: "মুখটি ওভালের ভিতরে রাখুন", live: "—", hint: "স্ক্যান চলছে… মুখ সোজা রাখুন, ক্যামেরার দিকে তাকান", sound: "শব্দ: মুখ পেলেই হালকা ডিং (880 Hz)"}
      }
    }
  };
  var lang = 'en';
  var lastR = null, lastState = 'no_face', lastLogRows = null;
  var enrolUsed = false, deleteUsed = false;
  var camStateKey = 'starting';
  function T(k){ return (STR[lang] && STR[lang][k] !== undefined) ? STR[lang][k] : (STR.en[k] || k); }
  var TEXT_IDS = {
    't-brand': 'brand', 't-brandsub': 'brandsub', 't-soundword': 'soundword',
    't-livecam': 'livecam', 't-result': 'result', 't-livedec': 'livedec',
    't-log': 'log', 't-export': 'exportcsv', 't-session': 'session', 't-livecount': 'livecount',
    't-enrol': 'enrol', 't-enrolsub': 'enrolsub', 't-privacy': 'privacy', 't-privsub': 'privsub',
    't-step1': 'step1', 't-step2': 'step2', 't-step3': 'step3',
    't-name': 'name', 't-id': 'idlabel', 't-livelab': 'livelabel',
    't-gauge1': 'gauge1', 'gaugenote1': 'gauge1note', 't-gauge2': 'gauge2', 'gaugenote2': 'gauge2note',
    't-kpi1': 'kpi1', 't-kpi2': 'kpi2', 't-kpi3': 'kpi3', 't-kpi4': 'kpi4',
    't-thid': 'thid', 't-thdt': 'thdt', 't-thmatch': 'thmatch', 't-thattack': 'thattack', 't-thstatus': 'thstatus',
    't-sessionnote': 'sessionnote', 't-soundlabel': 'soundlabel', 'soundtoggle': 'togglesound',
    'testsound': 'testsound', 't-soundexplain': 'soundexplain', 't-analysing': 'analysing',
    'goenrol': 'goenrol', 'godelete': 'godelete', 'lowlight': 'lowlight',
    'btnsnap': 'snapbtn', 'btnenrol': 'enrolbtn', 'btndelete': 'deletebtn',
    't-euid': 'euid', 't-esnap': 'esnap', 't-efiles': 'efiles', 't-efolder': 'efolder',
    't-eskip': 'eskip', 't-eids': 'eids', 't-duid': 'duid', 't-dnote': 'dnote', 't-foot': 'foot'
  };
  function setCamState(key){
    camStateKey = key;
    var el = $('camstate');
    var txt = T('cam_' + key);
    /* Show the REAL stream size once known - phone cameras stream
       portrait (e.g. 720x1280), so a hard-coded 640x480 label is wrong. */
    if (key === 'on' && video.videoWidth && video.videoHeight) {
      txt += ' · ' + video.videoWidth + '×' + video.videoHeight;
    }
    el.innerHTML = (key === 'on' || key === 'starting') ? ('<i></i>' + txt) : txt;
    el.className = (key === 'on' || key === 'starting') ? 'camon' : 'camoff';
  }
  function applyLang(){
    document.documentElement.lang = (lang === 'bn') ? 'bn' : 'en';
    for (var id in TEXT_IDS) { var el = $(id); if (el) el.textContent = T(TEXT_IDS[id]); }
    $('btncapture').innerHTML = T('capturebtn');
    $('btnclear').innerHTML = T('clearbtn');
    $('btnstop').innerHTML = camOn ? T('stopbtn') : T('startbtn');
    $('langlabel').textContent = (lang === 'bn') ? 'EN' : 'BN';
    setCamState(camStateKey);
    if (!enrolUsed) $('enrol-msgs').textContent = T('enrolmsgs');
    if (!deleteUsed) $('delete-msg').textContent = T('deletemsgs');
    if (!snapshotBlob) $('snapnote').textContent = T('snapnote');
    var ei = $('enrolled-ids');
    if (ei.textContent === '(empty)' || ei.textContent === '(খালি)') ei.textContent = T('empty');
    if (lastLogRows) renderLog(lastLogRows);
    if (lastR) render(lastR);
    else $('camhint').textContent = STR[lang].states[lastState].hint;
    $('soundline').textContent = STR[lang].states[lastState].sound;
  }
  var DOTS = { /* detection, liveness, verification - same stages as kiosk_ui.steps_html */
    no_face: ["rgba(255,255,255,.14)","rgba(255,255,255,.14)","rgba(255,255,255,.14)"],
    scanning: ["#3ddc62","rgba(255,255,255,.14)","rgba(255,255,255,.14)"],
    spoof: ["#3ddc62","#ff6b6b","rgba(255,255,255,.14)"],
    unknown: ["#3ddc62","#3ddc62","#ff6b6b"],
    verified: ["#3ddc62","#3ddc62","#3ddc62"]
  };
  function chipFor(decision){
    var cls = decision === 'checked_in' ? 'chip' : (decision === 'spoof_rejected' ? 'chip red' : 'chip amber');
    return '<span class="' + cls + '">' + (STR[lang]['chip_' + decision] || decision) + '</span>';
  }
  function ring(id, val, col){
    var el = $(id);
    var frac = (val === null || val === undefined) ? 0 : Math.max(0, Math.min(1, val));
    el.style.strokeDashoffset = (C * (1 - frac)).toFixed(1);
    el.style.stroke = col;
  }
  function fmt(v){ return (v === null || v === undefined || v === "") ? "—" : (isNaN(+v) ? v : (+v).toFixed(2)); }
  function renderLog(rows){
    if (!rows) return;
    lastLogRows = rows;
    var tb = $('logbody');
    if (!rows.length) { tb.innerHTML = '<tr><td colspan="6" style="color:#8fb0d0;">' + T('noevents') + '</td></tr>'; return; }
    var html = "";
    rows.slice().reverse().forEach(function(r, i){
      html += "<tr><td>" + (i + 1) + "</td><td>" + r.user_id + "</td><td>" + r.timestamp + "</td><td>" +
              fmt(r.match_score) + "</td><td>" + fmt(r.liveness_score) + "</td><td>" + chipFor(r.decision) + "</td></tr>";
    });
    tb.innerHTML = html;
  }
  function renderCounters(c){
    if (!c) return;
    $('k-total').textContent = c.total; $('k-granted').textContent = c.granted;
    $('k-spoof').textContent = c.spoof; $('k-unknown').textContent = c.unknown;
  }
  function render(r){
    lastR = r; lastState = r.state || 'no_face';
    var s = BANNERS[r.state] || BANNERS.no_face;
    var tx = STR[lang].states[r.state] || STR[lang].states.no_face;
    var box = $('statusbox');
    box.style.background = s.bg; box.style.borderColor = s.bd; box.classList.toggle('ok', s.ok);
    var ic = $('statusic'); ic.style.background = s.ic; ic.textContent = s.sym;
    $('statusbig').textContent = tx.big;
    $('statussmall').textContent = (r.state === 'verified' && r.identity) ? (T('realface') + " • " + r.identity) : tx.small;
    $('rname').textContent = (r.state === 'verified' && r.identity) ? r.identity : (r.state === 'unknown' ? T('unknownword') : "—");
    $('rid').textContent = (r.state === 'verified' && r.identity) ? r.identity : "—";
    $('rlive').textContent = tx.live;
    ring('ring1', r.liveness_score, s.col);
    ring('ring2', r.similarity_score, s.col);
    $('ring1t').textContent = fmt(r.liveness_score);
    $('ring2t').textContent = fmt(r.similarity_score);
    var d = DOTS[r.state] || DOTS.no_face;
    $('dot1').style.background = d[0]; $('dot2').style.background = d[1]; $('dot3').style.background = d[2];
    /* FIX 4: while scanning, show the smoothing progress (have/need) so the
       user can see why no decision has come yet and holds still. */
    if (r.state === 'scanning' && r.scan_need) {
      $('camhint').textContent = T('scanningcount').replace('{h}', r.scan_have).replace('{n}', r.scan_need);
    } else {
      $('camhint').textContent = tx.hint;
    }
    $('prow').style.display = (r.state === 'scanning' || r.state === 'no_face') ? "flex" : "none";
    $('fpspill').textContent = (r.fps === null || r.fps === undefined) ? "—" : (Math.round(r.fps) + " FPS");
    /* Face overlay: brackets + mesh + scanline. FIX 1: the server box is the
       tight detector bbox, so the DISPLAY box is expanded around its centre
       (width x1.45, height x1.55, clamped to the frame) - the oval then
       covers the whole face like the design guide and still tracks/scales
       with the face every frame. Display only; the server box is unchanged. */
    var fb = $('facebox'), guide = $('guide'), gs = $('guidescan');
    if (r.face) {
      fb.style.display = "block";
      var cx = r.face.x + r.face.w / 2, cy = r.face.y + r.face.h / 2;
      var nw = Math.min(1, r.face.w * 1.45), nh = Math.min(1, r.face.h * 1.55);
      var nx = Math.min(Math.max(cx - nw / 2, 0), 1 - nw);
      var ny = Math.min(Math.max(cy - nh / 2, 0), 1 - nh);
      fb.style.left = (nx * 100) + "%"; fb.style.top = (ny * 100) + "%";
      fb.style.width = (nw * 100) + "%"; fb.style.height = (nh * 100) + "%";
      fb.querySelectorAll('.corner').forEach(function(c){ c.style.borderColor = s.col; });
      guide.style.display = "none"; gs.style.display = "none";
      document.querySelectorAll('[data-guide]').forEach(function(c){ c.style.display = "none"; });
    } else {
      fb.style.display = "none";
      guide.style.display = "flex"; gs.style.display = s.scan ? "block" : "none";
      document.querySelectorAll('[data-guide]').forEach(function(c){ c.style.display = "block"; c.style.borderColor = s.col; });
    }
    renderCounters(r.counters); renderLog(r.log);
    if (r.sound && r.sound !== lastSound) {
      lastSound = r.sound;
      $('soundline').textContent = tx.sound;
      window.__kioskPlay(r.sound, soundOn);
    }
  }
  /* FIX 5: capture frames at the stream's NATIVE size. Phone cameras
     stream PORTRAIT (e.g. 720x1280); forcing every frame into a 640x480
     landscape canvas severely squashed the face, and the PAD CNN scored
     the distorted live face as an attack (~1.00, 13/13 spoof rejects on
     the phone) while the same person passed on the laptop's native
     640x480 webcam. Native capture (width capped at 960 so tunnel
     uploads stay sane) keeps the face undistorted on every device. */
  function sizeCaptureCanvas(){
    var vw = video.videoWidth || 640, vh = video.videoHeight || 480;
    var s = (vw > 960) ? (960 / vw) : 1;
    canvas.width = Math.max(1, Math.round(vw * s));
    canvas.height = Math.max(1, Math.round(vh * s));
  }
  function captureDataURL(){
    if (!camOn || video.readyState < 2 || !video.videoWidth) return null;
    sizeCaptureCanvas();
    ctx2d.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.95);
  }
  /* FIX 3: mean luminance of the frame currently on the capture canvas
     (every 16th pixel). Display-only - the frame sent to the server is
     never altered. */
  function frameBrightness(){
    try {
      var d = ctx2d.getImageData(0, 0, canvas.width, canvas.height).data, sum = 0, n = 0;
      for (var i = 0; i < d.length; i += 64) { sum += 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2]; n++; }
      return n ? (sum / n) : 255;
    } catch (e) { return 255; }
  }
  function sendFrame(){
    if (inFlight || !camOn) return;
    var url = captureDataURL();
    if (!url) return;
    $('lowlight').style.display = (frameBrightness() < 55) ? "block" : "none";
    inFlight = true;
    fetch('/api/frame', {method: 'POST', headers: {'Content-Type': 'application/json'},
                         body: JSON.stringify({image: url})})
      .then(function(resp){ return resp.json(); })
      .then(function(r){ render(r); })
      .catch(function(){})
      .finally(function(){ inFlight = false; });
  }
  function startCamera(){
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCamState('unavailable'); return;
    }
    navigator.mediaDevices.getUserMedia({video: {width: {ideal: 1280}, height: {ideal: 720}}, audio: false})
      .then(function(st){
        stream = st; video.srcObject = st; camOn = true;
        setCamState('on');
        $('btnstop').innerHTML = T('stopbtn');
        timer = setInterval(sendFrame, 400);
      })
      .catch(function(){
        setCamState('blocked');
      });
  }
  function stopCamera(){
    camOn = false;
    if (timer) { clearInterval(timer); timer = null; }
    if (stream) { stream.getTracks().forEach(function(t){ t.stop(); }); stream = null; }
    video.srcObject = null;
    $('camwrap').style.aspectRatio = '';
    setCamState('off');
    $('btnstop').innerHTML = T('startbtn');
  }
  /* FIX 5 (display): make the camera panel follow the stream's aspect
     ratio, so a portrait phone stream is no longer squashed into the
     4/3 box. The video keeps object-fit: fill, so with matching aspect
     there is no distortion and the relative-% face overlay (positioned
     against #camwrap) still maps 1:1 onto the picture. */
  video.addEventListener('loadedmetadata', function(){
    if (video.videoWidth && video.videoHeight) {
      $('camwrap').style.aspectRatio = video.videoWidth + ' / ' + video.videoHeight;
      if (camOn) setCamState('on');
    }
  });
  $('btnstop').addEventListener('click', function(){ camOn ? stopCamera() : startCamera(); });
  $('btncapture').addEventListener('click', function(){ sendFrame(); });
  $('btnclear').addEventListener('click', function(){
    render({state: 'no_face', identity: null, liveness_score: null, similarity_score: null,
            face: null, fps: null, counters: null, log: null, sound: null});
  });
  $('soundtoggle').addEventListener('click', function(){
    soundOn = !soundOn;
    $('soundpill').textContent = soundOn ? "ON" : "OFF";
    $('soundtoggle').classList.toggle('on', soundOn);
    window.__kioskEnsure();
  });
  $('soundtoggle').classList.toggle('on', soundOn);
  $('testsound').addEventListener('click', function(){
    window.__kioskEnsure(); window.__kioskPlay('verified#test', soundOn);
  });
  $('langtoggle').addEventListener('click', function(){
    lang = (lang === 'en') ? 'bn' : 'en';
    applyLang();
  });
  $('goenrol').addEventListener('click', function(){ $('enrolpanel').scrollIntoView({behavior: 'smooth'}); });
  $('godelete').addEventListener('click', function(){ $('deletepanel').scrollIntoView({behavior: 'smooth'}); });
  $('btnsnap').addEventListener('click', function(){
    if (!camOn || video.readyState < 2) { $('snapnote').textContent = T('camnotrun'); return; }
    sizeCaptureCanvas();
    ctx2d.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(function(b){
      snapshotBlob = b;
      $('snapnote').textContent = b ? T('snapok') : T('snapfail');
    }, 'image/jpeg', 0.9);
  });
  $('btnenrol').addEventListener('click', function(){
    enrolUsed = true;
    var fd = new FormData();
    fd.append('uid', $('enrol-uid').value);
    fd.append('skip_liveness', $('enrol-skip').checked ? 'true' : 'false');
    Array.prototype.forEach.call($('enrol-files').files, function(f){ fd.append('files', f); });
    Array.prototype.forEach.call($('enrol-folder').files, function(f){ fd.append('folder_files', f); });
    if (snapshotBlob) fd.append('snapshot', snapshotBlob, 'snapshot.jpg');
    $('enrol-msgs').textContent = T('enrolling');
    fetch('/api/enrol', {method: 'POST', body: fd})
      .then(function(resp){ return resp.json(); })
      .then(function(r){
        $('enrol-msgs').textContent = r.messages.join("\n");
        $('enrolled-ids').textContent = r.enrolled_ids.length ? r.enrolled_ids.join(", ") : T('empty');
      })
      .catch(function(){ $('enrol-msgs').textContent = T('enrolreach'); });
  });
  $('btndelete').addEventListener('click', function(){
    deleteUsed = true;
    fetch('/api/delete', {method: 'POST', headers: {'Content-Type': 'application/json'},
                          body: JSON.stringify({uid: $('delete-uid').value})})
      .then(function(resp){ return resp.json(); })
      .then(function(r){
        $('delete-msg').textContent = r.message;
        $('enrolled-ids').textContent = r.enrolled_ids.length ? r.enrolled_ids.join(", ") : T('empty');
        renderLog(r.log);
      })
      .catch(function(){ $('delete-msg').textContent = T('deletereach'); });
  });
  fetch('/api/state').then(function(resp){ return resp.json(); }).then(function(s){
    $('enrolled-ids').textContent = s.enrolled_ids.length ? s.enrolled_ids.join(", ") : T('empty');
    renderCounters(s.counters); renderLog(s.log);
  }).catch(function(){});
  applyLang();
  startCamera();
})();
</script>
<script>
if ('serviceWorker' in navigator) {
  navigator.serviceWorker.register('/sw.js').catch(function () {});
}
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
