"""Demo-only UI logic for the Gradio kiosk (sound + visual feedback).

This module NEVER touches the pipeline, any threshold, or any reported
number (A1-A6). It only consumes the scores KioskPipeline already computed
and decides how the demo presents them: multi-frame smoothing of the attack
score, a small presentation state machine, sound events on state
transitions, and HTML / frame rendering helpers.

All tunables live under `demo:` in the config and every key has a default
here, so `python demo.py` with the stock configs/default.yaml works
unchanged.
"""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

# Defaults for the demo.* keys added for the sound/visual upgrade.
UI_DEFAULTS = {
    "smoothing_frames": 5,   # N attack scores averaged before a liveness decision
    "reset_after_s": 1.0,    # no face for this long -> the person left, buffer resets
    "ding_cooldown_s": 3.0,  # minimum gap between two "face detected" dings
    "prompt_after_s": 4.0,   # camera running with no face this long -> one soft prompt tone
    "sound_enabled": True,   # initial position of the Sound On/Off toggle
    "share": False,          # True (or demo.py --share) -> public gradio.live link
}


def ui_settings(cfg):
    """demo.* UI settings with defaults, so old configs keep working."""
    d = (cfg or {}).get("demo", {}) or {}
    return {k: d.get(k, v) for k, v in UI_DEFAULTS.items()}


# BGR colours used for the bounding box / banner accents.
STATE_COLORS_BGR = {
    "verified": (0, 200, 0),      # green
    "spoof": (0, 0, 255),         # red
    "unknown": (0, 215, 255),     # yellow
    "scanning": (255, 0, 0),      # blue
    "no_face": (160, 160, 160),   # grey
}


@dataclass
class FrameView:
    """What the demo should show / play / log for one webcam frame."""
    state: str                    # no_face | scanning | spoof | verified | unknown
    identity: str = None          # set when state == "verified"
    smoothed_attack: float = None # mean of the buffered attack scores, if any
    sound: str = None             # e.g. "verified#3" - fires the browser sound once
    log_event: str = None         # checked_in | spoof_rejected | unknown (on state entry)


class KioskStateMachine:
    """Presentation state machine over per-frame pipeline scores.

    Feed it one update per webcam frame with a monotonic timestamp (seconds,
    e.g. time.time()). It smooths the attack score over the last
    `smoothing_frames` frames of the SAME presence, decides only once the
    buffer is full, and emits a sound event exactly once per state
    transition. A spoof decision always wins over identity.
    """

    def __init__(self, pad_thr, match_thr, smoothing_frames=5, reset_after_s=1.0,
                 ding_cooldown_s=3.0, prompt_after_s=4.0):
        self.pad_thr = float(pad_thr)
        self.match_thr = float(match_thr)
        self.n = max(1, int(smoothing_frames))
        self.reset_after_s = float(reset_after_s)
        self.ding_cooldown_s = float(ding_cooldown_s)
        self.prompt_after_s = float(prompt_after_s)
        self.buf = deque(maxlen=self.n)
        self.state = "no_face"
        self.identity = None
        self._face_present = False
        self._last_face_t = None      # last timestamp a face was seen
        self._no_face_since = None    # start of the current no-face stretch
        self._last_ding_t = None      # last "face detected" ding
        self._prompt_done = False     # prompt already played for this no-face stretch
        self._sound_counter = 0

    # -- internals ---------------------------------------------------------
    def _sound(self, name):
        self._sound_counter += 1
        return f"{name}#{self._sound_counter}"

    @property
    def smoothed_attack(self):
        return float(np.mean(self.buf)) if self.buf else None

    # -- main entry --------------------------------------------------------
    def update(self, now, face_present, attack_score=None, identity=None, match_score=None):
        now = float(now)
        sound = None
        if face_present:
            # A long gap since the last face means a NEW presence: start over.
            if self._last_face_t is not None and now - self._last_face_t > self.reset_after_s:
                self.buf.clear()
            appeared = not self._face_present
            self._face_present = True
            self._last_face_t = now
            self._no_face_since = None
            self._prompt_done = False
            if attack_score is not None:
                self.buf.append(float(attack_score))
            if len(self.buf) < self.n:
                new_state, new_identity = "scanning", None
            elif self.smoothed_attack >= self.pad_thr:
                new_state, new_identity = "spoof", None  # spoof always wins over identity
            elif identity is not None and match_score is not None and match_score >= self.match_thr:
                new_state, new_identity = "verified", identity
            else:
                new_state, new_identity = "unknown", None
            if appeared and (self._last_ding_t is None
                             or now - self._last_ding_t >= self.ding_cooldown_s):
                sound = self._sound("face_detected")  # a state sound below overrides it
                self._last_ding_t = now
        else:
            self._face_present = False
            if (self._last_face_t is not None
                    and now - self._last_face_t >= self.reset_after_s and self.buf):
                self.buf.clear()  # the person left
            if self._no_face_since is None:
                self._no_face_since = now
            new_state, new_identity = "no_face", None
            if (not self._prompt_done
                    and now - self._no_face_since > self.prompt_after_s):
                sound = self._sound("prompt")
                self._prompt_done = True

        log_event = None
        if new_state != self.state:
            if new_state in ("verified", "spoof", "unknown"):
                sound = self._sound(new_state)  # state sound wins over the ding
                log_event = {"verified": "checked_in",
                             "spoof": "spoof_rejected",
                             "unknown": "unknown"}[new_state]
            self.state, self.identity = new_state, new_identity
        elif new_state == "verified":
            self.identity = new_identity
        return FrameView(state=self.state, identity=self.identity,
                         smoothed_attack=self.smoothed_attack,
                         sound=sound, log_event=log_event)


# ---------------------------------------------------------------------------
# v2 interface helpers (dark glass theme, after face-kiosk-interface-v2.html)
# ---------------------------------------------------------------------------

# Accent colour per presentation state (CSS hex).
STATE_COLORS_CSS = {
    "verified": "#3ddc62",
    "spoof": "#ff6b6b",
    "unknown": "#f2cd72",
    "scanning": "#4da3ff",
    "no_face": "#4da3ff",
}

_BANNERS = {
    "verified": ("✓", "Access Granted!", "Real Face • Known User", "rgba(61,220,98,.12)", "rgba(61,220,98,.4)", "#22a355"),
    "spoof": ("✗", "Access Denied!", "Spoof Attempt • Photo / Screen", "rgba(212,58,58,.12)", "rgba(212,58,58,.42)", "#d43a3a"),
    "unknown": ("!", "Unknown Person", "Real Face • Not in Gallery", "rgba(224,169,46,.12)", "rgba(224,169,46,.42)", "#e0a92e"),
    "scanning": ("…", "Scanning…", "Analysing face…", "rgba(77,163,255,.13)", "rgba(77,163,255,.35)", "#4da3ff"),
    "no_face": ("…", "Scanning…", "Place your face inside the oval", "rgba(77,163,255,.13)", "rgba(77,163,255,.35)", "#4da3ff"),
}


def banner_html(state, identity=None):
    """v2 status banner: coloured glass box with a round state icon."""
    sym, big, small, bg, border, icon_bg = _BANNERS[state]
    if state == "verified" and identity:
        small = f"Real Face • {identity}"
    return (
        f'<div style="border-radius:13px;padding:14px 15px;display:flex;align-items:center;gap:14px;'
        f'background:{bg};border:1px solid {border};color:#eaf3fd">'
        f'<div style="width:52px;height:52px;border-radius:50%;background:{icon_bg};color:#fff;'
        f'display:flex;align-items:center;justify-content:center;font-size:26px;font-weight:800;flex-shrink:0">{sym}</div>'
        f'<div><div style="font-size:21px;font-weight:800">{big}</div>'
        f'<div style="font-size:12.5px;opacity:.85;margin-top:1px">{small}</div></div></div>')


_GAUGE_C = 219.911  # 2*pi*35, circumference of the r=35 gauge ring


def gauge_html(label, value, threshold, color, note):
    """Circular SVG gauge for one score, with its threshold noted underneath.

    `value`/`threshold` are raw scores in [0, 1] (the ring clamps); a None
    value renders an empty ring with a dash. Display only - no decision is
    taken here.
    """
    if value is None:
        frac, shown = 0.0, "—"
    else:
        frac = max(0.0, min(1.0, float(value)))
        shown = f"{float(value):.2f}"
    offset = _GAUGE_C * (1.0 - frac)
    thr = "—" if threshold is None else f"{float(threshold):.2f}"
    return (
        f'<div style="flex:1;text-align:center">'
        f'<svg width="86" height="86" viewBox="0 0 86 86">'
        f'<circle cx="43" cy="43" r="35" fill="none" stroke="rgba(255,255,255,.08)" stroke-width="8"/>'
        f'<circle cx="43" cy="43" r="35" fill="none" stroke="{color}" stroke-width="8" stroke-linecap="round" '
        f'stroke-dasharray="{_GAUGE_C:.1f}" stroke-dashoffset="{offset:.1f}" transform="rotate(-90 43 43)"/>'
        f'<text x="43" y="48" text-anchor="middle" fill="#eef5fc" font-size="15" font-weight="800">{shown}</text></svg>'
        f'<div style="font-size:11.5px;color:#8fb0d0;margin-top:2px">{label}<br>'
        f'<span style="color:#637e9a">{note} ≥ {thr}</span></div></div>')


def topbar_html(detector_label, model_name, combo, fps=None, sound_on=True):
    """v2 top bar: brand + live status pills. The FPS pill only ever shows a
    value measured by FpsMeter - never a hard-coded number."""
    fps_txt = "—" if fps is None else f"{fps:.0f} FPS"
    sound_txt = "ON" if sound_on else "OFF"
    pill = ('<span style="display:inline-flex;align-items:center;gap:6px;font-size:11.5px;'
            'background:rgba(255,255,255,.06);border:1px solid rgba(130,175,225,.2);'
            'border-radius:999px;padding:6px 11px;color:#c6daee">{}</span>')
    dot = '<i style="width:7px;height:7px;border-radius:50%;background:#3ddc62;display:inline-block"></i>'
    pills = "".join([
        pill.format(f"{dot}Detector <b style='color:#fff'>{detector_label}</b>"),
        pill.format(f"{dot}Embedding <b style='color:#fff'>{model_name}</b>"),
        pill.format(f"{dot}PAD <b style='color:#fff'>{combo}</b>"),
        pill.format(f"⚡ <b style='color:#fff'>{fps_txt}</b>"),
        pill.format(f"🔊 Sound <b style='color:#fff'>{sound_txt}</b>"),
    ])
    return (
        '<div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;'
        'background:linear-gradient(160deg,rgba(255,255,255,.055),rgba(255,255,255,.02));'
        'border:1px solid rgba(130,175,225,.16);border-radius:16px;padding:12px 16px">'
        '<div style="display:flex;align-items:center;gap:12px">'
        '<div style="width:42px;height:42px;border-radius:12px;background:linear-gradient(135deg,#1667c4,#00b3c8);'
        'display:flex;align-items:center;justify-content:center;font-size:20px">👤</div>'
        '<div><div style="font-size:17.5px;font-weight:800;color:#eaf3fd">Face Verification &amp; Liveness Detection</div>'
        '<div style="font-size:11.5px;color:#8fb0d0;font-style:italic">Recognize • Verify • Prevent Spoof</div></div></div>'
        f'<div style="display:flex;gap:7px;flex-wrap:wrap">{pills}</div></div>')


class FpsMeter:
    """Rolling-average stream FPS measured from handler-call timestamps."""

    def __init__(self, window=10, reset_gap_s=2.0):
        self.window = max(2, int(window))
        self.reset_gap_s = float(reset_gap_s)
        self._times = deque(maxlen=self.window + 1)

    def tick(self, now):
        now = float(now)
        if self._times and now - self._times[-1] > self.reset_gap_s:
            self._times.clear()  # stream paused - start measuring again
        self._times.append(now)
        if len(self._times) < 2:
            return None
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else None


class SessionCounters:
    """Live session counters for the v2 KPI cards (counts only - these are
    this session's event counts, not model metrics)."""

    def __init__(self):
        self.total = 0
        self.granted = 0
        self.spoof = 0
        self.unknown = 0

    def record(self, log_event):
        if log_event == "checked_in":
            self.total += 1
            self.granted += 1
        elif log_event == "spoof_rejected":
            self.total += 1
            self.spoof += 1
        elif log_event == "unknown":
            self.total += 1
            self.unknown += 1

    def counters_html(self):
        def kpi(n, cap, col):
            return (f'<div style="background:rgba(255,255,255,.03);border:1px solid rgba(130,175,225,.13);'
                    f'border-radius:12px;padding:12px 13px"><div style="font-size:21px;font-weight:800;color:{col}">{n}</div>'
                    f'<div style="font-size:11px;color:#8fb0d0;margin-top:2px">{cap}</div></div>')
        return ('<div style="display:grid;grid-template-columns:1fr 1fr;gap:9px">'
                + kpi(self.total, "Total scans", "#6fc3ff")
                + kpi(self.granted, "Access granted", "#3ddc62")
                + kpi(self.spoof, "Spoof rejected", "#ff8a8a")
                + kpi(self.unknown, "Unknown", "#f2cd72") + "</div>")


_LOG_CHIPS = {
    "checked_in": ("Present", "rgba(61,220,98,.14)", "#5eeaa0", "rgba(61,220,98,.3)"),
    "spoof_rejected": ("Spoof rejected", "rgba(212,58,58,.13)", "#ff8a8a", "rgba(212,58,58,.35)"),
    "unknown": ("Unknown", "rgba(224,169,46,.13)", "#f2cd72", "rgba(224,169,46,.35)"),
}


def log_table_html(rows, limit=8):
    """Attendance log view (newest first). Rows are EventLog dicts - IDs,
    timestamps and scores only, never images."""
    def fmt(v):
        return "—" if v in (None, "") else f"{float(v):.2f}"
    if not rows:
        body = ('<div style="padding:12px 14px;font-size:12.5px;color:#8fb0d0">'
                "No events yet this session.</div>")
    else:
        trs = []
        for r in list(rows)[-limit:][::-1]:
            label, bg, fg, bd = _LOG_CHIPS.get(r.get("decision"),
                                               (str(r.get("decision", "—")), "rgba(255,255,255,.06)", "#c6daee", "rgba(130,175,225,.25)"))
            chip = (f'<span style="font-size:10.5px;font-weight:700;padding:3px 10px;border-radius:999px;'
                    f'background:{bg};color:{fg};border:1px solid {bd}">{label}</span>')
            trs.append(
                f'<tr><td style="padding:8px 12px;border-bottom:1px solid rgba(130,175,225,.07);color:#d5e4f2">{r.get("user_id", "—")}</td>'
                f'<td style="padding:8px 12px;border-bottom:1px solid rgba(130,175,225,.07);color:#d5e4f2">{r.get("timestamp", "—")}</td>'
                f'<td style="padding:8px 12px;border-bottom:1px solid rgba(130,175,225,.07);color:#d5e4f2">{fmt(r.get("match_score"))}</td>'
                f'<td style="padding:8px 12px;border-bottom:1px solid rgba(130,175,225,.07);color:#d5e4f2">{fmt(r.get("liveness_score"))}</td>'
                f'<td style="padding:8px 12px;border-bottom:1px solid rgba(130,175,225,.07)">{chip}</td></tr>')
        body = ('<table style="width:100%;border-collapse:collapse;font-size:12.5px">'
                '<tr><th style="text-align:left;padding:8px 12px;color:#8fb0d0;font-size:11.5px">ID</th>'
                '<th style="text-align:left;padding:8px 12px;color:#8fb0d0;font-size:11.5px">TIME</th>'
                '<th style="text-align:left;padding:8px 12px;color:#8fb0d0;font-size:11.5px">MATCH</th>'
                '<th style="text-align:left;padding:8px 12px;color:#8fb0d0;font-size:11.5px">ATTACK</th>'
                '<th style="text-align:left;padding:8px 12px;color:#8fb0d0;font-size:11.5px">STATUS</th></tr>'
                + "".join(trs) + "</table>")
    return ('<div style="background:linear-gradient(160deg,rgba(255,255,255,.055),rgba(255,255,255,.02));'
            'border:1px solid rgba(130,175,225,.16);border-radius:16px;padding:6px 4px">'
            '<div style="padding:8px 12px 4px;font-weight:700;font-size:13.5px;color:#eaf3fd">📋 Attendance Log</div>'
            + body + "</div>")


def result_panel_html(state, identity, smoothed_attack, match_score, pad_thr, match_thr):
    """The whole v2 Verification Result panel: banner, circular gauges,
    step lights and the identity/liveness rows."""
    color = STATE_COLORS_CSS.get(state, "#4da3ff")
    live = None if smoothed_attack is None else 1.0 - float(smoothed_attack)
    gauges = ('<div style="display:flex;gap:8px;padding-top:12px">'
              + gauge_html("Liveness score", live, 1.0 - float(pad_thr), color, "pass")
              + gauge_html("Similarity score", match_score, float(match_thr), color, "match")
              + "</div>")
    live_txt = {"verified": "Real Face Detected", "unknown": "Real Face Detected",
                "spoof": "Spoof Detected"}.get(state, "—")
    name_txt = identity if state == "verified" and identity else ("Unknown" if state == "unknown" else "—")
    rows = ""
    for k, v in [("👤 Name", name_txt), ("🛡 Liveness", live_txt)]:
        rows += (f'<div style="display:flex;gap:10px;padding:8px 2px;border-bottom:1px solid rgba(130,175,225,.1);'
                 f'font-size:13.5px"><span style="width:92px;color:#8fb0d0;flex-shrink:0">{k}</span>'
                 f'<span style="font-weight:600;color:#eef5fc">{v}</span></div>')
    return ('<div style="background:linear-gradient(160deg,rgba(255,255,255,.055),rgba(255,255,255,.02));'
            'border:1px solid rgba(130,175,225,.16);border-radius:16px;padding:13px 15px">'
            '<div style="font-weight:700;font-size:13.5px;color:#eaf3fd;padding-bottom:10px">✔ VERIFICATION RESULT</div>'
            + banner_html(state, identity) + gauges + steps_html(state)
            + f'<div style="padding-top:6px">{rows}</div></div>')


def _bar_html(label, value, marker, color):
    if value is None:
        body = '<span style="color:#888">—</span>'
    else:
        pct = max(0.0, min(1.0, float(value))) * 100
        mark = max(0.0, min(1.0, float(marker))) * 100
        body = (
            f'<div style="position:relative;height:16px;background:#e6e6e6;border-radius:8px">'
            f'<div style="width:{pct:.1f}%;height:16px;background:{color};border-radius:8px"></div>'
            f'<div title="threshold" style="position:absolute;top:-3px;left:{mark:.1f}%;'
            f'width:3px;height:22px;background:#111"></div></div>'
            f'<div style="font-size:13px">{value:.2f} (threshold {marker:.2f})</div>')
    return f'<div style="margin:4px 0"><b>{label}</b>{body}</div>'


def liveness_bar_html(smoothed_attack, pad_thr):
    """Liveness = 1 - smoothed attack score; marker at 1 - pad_thr."""
    live = None if smoothed_attack is None else 1.0 - float(smoothed_attack)
    return _bar_html("Liveness", live, 1.0 - float(pad_thr), "#1a7f1a")


def similarity_bar_html(match_score, match_thr):
    return _bar_html("Similarity", match_score, float(match_thr), "#0057b8")


def steps_html(state):
    """Step lights: Detection -> Liveness -> Verification."""
    if state == "no_face":
        stages = ["grey", "grey", "grey"]
    elif state == "scanning":
        stages = ["green", "grey", "grey"]
    elif state == "spoof":
        stages = ["green", "red", "grey"]
    elif state == "unknown":
        stages = ["green", "green", "red"]
    else:  # verified
        stages = ["green", "green", "green"]
    colors = {"green": "#3ddc62", "red": "#ff6b6b", "grey": "rgba(255,255,255,.14)"}
    names = ["Detection", "Liveness", "Verification"]
    parts = []
    for i, (c, n) in enumerate(zip(stages, names)):
        if i:
            parts.append('<span style="flex:1;border-top:2px solid rgba(255,255,255,.1)"></span>')
        parts.append(
            f'<span style="width:10px;height:10px;border-radius:50%;background:{colors[c]};'
            f'display:inline-block;flex-shrink:0"></span> '
            f'<span style="color:#8fb0d0">{n}</span>')
    return ('<div style="display:flex;align-items:center;gap:6px;padding:12px 0 2px;font-size:11px">'
            + "".join(parts) + "</div>")


def draw_display_frame(img_bgr, face, state):
    """Draw the face-guide oval, darken the outside, and box the face.

    Works on a copy - the input frame is never modified, and nothing is
    saved anywhere (F5 privacy).
    """
    out = img_bgr.copy()
    h, w = out.shape[:2]
    center = (w // 2, h // 2)
    axes = (int(w * 0.32), int(h * 0.42))
    # slightly darken everything outside the oval
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    dark = (out * 0.55).astype(np.uint8)
    out = np.where(mask[..., None] == 255, out, dark).astype(np.uint8)
    cv2.ellipse(out, center, axes, 0, 0, 360, (255, 255, 255), 2)
    # v2 corner brackets around the frame, in the state colour
    bracket = STATE_COLORS_BGR.get(state, (255, 255, 255))
    bl, inset = max(18, min(h, w) // 9), 10
    for (cx, cy, dx, dy) in [(inset, inset, 1, 1), (w - inset, inset, -1, 1),
                             (inset, h - inset, 1, -1), (w - inset, h - inset, -1, -1)]:
        cv2.line(out, (cx, cy), (cx + dx * bl, cy), bracket, 3)
        cv2.line(out, (cx, cy), (cx, cy + dy * bl), bracket, 3)
    cv2.putText(out, "Keep your face inside the oval", (max(5, center[0] - axes[0]), 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if face is not None:
        x, y, bw, bh = [int(v) for v in face.bbox]
        color = STATE_COLORS_BGR.get(state, (200, 200, 200))
        cv2.rectangle(out, (x, y), (x + bw, y + bh), color, 3)
    return out
