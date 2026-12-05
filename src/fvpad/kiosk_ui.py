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
# Rendering helpers (display only - the caller passes a COPY of the frame)
# ---------------------------------------------------------------------------

_BANNERS = {
    "verified": ("✅", "Verified: {name}", "#1a7f1a"),
    "spoof": ("❌", "Spoof detected", "#b00020"),
    "unknown": ("⚠️", "Unknown person", "#9a7b00"),
    "scanning": ("🔍", "Scanning…", "#0057b8"),
    "no_face": ("🙂", "Place your face inside the oval", "#555555"),
}


def banner_html(state, identity=None):
    emoji, text, color = _BANNERS[state]
    if state == "verified":
        text = text.format(name=identity or "")
    return (f'<div style="padding:10px 14px;border-radius:10px;background:{color};'
            f'color:white;font-size:22px;font-weight:600;text-align:center">'
            f'{emoji} {text}</div>')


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
    colors = {"green": "#1a7f1a", "red": "#b00020", "grey": "#bbbbbb"}
    names = ["Detection", "Liveness", "Verification"]
    dots = " &nbsp;→&nbsp; ".join(
        f'<span style="color:{colors[c]};font-size:18px">●</span> {n}'
        for c, n in zip(stages, names))
    return f'<div style="font-size:15px;padding:4px 2px">{dots}</div>'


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
    cv2.putText(out, "Keep your face inside the oval", (max(5, center[0] - axes[0]), 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if face is not None:
        x, y, bw, bh = [int(v) for v in face.bbox]
        color = STATE_COLORS_BGR.get(state, (200, 200, 200))
        cv2.rectangle(out, (x, y), (x + bw, y + bh), color, 3)
    return out
