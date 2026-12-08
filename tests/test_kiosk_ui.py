"""Unit tests for the demo-only kiosk UI logic (no webcam, no models):
fake score sequences and fake timestamps only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fvpad.kiosk_ui import (FpsMeter, KioskStateMachine, SessionCounters,  # noqa: E402
                            gauge_html, log_table_html, result_panel_html,
                            topbar_html, ui_settings)

PAD_THR, MATCH_THR = 0.5, 0.30


def sm(**kw):
    kw.setdefault("smoothing_frames", 3)
    return KioskStateMachine(PAD_THR, MATCH_THR, **kw)


def feed(m, t0, scores, identity="ashik", match=0.9, dt=0.1):
    """Feed a run of face-present frames, return the list of FrameViews."""
    return [m.update(t0 + i * dt, True, attack_score=s, identity=identity, match_score=match)
            for i, s in enumerate(scores)]


def test_decision_only_after_n_frames():
    m = sm()
    views = feed(m, 0.0, [0.9, 0.9])
    assert [v.state for v in views] == ["scanning", "scanning"]  # buffer not full yet
    v = feed(m, 0.2, [0.9])[0]
    assert v.state == "spoof" and v.smoothed_attack == 0.9


def test_mean_against_threshold_not_single_frame():
    m = sm()
    views = feed(m, 0.0, [0.9, 0.1, 0.1])  # mean 0.367 < 0.5 despite one high frame
    assert views[-1].state == "verified"
    assert abs(views[-1].smoothed_attack - 0.3667) < 1e-3


def test_reset_after_face_leaves():
    m = sm()
    feed(m, 0.0, [0.9, 0.9])                       # 2 of 3 frames collected
    m.update(0.3, False)                            # face gone
    m.update(1.5, False)                            # > reset_after_s (1.0) since last face
    v = feed(m, 1.6, [0.9])[0]                      # new presence starts from zero
    assert v.state == "scanning"
    views = feed(m, 1.7, [0.9, 0.9])
    assert views[-1].state == "spoof"              # only after 3 fresh frames


def test_short_absence_keeps_buffer():
    m = sm()
    feed(m, 0.0, [0.9, 0.9])
    m.update(0.25, False)                           # brief absence < reset_after_s
    v = feed(m, 0.4, [0.9])[0]
    assert v.state == "spoof"                       # buffer survived


def test_spoof_wins_over_identity():
    m = sm()
    views = feed(m, 0.0, [0.8, 0.8, 0.8], identity="ashik", match=0.99)
    assert views[-1].state == "spoof" and views[-1].identity is None
    assert views[-1].log_event == "spoof_rejected"


def test_verified_needs_match_threshold():
    m = sm()
    views = feed(m, 0.0, [0.1, 0.1, 0.1], identity=None, match=0.10)  # live but no identity
    assert views[-1].state == "unknown" and views[-1].log_event == "unknown"
    m2 = sm()
    views = feed(m2, 0.0, [0.1, 0.1, 0.1], identity="ashik", match=0.29)  # below match_thr
    assert views[-1].state == "unknown"
    m3 = sm()
    views = feed(m3, 0.0, [0.1, 0.1, 0.1], identity="ashik", match=0.30)  # exactly at threshold
    assert views[-1].state == "verified" and views[-1].identity == "ashik"
    assert views[-1].log_event == "checked_in"


def test_one_sound_per_transition():
    m = sm()
    views = feed(m, 0.0, [0.1] * 6, identity="ashik", match=0.9)
    sounds = [v.sound for v in views if v.sound]
    assert [s.split("#")[0] for s in sounds] == ["face_detected", "verified"]
    counters = [int(s.split("#")[1]) for s in sounds]
    assert counters == sorted(counters) and len(set(counters)) == len(counters)
    logs = [v.log_event for v in views if v.log_event]
    assert logs == ["checked_in"]  # staying verified does not re-log


def test_ding_cooldown_and_rearm():
    m = sm()  # ding_cooldown_s = 3.0, reset_after_s = 1.0
    v = m.update(0.0, True, attack_score=0.1)
    assert v.sound and v.sound.startswith("face_detected")
    m.update(0.2, False)
    v = m.update(2.0, True, attack_score=0.1)       # back within cooldown -> silent
    assert v.sound is None
    m.update(2.2, False)
    v = m.update(3.5, True, attack_score=0.1)       # cooldown over, re-armed -> ding
    assert v.sound and v.sound.startswith("face_detected")


def test_prompt_tone_timing():
    m = sm()  # prompt_after_s = 4.0
    assert m.update(0.0, False).sound is None
    assert m.update(3.9, False).sound is None       # not yet
    v = m.update(4.1, False)                        # one soft prompt
    assert v.sound and v.sound.startswith("prompt")
    assert m.update(6.0, False).sound is None       # not repeated for the same stretch
    m.update(6.5, True, attack_score=0.1)           # face appears -> prompt re-arms
    m.update(6.7, False)
    v = m.update(11.0, False)                       # > 4 s into the new stretch -> prompt again
    assert v.sound and v.sound.startswith("prompt")


def test_ui_settings_defaults():
    s = ui_settings({})
    assert s["smoothing_frames"] == 5 and s["reset_after_s"] == 1.0
    assert s["ding_cooldown_s"] == 3.0 and s["prompt_after_s"] == 4.0
    assert s["sound_enabled"] is True
    assert s["share"] is False  # public link is opt-in only
    s2 = ui_settings({"demo": {"smoothing_frames": 7}})
    assert s2["smoothing_frames"] == 7 and s2["prompt_after_s"] == 4.0


# ---- v2 interface helpers (fake scores only) -------------------------------

def test_gauge_html_values_and_none():
    h = gauge_html("Liveness score", 0.9, 0.5, "#3ddc62", "pass")
    assert "Liveness score" in h and "0.90" in h and "0.50" in h
    assert 'stroke-dashoffset="22.0"' in h  # 219.911 * (1 - 0.9)
    empty = gauge_html("Liveness score", None, 0.5, "#4da3ff", "pass")
    assert "—" in empty and 'stroke-dashoffset="219.9"' in empty
    over = gauge_html("Similarity score", 1.4, 0.3, "#3ddc62", "match")  # clamped ring
    assert 'stroke-dashoffset="0.0"' in over and "1.40" in over


def test_topbar_html_pills_and_measured_fps():
    h = topbar_html("YuNet", "buffalo_s", "cnn", fps=None, sound_on=True)
    assert "YuNet" in h and "buffalo_s" in h and "cnn" in h and "ON" in h
    assert "—" in h  # no measured FPS yet - never a hard-coded number
    h2 = topbar_html("YuNet", "buffalo_s", "cnn", fps=12.4, sound_on=False)
    assert "12 FPS" in h2 and "OFF" in h2


def test_fps_meter():
    m = FpsMeter()
    assert m.tick(0.0) is None            # one sample is not a rate
    assert abs(m.tick(0.5) - 2.0) < 1e-9  # two ticks 0.5 s apart -> 2 FPS
    assert abs(m.tick(1.0) - 2.0) < 1e-9
    assert m.tick(10.0) is None           # long pause resets the measurement


def test_session_counters():
    c = SessionCounters()
    c.record(None)
    c.record("checked_in")
    c.record("spoof_rejected")
    c.record("unknown")
    c.record("checked_in")
    assert (c.total, c.granted, c.spoof, c.unknown) == (4, 2, 1, 1)
    h = c.counters_html()
    assert ">4<" in h and ">2<" in h and "Total scans" in h and "Spoof rejected" in h


def test_log_table_html():
    assert "No events yet" in log_table_html([])
    rows = [{"user_id": "ashik", "timestamp": "2026-12-08T10:00:00",
             "match_score": 0.91, "liveness_score": 0.02, "decision": "checked_in"},
            {"user_id": "-", "timestamp": "2026-12-08T10:01:00",
             "match_score": None, "liveness_score": 0.99, "decision": "spoof_rejected"}]
    h = log_table_html(rows)
    assert "ashik" in h and "Present" in h and "Spoof rejected" in h and "0.91" in h
    assert h.index("10:01:00") < h.index("10:00:00")  # newest first


def test_result_panel_html_states():
    v = result_panel_html("verified", "ashik", 0.05, 0.9, PAD_THR, MATCH_THR)
    assert "Access Granted!" in v and "ashik" in v and "0.95" in v  # liveness = 1 - attack
    s = result_panel_html("spoof", None, 0.9, 0.8, PAD_THR, MATCH_THR)
    assert "Access Denied!" in s and "Spoof Detected" in s
    u = result_panel_html("unknown", None, 0.1, 0.2, PAD_THR, MATCH_THR)
    assert "Unknown Person" in u
    n = result_panel_html("no_face", None, None, None, PAD_THR, MATCH_THR)
    assert "Scanning…" in n and "—" in n
