"""Unit tests for the demo-only kiosk UI logic (no webcam, no models):
fake score sequences and fake timestamps only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fvpad.kiosk_ui import KioskStateMachine, ui_settings  # noqa: E402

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
    s2 = ui_settings({"demo": {"smoothing_frames": 7}})
    assert s2["smoothing_frames"] == 7 and s2["prompt_after_s"] == 4.0
