"""Golf analysis on synthetic swings: phases, metrics, slow motion, several swings."""
from dataclasses import replace

from sports.golf.metrics import ANALYZER
from core.timebase import resolve_time_scale, rescale
from core.multiswing import find_swings, find_swings_segmented, analyse_swings
from conftest import make_swing


def phases(r):
    return {p.name: p.frame_idx for p in r.phases}


def test_phases_in_order_and_close(swing):
    r = ANALYZER.analyze(swing, goal="full", club="driver")
    ph = phases(r)
    assert ph["address"] < ph["top_of_backswing"] < ph["impact"] < ph["finish"]
    assert abs(ph["top_of_backswing"] - 60) <= 3
    assert abs(ph["impact"] - 75) <= 3


def test_view_detection():
    assert ANALYZER.analyze(make_swing(), club="driver").extras["view"] == "down_the_line"
    assert ANALYZER.analyze(make_swing(face_on=True), club="driver").extras["view"] == "face_on"


def test_early_extension_tracks_hip_movement():
    def ee(px):
        r = ANALYZER.analyze(make_swing(ee=px), goal="full", club="driver")
        return next(m.value for m in r.metrics if m.key == "early_extension")
    assert ee(0) < ee(15) < ee(30)
    assert abs(ee(0)) < 1.0


def test_metrics_carry_shape_and_range():
    r = ANALYZER.analyze(make_swing(), goal="full", club="iron")
    keys = {m.key for m in r.metrics}
    assert {"spine_tilt_address", "knee_flex_address", "early_extension", "posture_stability"} <= keys
    for m in r.metrics:
        assert m.pro_range[0] <= m.pro_range[1]
        assert getattr(m, "shape", None) in ("style", "fault_high", "fault_low")


def _slow(frames, k):
    """Stretch a 60 fps swing k times as a slowed-down export would (same file rate)."""
    out = []
    for i in range(len(frames) - 1):
        a, b = frames[i], frames[i + 1]
        for j in range(k):
            t = j / k
            n = len(out)
            out.append(replace(a, frame_idx=n, timestamp_ms=n * 1000 / 30,
                               keypoints=a.keypoints * (1 - t) + b.keypoints * t))
    return out


def test_slow_motion_export_is_detected():
    """A 60 fps swing saved as a 30 fps 'slow-mo' export plays 2x slow per in-between frame."""
    base = make_swing(fps=60.0)
    assert resolve_time_scale(base, ANALYZER, "golf", "driver")["factor"] == 1
    slowed = _slow(base, 2)            # 4x slower than real time
    f = resolve_time_scale(slowed, ANALYZER, "golf", "driver")["factor"]
    assert 3 <= f <= 5


def test_real_time_high_fps_file_is_not_rescaled():
    """Original iPhone slo-mo: 240 fps frames on a real-time clock. Picking 240 must not rescale it."""
    fr = make_swing(n=480, fps=240.0)
    t = resolve_time_scale(fr, ANALYZER, "golf", "driver", capture_fps=240)
    assert t["factor"] == 1


def test_three_swings_found_and_summarised():
    swings = [make_swing(t0=s * 6000, idx0=s * 360, jitter=1.0, seed=s, ee=10 + 5 * s) for s in range(3)]
    clip = []
    for s, sw in enumerate(swings):
        clip += sw
        if s < 2:   # walk the hands slowly back to address over 4 s
            a, b = sw[-1], swings[s + 1][0]
            clip += [replace(a, frame_idx=a.frame_idx + 1 + i, timestamp_ms=a.timestamp_ms + (i + 1) * 1000 / 60,
                             keypoints=a.keypoints + (b.keypoints - a.keypoints) * (i + 1) / 240)
                     for i in range(239)]
    sw = find_swings(clip, ANALYZER, "driver")
    assert len(sw) == 3
    res, per = analyse_swings(clip, ANALYZER, sw, goal="full", club="driver")
    ee = next(m for m in res.metrics if m.key == "early_extension")
    assert len(ee.swing_values) == 3 and ee.swing_values[0] < ee.swing_values[2]
    assert res.extras["consistency"]["swings"] == 3


def test_gap_between_windows_is_not_a_swing():
    """Two-pass extraction leaves gaps; hands 'jumping' across a gap must not count as a swing."""
    a = make_swing(idx0=0)
    b = make_swing(idx0=5000, t0=90000)
    assert len(find_swings_segmented(a + b, ANALYZER, "driver")) == 2
