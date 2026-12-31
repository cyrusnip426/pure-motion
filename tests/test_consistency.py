"""Which variation matters (ball links, fix-first map), variation through the swing,
timing-sensitivity error bars and evidence badges."""
import numpy as np

from conftest import make_swing
from core.consistency import ball_links, fix_first, variation_by_phase
from core.evidence import evidence_for
from sports.golf.metrics import ANALYZER


def _session(n=10, seed=1):
    """Swings where early extension drives the start line and tempo is just noise."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        ee = rng.normal(3, 2)
        out.append({"values": {"early_extension": ee, "tempo_ratio": rng.normal(3, .4)},
                    "ball": {"found": True, "start_deg": 1.5 * ee + rng.normal(0, .5),
                             "launch_deg": 12 + rng.normal(0, 1)}})
    return out


def test_ball_links_finds_the_real_driver_and_not_the_noise():
    bl = ball_links(_session())
    start = {l["key"]: l for l in bl["links"] if l["what"] == "start"}
    assert start["early_extension"]["strength"] == "strong" and start["early_extension"]["r"] > 0.8
    assert start["tempo_ratio"]["strength"] != "strong"
    assert bl["swings"] == 10 and bl["start_spread"] > 0


def test_ball_links_needs_enough_tracked_swings():
    s = _session(n=8)
    for sw in s[:4]:
        sw["ball"] = {"found": False}
    assert ball_links(s) is None                       # only 4 tracked


def test_fix_first_map():
    rows = [{"key": "early_extension", "label": "EE", "ratio": 1.8},
            {"key": "tempo_ratio", "label": "Tempo", "ratio": 1.6},
            {"key": "spine_tilt_address", "label": "Tilt", "ratio": 0.7}]
    v = {r["key"]: r["verdict"] for r in fix_first(rows, ball_links(_session())["links"])}
    assert v == {"early_extension": "fix_first", "tempo_ratio": "varies_no_link", "spine_tilt_address": "steady"}
    # no ball data at all: nothing can be "fix first"
    assert all(r["verdict"] != "fix_first" for r in fix_first(rows, None))


def _swings_with_spread(top_sd, imp_sd, n=6):
    """Several swings back to back whose hand position at the top / impact varies by the given px."""
    rng = np.random.default_rng(3)
    frames, swings = [], []
    for k in range(n):
        f = make_swing(t0=k * 2000.0, idx0=k * 120)
        dt, di = rng.normal(0, top_sd, 2), rng.normal(0, imp_sd, 2)
        for i, fr in enumerate(f):
            if 57 <= i <= 63:
                fr.keypoints[[9, 10], :2] += dt
            if 72 <= i <= 78:
                fr.keypoints[[9, 10], :2] += di
        base = len(frames)
        frames += f
        swings.append({"phases": {"address": base + 10, "top_of_backswing": base + 60, "impact": base + 75}})
    return frames, swings


def test_variation_by_phase_sees_convergence():
    frames, swings = _swings_with_spread(top_sd=25, imp_sd=3)
    v = variation_by_phase(frames, swings)
    hands = next(f for f in v["features"] if f["key"] == "hands")
    assert hands["spread"]["top_of_backswing"] > hands["spread"]["impact"]
    assert hands["converges"] is True
    frames, swings = _swings_with_spread(top_sd=3, imp_sd=25)
    hands = next(f for f in variation_by_phase(frames, swings)["features"] if f["key"] == "hands")
    assert hands["converges"] is False
    assert variation_by_phase(frames, swings[:2]) is None      # needs 3+ swings


def test_every_full_swing_metric_gets_an_error_bar():
    r = ANALYZER.analyze(make_swing(jitter=1.0), goal="full", club="driver")
    assert r.metrics and all(m.uncertainty is not None and m.uncertainty >= 0 for m in r.metrics)


def test_evidence_badges_come_from_the_audit():
    e = evidence_for("spine_tilt_address", "driver")
    assert e["level"] == "calibrated" and any(b["key"] == "sinclair" for b in e["basis"])
    assert evidence_for("tempo_ratio", "iron")["level"] == "cited"
    assert evidence_for("early_extension", "driver")["level"] == "provisional"
    assert evidence_for("spine_tilt_address__down_the_line", "fairway")["level"] == "calibrated"
