"""Scoring rules (core/scoring.py)."""
from core.scoring import metric_score, percentile, overall, estimate_dist

DIST = {"p5": -5.2, "p10": -3.0, "p25": -0.67, "p50": 2.0, "p75": 4.57, "p90": 7.19, "p95": 8.79}


def test_fault_metric_good_side_is_perfect():
    assert metric_score(-4, "fault_high", DIST) == 100
    assert metric_score(2.0, "fault_high", DIST) == 100


def test_fault_metric_anchors():
    assert metric_score(DIST["p75"], "fault_high", DIST) == 85
    assert metric_score(DIST["p90"], "fault_high", DIST) == 65
    assert metric_score(DIST["p95"], "fault_high", DIST) == 50
    assert metric_score(30, "fault_high", DIST) == 0


def test_fault_low_is_mirrored():
    assert metric_score(DIST["p25"], "fault_low", DIST) == 85
    assert metric_score(10, "fault_low", DIST) == 100


def test_style_metric_plateau_and_tails():
    for v in (DIST["p25"], DIST["p50"], DIST["p75"]):
        assert metric_score(v, "style", DIST) == 100
    assert metric_score(DIST["p10"], "style", DIST) == 80
    assert metric_score(DIST["p95"], "style", DIST) == 60


def test_scores_never_increase_further_out():
    prev = 101
    for v in [2 + i * 0.5 for i in range(40)]:
        sc = metric_score(v, "fault_high", DIST)
        assert sc <= prev
        prev = sc


def test_estimated_distribution_from_target_range():
    d = estimate_dist(2.5, 3.5, 3.0)
    assert abs(d["p10"] - 2.5) < 1e-9 and abs(d["p90"] - 3.5) < 1e-9 and d["p50"] == 3.0
    assert metric_score(3.0, "style", None, 2.5, 3.5, 3.0) == 100
    assert metric_score(2.5, "style", None, 2.5, 3.5, 3.0) == 80


def test_percentile():
    assert percentile(DIST["p50"], DIST) == 50
    assert percentile(DIST["p90"], DIST) == 90
    assert 0 <= percentile(-100, DIST) <= 5 and 95 <= percentile(100, DIST) <= 100


def test_overall_one_big_miss_costs_more_than_average():
    many_fine = [{"score": 100, "priority": "medium"}] * 9
    one_bad = many_fine + [{"score": 40, "priority": "medium"}]
    mean = sum(m["score"] for m in one_bad) / len(one_bad)
    assert overall(one_bad) < mean
    assert overall(many_fine) == 100
