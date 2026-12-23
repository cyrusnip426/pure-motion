"""
core/scoring.py
How a single measurement becomes a 0–100 score, and how metric scores become one
overall score. Mirrored in frontend/index.html (metricScore) — keep them in step.

A metric's score depends on where the value sits among tour pros measured the
same way (GolfDB, our pipeline) and on what kind of metric it is:

  style       (spine tilt, knee flex, how far you turn, tempo…): pros differ by
              build and club, so the whole middle half of pros (p25–p75) scores
              100; 80 at p10/p90, 60 at p5/p95, then down to 0.
  fault_high  (early extension, head movement, posture wobble, over-the-top…):
              only one direction is a fault. Anything up to the typical pro (p50)
              scores 100; 85 at p75, 65 at p90, 50 at p95, then down to 0. Stricter
              than style: pro numbers include some faulty swings and camera noise.
  fault_low   the same, mirrored (posture held: standing up is the fault).

Without a measured pro distribution, percentiles are estimated from the target
range, taken as the pros' 10th–90th percentile around the average.

Overall score: 100 minus the weighted root-mean-square shortfall, so one big
miss costs more than several small ones (an average of 14 scores let a single
real fault disappear).
"""

import math

PCTS = (5, 10, 25, 50, 75, 90, 95)
PRIORITY_WEIGHTS = {"critical": 3.0, "high": 2.0, "medium": 1.0, "low": 0.5}


def estimate_dist(lo, hi, avg):
    """Percentiles from a target range read as p10–p90 (normal-ish, each side scaled)."""
    if avg is None or not (lo <= avg <= hi):
        avg = (lo + hi) / 2
    wl, wu = max(avg - lo, 1e-6), max(hi - avg, 1e-6)
    z = {5: -1.645, 10: -1.2816, 25: -0.674, 50: 0.0, 75: 0.674, 90: 1.2816, 95: 1.645}
    return {f"p{p}": avg + (z[p] / 1.2816) * (wl if z[p] < 0 else wu) for p in PCTS}


def percentile(value, dist):
    """Where value sits among pros, 0–100 (piecewise-linear between stored percentiles)."""
    pts = [(dist[f"p{p}"], p) for p in PCTS]
    if value <= pts[0][0]:
        w = max(pts[2][0] - pts[0][0], 1e-6)
        return max(0.0, 5 - 5 * (pts[0][0] - value) / w)
    if value >= pts[-1][0]:
        w = max(pts[-1][0] - pts[-3][0], 1e-6)
        return min(100.0, 95 + 5 * (value - pts[-1][0]) / w)
    for (v0, q0), (v1, q1) in zip(pts, pts[1:]):
        if v0 <= value <= v1:
            return q0 + (q1 - q0) * ((value - v0) / (v1 - v0) if v1 > v0 else 0)
    return 50.0


def _interp(x, xs, ys):
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * ((x - x0) / (x1 - x0) if x1 > x0 else 0)
    return ys[-1]


def _side(value, d, high):
    """Score along one side, from the median outwards. high=True: values above p50."""
    sgn = 1 if high else -1
    # distance from the median in that direction, at each anchor
    a = [0.0, sgn * (d[f"p{75 if high else 25}"] - d["p50"]), sgn * (d[f"p{90 if high else 10}"] - d["p50"]),
         sgn * (d[f"p{95 if high else 5}"] - d["p50"])]
    a = [max(x, 1e-6 * (i + 1)) if i else 0.0 for i, x in enumerate(a)]
    x = sgn * (value - d["p50"])
    return a, x


def metric_score(value, shape, dist=None, lo=None, hi=None, avg=None):
    """0–100 for one measurement (see module docstring)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    d = dist if dist and all(f"p{p}" in dist for p in PCTS) else estimate_dist(lo, hi, avg)
    if shape in ("fault_high", "fault_low"):
        high = shape == "fault_high"
        a, x = _side(value, d, high)
        if x <= 0:
            return 100
        ys = [100, 85, 65, 50]
        if x <= a[3]:
            return round(_interp(x, a, ys))
        return round(max(0.0, 50 * (1 - (x - a[3]) / (1.5 * a[3]))))
    # style (default): plateau across the middle half
    high = value >= d["p50"]
    q_in, q_mid, q_out = (d["p75"], d["p90"], d["p95"]) if high else (d["p25"], d["p10"], d["p5"])
    x = abs(value - d["p50"])
    a = [abs(q_in - d["p50"]), abs(q_mid - d["p50"]), abs(q_out - d["p50"])]
    a = [max(v, 1e-6 * (i + 1)) for i, v in enumerate(a)]
    if x <= a[0]:
        return 100
    if x <= a[2]:
        return round(_interp(x, a, [100, 80, 60]))
    w = max(a[2] - a[0], 1e-6)
    return round(max(0.0, 60 * (1 - (x - a[2]) / (1.5 * w))))


def overall(metrics):
    """metrics: dicts with "score" (0–100) and "priority". 100 − weighted RMS shortfall."""
    ws = [(PRIORITY_WEIGHTS.get(m.get("priority", "medium"), 1.0), m["score"]) for m in metrics if m.get("score") is not None]
    if not ws:
        return 0
    tot = sum(w for w, _ in ws)
    return int(round(100 - math.sqrt(sum(w * (100 - s) ** 2 for w, s in ws) / tot)))
