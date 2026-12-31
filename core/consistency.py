"""
core/consistency.py
Which of your swing-to-swing variations actually matters, and where in the swing your
variation lives.

1. ball_links(swings, ...): within one range session, each body metric's values across the
   swings are correlated with that swing's start line and launch (from the ball tracker).
   A link is called "strong" only with |r| >= 0.6 AND p < 0.05; "possible" with |r| >= 0.4.
   With 5-10 swings correlations are noisy, and the report says so.

2. fix_first(consistency_rows, links): crosses that with the spread-vs-pros consistency:
     varies more than pros AND strongly linked to the ball  -> fix first
     varies more than pros, no link                -> varies, but isn't moving your ball (yet)
     at or below the pros' spread                  -> steady

3. variation_by_phase(frames, swings): for 3+ swings, the spread across swings at address,
   top and impact of hand, head and hip position (% torso) and spine tilt (degrees).
   Motor-control idea: skilled movers vary in the middle of a movement and converge at the
   target (Arutyunyan et al. 1968, pistol shooting; reviewed for golf by Langdown et al. 2012),
   so a spread that shrinks from the top to impact is a good sign. This is a principle from
   motor-control research, not a golf-validated 2D benchmark, and is labelled that way.
"""
from __future__ import annotations

import math

import numpy as np

MIN_BALL_SWINGS = 5
MIN_PHASE_SWINGS = 3
KP = {"nose": 0, "l_sh": 5, "r_sh": 6, "l_wr": 9, "r_wr": 10, "l_hip": 11, "r_hip": 12, "l_an": 15, "r_an": 16}


# ---------------------------------------------------------------- 1. what moves your ball
def _pearson(x, y):
    """(r, p) for two equal-length lists; p from scipy when available, else None."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None, None
    try:
        from scipy.stats import pearsonr
        r, p = pearsonr(x, y)
        return float(r), float(p)
    except Exception:          # noqa: BLE001
        return float(np.corrcoef(x, y)[0, 1]), None


def ball_links(swings, labels=None, units=None, min_swings=MIN_BALL_SWINGS):
    """swings: [{"values": {key: value}, "ball": {"found", "start_deg", "launch_deg"}}].
    Returns {"swings", "links": [...], "start_spread", "note"} or None when there aren't
    enough swings with the ball tracked."""
    labels, units = labels or {}, units or {}
    tracked = [s for s in swings if (s.get("ball") or {}).get("found") and s.get("values")]
    if len(tracked) < min_swings:
        return None
    links = []
    keys = sorted({k for s in tracked for k in s["values"]})
    for what, field in (("start", "start_deg"), ("launch", "launch_deg")):
        for k in keys:
            pts = [(float(s["values"][k]), float(s["ball"][field])) for s in tracked
                   if k in s["values"] and s["ball"].get(field) is not None]
            if len(pts) < min_swings:
                continue
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            r, p = _pearson(xs, ys)
            if r is None or math.isnan(r):
                continue
            slope = float(np.polyfit(xs, ys, 1)[0])
            sd = float(np.std(xs, ddof=1))
            strength = ("strong" if abs(r) >= 0.6 and p is not None and p < 0.05 else
                        "possible" if abs(r) >= 0.4 else "none")
            links.append({"key": k, "label": labels.get(k, k), "unit": units.get(k, ""), "what": what,
                          "r": round(r, 2), "p": round(p, 3) if p is not None else None,
                          "strength": strength, "n": len(pts),
                          "per_sd_deg": round(slope * sd, 2), "metric_sd": round(sd, 2),
                          "points": [[round(a, 2), round(b, 2)] for a, b in pts]})
    links.sort(key=lambda l: abs(l["r"]), reverse=True)
    starts = [float(s["ball"]["start_deg"]) for s in tracked if s["ball"].get("start_deg") is not None]
    return {
        "swings": len(tracked),
        "links": links,
        "start_spread": round(float(np.std(starts, ddof=1)), 1) if len(starts) > 1 else None,
        "note": (f"Each dot is one swing from this video ({len(tracked)} with the ball tracked). r = correlation; "
                 "'strong' needs |r| ≥ 0.6 and p < 0.05, 'possible' |r| ≥ 0.4. With under ~10 swings a link "
                 "can appear by chance, so treat it as a lead to test, not proof."),
    }


# ---------------------------------------------------------------- 2. fix-first map
def fix_first(cons_rows, links):
    """cons_rows: the consistency rows (key, label, ratio, ...). links: ball_links()["links"].
    Returns rows with a "verdict" for every metric that has a spread."""
    best = {}
    for l in (links or []):
        if l["strength"] == "none":
            continue
        cur = best.get(l["key"])
        if cur is None or abs(l["r"]) > abs(cur["r"]):
            best[l["key"]] = l
    out = []
    for row in cons_rows or []:
        link = best.get(row["key"])
        varies = row.get("ratio") is not None and row["ratio"] > 1.0
        if varies and link and link["strength"] == "strong":
            verdict, why = "fix_first", "varies more than tour pros and goes with your ball"
        elif varies and link:
            verdict, why = "varies_no_link", ("varies more than tour pros; possibly linked to your ball "
                                              "(not significant yet, film more swings)")
        elif varies:
            verdict, why = "varies_no_link", ("varies more than tour pros, but doesn't line up with your ball "
                                              "in this video" if links is not None else
                                              "varies more than tour pros (not enough swings with the ball "
                                              "tracked to link it to your ball)")
        else:
            verdict, why = "steady", "as repeatable as tour pros"
        out.append({"key": row["key"], "label": row["label"], "ratio": row.get("ratio"), "verdict": verdict,
                    "why": why, "link": ({"what": link["what"], "r": link["r"], "strength": link["strength"],
                                          "per_sd_deg": link["per_sd_deg"]} if link else None)})
    order = {"fix_first": 0, "varies_no_link": 1, "steady": 2}
    out.sort(key=lambda r: (order[r["verdict"]], -(r["ratio"] or 0)))
    return out


# ---------------------------------------------------------------- 3. variation through the swing
def _pt(f, a, b=None, conf=0.3):
    k = f.keypoints if f is not None else None
    if k is None:
        return None
    ids = [KP[a]] + ([KP[b]] if b else [])
    if any(k[i, 2] < conf for i in ids):
        return None
    return k[ids, :2].mean(axis=0)


def _positions(f):
    """Position features of one frame, in % torso (positions) and degrees (tilt)."""
    hip, sh = _pt(f, "l_hip", "r_hip"), _pt(f, "l_sh", "r_sh")
    if hip is None or sh is None:
        return {}
    torso = float(np.linalg.norm(sh - hip)) or 1e-9
    feet = _pt(f, "l_an", "r_an")
    base = feet if feet is not None else hip
    out = {}
    hands = _pt(f, "l_wr", "r_wr")
    if hands is not None:
        out["hands"] = (hands - hip) / torso * 100
    nose = _pt(f, "nose")
    if nose is not None:
        out["head"] = (nose - base) / torso * 100
    if feet is not None:
        out["hips"] = (hip - feet) / torso * 100
    d = sh - hip
    out["spine"] = np.array([math.degrees(math.atan2(abs(d[0]), abs(d[1]) or 1e-9))])
    return out


PHASE_FEATURES = [
    ("hands", "Hand position", "% torso"),
    ("head", "Head position", "% torso"),
    ("hips", "Hip position", "% torso"),
    ("spine", "Spine tilt", "°"),
]
PHASES = [("address", "Address"), ("top_of_backswing", "Top"), ("impact", "Impact")]


def _spread(vectors):
    """Spread of 1D or 2D points across swings: RMS distance from their mean (= SD in 1D)."""
    a = np.array(vectors, float)
    if len(a) < 2:
        return None
    c = a - a.mean(axis=0)
    return float(np.sqrt((c ** 2).sum(axis=1).sum() / (len(a) - 1)))


def variation_by_phase(frames, swings, min_swings=MIN_PHASE_SWINGS):
    """swings: [{"phases": {name: frame index into frames}}]. Returns
    {"swings", "features": [{"key", "label", "unit", "spread": {phase: value}, "converges"}], "note"}."""
    if len(swings) < min_swings:
        return None
    per = {key: {ph: [] for ph, _ in PHASES} for key, _, _ in PHASE_FEATURES}
    for s in swings:
        for ph, _ in PHASES:
            i = s["phases"].get(ph)
            if i is None or not (0 <= i < len(frames)):
                continue
            # nearest frame with a pose, within 3 frames
            f = next((frames[j] for d in range(4) for j in (i - d, i + d)
                      if 0 <= j < len(frames) and frames[j].keypoints is not None), None)
            for key, v in _positions(f).items():
                per[key][ph].append(v)
    feats = []
    for key, label, unit in PHASE_FEATURES:
        sp = {ph: _spread(per[key][ph]) if len(per[key][ph]) >= min_swings else None for ph, _ in PHASES}
        if sp["top_of_backswing"] is None or sp["impact"] is None:
            continue
        top, imp = sp["top_of_backswing"], sp["impact"]
        feats.append({"key": key, "label": label, "unit": unit,
                      "spread": {ph: (round(v, 1) if v is not None else None) for ph, v in sp.items()},
                      "converges": bool(imp < 0.8 * top) if top > 0 else None})
    if not feats:
        return None
    return {
        "swings": len(swings),
        "phases": [{"key": k, "label": l} for k, l in PHASES],
        "features": feats,
        "note": ("Spread across your swings at each moment of the swing. In motor-control research skilled "
                 "movers vary in the middle of a movement and converge at the target (Arutyunyan et al. 1968; "
                 "for golf, the review by Langdown et al. 2012), so spread shrinking from the top to impact "
                 "means your body is correcting on the way down. A principle, not a golf benchmark measured "
                 "with phone video."),
    }
