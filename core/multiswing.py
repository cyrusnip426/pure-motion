"""
core/multiswing.py
One video, several swings: find each swing, analyse it on its own, then report
the typical value of every metric (median across swings) and how repeatable it
was (spread across swings).

Why: a range session is usually filmed as one long clip, and swing-to-swing
repeatability is what separated skill levels in Grober & Cholewicki (tempo) and
Yamamoto et al. 2023 (posture). A median over several swings is also steadier
than any single swing at 30 fps.

Swing finding (frames are already on the real-time clock):
  1. hand speed in torso-lengths per second, lightly smoothed
  2. peaks above 45% of the clip's fastest move, at least 2.5 s apart
     (putts: 1.8 s), each the fastest in its neighbourhood
  3. a window around each peak (up to 3.5 s before, 2.5 s after, never
     crossing into the next swing) is phase-detected on its own and kept only
     if it looks like a real stroke: plausible downswing time and, for full
     swings, hands rising well above their address height.
"""

import copy
import json
import pathlib

import numpy as np

from core.phase_detector import wrist_velocity
from core.pose_extractor import KP

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _fps(frames):
    ts = [f.timestamp_ms for f in frames[:60]]
    dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 33.3
    return 1000.0 / dt if dt > 0 else 30.0


def _torso(frames):
    vals = []
    for f in frames:
        k = f.keypoints
        if k is None or (k[[KP["left_shoulder"], KP["right_shoulder"], KP["left_hip"], KP["right_hip"]], 2] < .3).any():
            continue
        sh = (k[KP["left_shoulder"], :2] + k[KP["right_shoulder"], :2]) / 2
        hp = (k[KP["left_hip"], :2] + k[KP["right_hip"], :2]) / 2
        vals.append(float(np.linalg.norm(sh - hp)))
    return float(np.median(vals)) if vals else None


def _wrist_y(f):
    k = f.keypoints
    if k is None or k[KP["left_wrist"], 2] < .3 or k[KP["right_wrist"], 2] < .3:
        return None
    return float((k[KP["left_wrist"], 1] + k[KP["right_wrist"], 1]) / 2)


def find_swings(frames, analyzer, club=None, strikes_ms=None):
    """Return [{"start", "end", "phases"}] with phase frame numbers in the full clip.
    An empty or one-item list means 'treat the clip as a single swing'."""
    n = len(frames)
    if n < 20:
        return []
    fps, torso = _fps(frames), _torso(frames)
    if not torso:
        return []
    putt = club == "putter"
    sec = lambda s: max(1, int(round(s * fps)))
    if putt:
        return _find_putts(frames, analyzer, sec, strikes_ms)
    if putt:
        # only hand movement made while set up over the ball (not bending to place a ball)
        from sports.golf.metrics import putt_stroke_speed
        v = putt_stroke_speed(frames) * fps / torso
    else:
        v = wrist_velocity(frames) * fps / torso                   # torso lengths per second
    k = max(1, sec(0.05))
    v = np.convolve(v, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
    vmax = float(v.max())
    if vmax <= 0:
        return []
    gap = sec(1.8 if putt else 2.5)
    # candidate peaks, strongest first, each claiming its neighbourhood
    order = np.argsort(-v)
    taken = np.zeros(n, bool)
    peaks = []
    for i in order:
        if v[i] < .45 * vmax:
            break
        if taken[max(0, i - gap):i + gap + 1].any():
            continue
        peaks.append(int(i))
        taken[i] = True
    peaks.sort()

    swings = []
    for j, p in enumerate(peaks):
        lo = max(0, p - sec(3.5), (peaks[j - 1] + p) // 2 if j else 0)
        hi = min(n, p + sec(2.5), (p + peaks[j + 1]) // 2 if j + 1 < len(peaks) else n)
        sub = frames[lo:hi]
        try:
            ph = {q.name: q.frame_idx for q in analyzer.detect_phases(sub, club=club)}
        except Exception:      # noqa: BLE001 — a window we can't read just isn't a swing
            continue
        a, t, i = ph.get("address"), ph.get("top_of_backswing"), ph.get("impact")
        if a is None or t is None or i is None or not (a <= t < i):
            continue
        down = (sub[i].timestamp_ms - sub[t].timestamp_ms) / 1000
        if not ((.15 if putt else .12) <= down <= (.9 if putt else .8)):
            continue
        if not putt:
            ya, yt = _wrist_y(sub[a]), _wrist_y(sub[t])
            if ya is None or yt is None or (ya - yt) < .5 * torso:   # hands must rise (image y grows downward)
                continue
        swings.append({"start": lo, "end": hi, "phases": {k2: lo + v2 for k2, v2 in ph.items()}})
    return swings


def _find_putts(frames, analyzer, sec, strikes_ms=None):
    """Putts: a putting stroke is too small to stand out by hand speed (bending down to put a
    ball down is far faster), so look inside each stretch where the golfer is set up over the
    ball for a clean back-and-through stroke. strikes_ms (sounds from the audio track) only
    break ties: a stroke with a click at its impact beats a practice stroke without one. A
    click alone is not trusted, since indoors the ball hitting a wall clicks too."""
    from sports.golf.metrics import putt_setups
    swings = []
    for lo, hi in putt_setups(frames):
        sub = frames[lo:hi + 1]
        try:
            ph = {q.name: q.frame_idx for q in analyzer._putt_phases(sub, strikes_ms)}
        except Exception:      # noqa: BLE001 — a stretch we can't read just isn't a putt
            continue
        a, t, i, f = ph.get("address"), ph.get("top_of_backswing"), ph.get("impact"), ph.get("finish")
        if None in (a, t, i, f) or not (a < t < i <= f):
            continue
        fwd = (sub[i].timestamp_ms - sub[t].timestamp_ms) / 1000
        back = (sub[t].timestamp_ms - sub[a].timestamp_ms) / 1000
        if not (.1 <= fwd <= .9 and .15 <= back <= 2.0):
            continue
        swings.append({"start": lo, "end": hi + 1, "phases": {k: lo + v for k, v in ph.items()}})
    return swings


def swing_windows(scan, club=None, before_s=3.2, after_s=2.4):
    """From a quick low-detail pass, the time windows (ms) that contain fast hand
    movement — candidate swings. Windows are padded and merged; None means 'can't
    tell, analyse the whole clip'."""
    if len(scan) < 10:
        return None
    torso = _torso(scan)
    if not torso:
        return None
    t = np.array([f.timestamp_ms for f in scan])
    v = np.zeros(len(scan))
    for i in range(1, len(scan)):
        a, b = scan[i - 1], scan[i]
        if a.keypoints is None or b.keypoints is None:
            continue
        ka, kb = a.keypoints, b.keypoints
        if min(ka[KP["left_wrist"], 2], ka[KP["right_wrist"], 2], kb[KP["left_wrist"], 2], kb[KP["right_wrist"], 2]) < .3:
            continue
        wa = (ka[KP["left_wrist"], :2] + ka[KP["right_wrist"], :2]) / 2
        wb = (kb[KP["left_wrist"], :2] + kb[KP["right_wrist"], :2]) / 2
        dt = (b.timestamp_ms - a.timestamp_ms) / 1000
        if dt > 0:
            v[i] = np.linalg.norm(wb - wa) / torso / dt
    vmax = float(v.max())
    if vmax <= 0:
        return None
    thr = .3 * vmax                     # generous: the full pass decides what is really a swing
    wins = []
    edge = 1200                         # picking the phone up / putting it down at either end
    for i in np.where(v >= thr)[0]:
        if t[i] - t[0] < edge or t[-1] - t[i] < edge:
            continue
        a, b = t[i] - before_s * 1000, t[i] + after_s * 1000
        if wins and a <= wins[-1][1]:
            wins[-1][1] = max(wins[-1][1], b)
        else:
            wins.append([a, b])
    return [(max(t[0], a), min(t[-1], b)) for a, b in wins] or None


def segments(frames, max_gap_frames=8):
    """Split a frame list into runs of consecutive video frames (two-pass extraction
    leaves gaps between swing windows). Returns [(start, end)] list indices."""
    out, s0 = [], 0
    for i in range(1, len(frames)):
        a, b = frames[i - 1].frame_idx, frames[i].frame_idx
        if a is not None and b is not None and b - a > max_gap_frames:
            out.append((s0, i)); s0 = i
    out.append((s0, len(frames)))
    return out


def find_swings_segmented(frames, analyzer, club=None, strikes_ms=None):
    """find_swings run separately on each run of consecutive frames, so hand
    'movement' across a gap between windows never looks like a swing."""
    found = []
    for a, b in segments(frames):
        for s in find_swings(frames[a:b], analyzer, club, strikes_ms):
            found.append({"start": s["start"] + a, "end": s["end"] + a,
                          "phases": {k: v + a for k, v in s["phases"].items()}})
    return found


def consistency_benchmarks(sport="golf"):
    try:
        ref = json.loads((ROOT / "data" / "pro_refs" / f"{sport}.json").read_text(encoding="utf-8"))
        return (ref.get("consistency") or {}).get("metrics", {})
    except Exception:          # noqa: BLE001
        return {}


def analyse_swings(frames, analyzer, swings, goal=None, club=None, view=None, sport="golf"):
    """Analyse each swing window; return (combined AnalysisResult, per-swing list)."""
    from core.metric_base import Phase
    results = []
    for k, s in enumerate(swings):
        sub = frames[s["start"]:s["end"]]
        known = None
        if club == "putter" and s.get("phases"):
            # putts: keep the stroke the finder chose (it may have used the strike sound)
            known = [Phase(k, v - s["start"], 0.7) for k, v in s["phases"].items()]
        r = analyzer.analyze(sub, goal=goal, club=club, view=view, phases=known)
        for ph in r.phases:
            ph.frame_idx += s["start"]
        results.append(r)
    if not results:
        return None, []

    # every metric's values across the swings
    keys, by_key = [], {}
    for r in results:
        for m in r.metrics:
            if m.key not in by_key:
                keys.append(m.key)
                by_key[m.key] = []
            by_key[m.key].append(float(m.value))
    med = {k: float(np.median(vs)) for k, vs in by_key.items()}

    # representative swing: values closest to the medians (scaled by each target range)
    def dist(r):
        d = 0.0
        for m in r.metrics:
            w = max(1e-6, (m.pro_range[1] - m.pro_range[0]))
            d += abs(float(m.value) - med[m.key]) / w
        return d + (len(keys) - len(r.metrics))        # prefer swings where everything was measured
    rep_i = int(np.argmin([dist(r) for r in results]))
    rep = results[rep_i]

    bench = consistency_benchmarks(sport)
    metrics = []
    for k in keys:
        src = next(m for r in [rep] + results for m in r.metrics if m.key == k)
        m = copy.copy(src)
        vals = by_key[k]
        m.value = round(med[k], 2)
        uncs = [float(x.uncertainty) for r in results for x in r.metrics
                if x.key == k and getattr(x, "uncertainty", None) is not None]
        m.uncertainty = round(float(np.median(uncs)), 2) if uncs else None
        m.swing_values = [round(x, 2) for x in vals]
        m.spread = round(float(np.std(vals, ddof=1)), 2) if len(vals) > 1 else None
        if len(vals) > 1:
            m.explanation = (m.explanation or "") + f" Typical value over {len(vals)} swings (median)."
        metrics.append(m)

    # consistency: your spread vs the pros' swing-to-swing spread
    rows, wsum, ssum = [], 0.0, 0.0
    PW = {"critical": 3.0, "high": 2.0, "medium": 1.0, "low": 0.5}
    for m in metrics:
        b = bench.get(m.key)
        if m.spread is None or not b:
            continue
        ratio = m.spread / b["pro_sd"] if b["pro_sd"] > 0 else None
        if ratio is None:
            continue
        score = 100.0 if ratio <= 1 else max(0.0, 100.0 * (1 - (ratio - 1) / 2))   # 0 at 3× the pros' spread
        w = PW.get(getattr(m, "priority", "medium"), 1.0)
        wsum += w; ssum += w * score
        rows.append({"key": m.key, "label": m.label, "unit": m.unit, "spread": m.spread,
                     "pro_spread": b["pro_sd"], "ratio": round(ratio, 2), "score": int(round(score)),
                     "values": m.swing_values})
    rows.sort(key=lambda r: r["ratio"], reverse=True)
    consistency = None if len(results) < 2 else {
        "swings": len(results),
        "score": int(round(ssum / wsum)) if wsum else None,
        "metrics": rows,
        "note": ("Spread = standard deviation across your swings. Compared with tour pros' swing-to-swing "
                 "spread measured the same way (GolfDB). At or below the pros' spread scores 100; three "
                 "times it scores 0."),
    }

    per_swing = []
    for k, (s, r) in enumerate(zip(swings, results)):
        per_swing.append({
            "n": k + 1, "start": s["start"], "end": s["end"],
            "phases": [{"name": p.name, "frame": int(p.frame_idx)} for p in r.phases],
            "values": {m.key: round(float(m.value), 2) for m in r.metrics},
            "representative": k == rep_i,
        })

    combined = copy.copy(rep)
    combined.metrics = metrics
    combined.extras = dict(rep.extras or {})
    combined.extras["consistency"] = consistency
    combined.extras["swings"] = per_swing
    if club != "putter":
        from core.consistency import variation_by_phase
        try:
            combined.extras["variation_by_phase"] = variation_by_phase(
                frames, [{"phases": {p.name: int(p.frame_idx) for p in r.phases}} for r in results])
        except Exception:      # noqa: BLE001 — an extra view of the data, never worth failing for
            combined.extras["variation_by_phase"] = None
    notes = list(combined.extras.get("view_notes") or [])
    if len(results) > 1:
        notes.insert(0, f"Found {len(results)} swings in this video. Each number is your typical (median) value; "
                        f"pick a swing tab under the video to see that swing on its own.")
    combined.extras["view_notes"] = notes
    return combined, per_swing
