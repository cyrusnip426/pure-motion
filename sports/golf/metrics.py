"""
Golf swing analyzer module.

Camera views
  face_on        — camera in front of the golfer, facing their chest
  down_the_line  — camera behind the golfer, looking down the target line
Each metric is only measured from the view that can actually see it. The view
is either chosen by the user or auto-detected from shoulder width at address.

Club + goal
  Targets come from data/pro_refs/golf_<club>.json when a club is chosen
  (falling back to golf.json), and each metric's `goal_priority` sets how much
  it matters for the golfer's goal (critical / high / medium / low).

Key biomechanical metrics:
  Face-on:        Shoulder / hip turn at top, peak X-Factor and X-Factor
                  stretch [Meister 2011; Myers 2008; Cheetham], Shoulder Arc
  Down-the-line:  Spine Tilt at address, Knee Flex at address,
                  Posture Held address→impact [Sinclair 2014],
                  Posture Stability (ear–hip tilt SD) [Yamamoto 2023],
                  Early Extension (% body height) [Martin 2026 preprint],
                  Hand Path in Transition (over-the-top proxy)
  Either view:    Head Movement, Tempo (backswing : downswing)
Values marked verified: false in the reference files are provisional.
"""

import copy
import json
import pathlib

import numpy as np
from core.metric_base import SportAnalyzer, Phase, Metric
from core.pose_extractor import PoseFrame, kp, angle_2d, line_angle_from_vertical, midpoint, KP
from core.phase_detector import (
    find_stillest_frame, find_peak_wrist_speed,
    hip_shoulder_separation, wrist_velocity,
)

FACE_ON = "face_on"
DTL = "down_the_line"
VIEW_LABELS = {FACE_ON: "Face-on", DTL: "Down-the-line"}

# Which metrics each kind of stroke measures, by the camera view that can see them.
# Used to tell the user what's missing and why, instead of hiding it.
METRIC_LABELS = {
    "spine_tilt_address": "Spine Tilt (Address)", "knee_flex_address": "Knee Flex (Address)",
    "posture_retention": "Posture Held (Address → Impact)", "early_extension": "Early Extension (Hips → Ball)",
    "transition_hand_path": "Hand Path in Transition", "shoulder_turn_top": "Shoulder Turn (Top)",
    "hip_turn_top": "Hip Turn (Top)", "x_factor": "X-Factor (Shoulders vs Hips)",
    "x_factor_stretch": "X-Factor Stretch (Top → Downswing)", "posture_stability": "Posture Stability (Tilt Wobble)", "shoulder_arc": "Shoulder Rotation Arc",
    "head_movement": "Head Movement", "tempo_ratio": "Tempo (Back : Down)",
    "tempo_putt": "Putting Tempo (Back : Through)", "stroke_ratio": "Stroke Length (Through ÷ Back)",
    "hip_sway": "Lower-Body Stillness", "arm_triangle": "Arm Triangle Held",
}
EXPECTED = {
    "full": {DTL: ["spine_tilt_address", "knee_flex_address", "posture_retention", "posture_stability",
                   "early_extension", "transition_hand_path"],
             FACE_ON: ["shoulder_turn_top", "hip_turn_top", "x_factor", "x_factor_stretch", "shoulder_arc"],
             "any": ["head_movement", "tempo_ratio"]},
    "putter": {DTL: [], FACE_ON: ["stroke_ratio"],
               "any": ["tempo_putt", "head_movement", "hip_sway", "arm_triangle"]},
}

# Shoulder width ÷ torso length at address. Face-on shows both shoulders side
# by side (ratio ~0.6–1.0); down-the-line shows them nearly overlapping (~0–0.3).
VIEW_RATIO_THRESHOLD = 0.45


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------

def _ok(f, names, min_conf=0.25):
    return f is not None and f.keypoints is not None and all(
        f.keypoints[KP[n], 2] >= min_conf for n in names)


def _mid(f, a, b):
    return midpoint(kp(f, a), kp(f, b))


def _torso(f):
    return float(np.linalg.norm(_mid(f, "left_shoulder", "right_shoulder")
                                - _mid(f, "left_hip", "right_hip"))) + 1e-9


def _wrists(f):
    if not _ok(f, ["left_wrist", "right_wrist"], 0.3):
        return None
    return _mid(f, "left_wrist", "right_wrist")


def putt_hand_track(frames):
    """Hand position per frame for putting, (n, 2) with NaN where unknown. Both hands hold the
    grip, so the wrists should sit close together. Face-on, one wrist often disappears against
    the body and the pose model leaves it stuck near the hip, with a lower confidence, while the
    hands move. When the two wrists are more than a quarter of a torso apart, trust the more
    confident one; if their confidences are close, the one nearest where the hands just were."""
    out = np.full((len(frames), 2), np.nan)
    prev = None
    for i, f in enumerate(frames):
        w = _wrists(f)
        if w is None:
            continue
        l, r = f.keypoints[KP["left_wrist"]], f.keypoints[KP["right_wrist"]]
        if np.linalg.norm(l[:2] - r[:2]) > 0.25 * _torso(f):
            if abs(l[2] - r[2]) >= 0.1 or prev is None:
                w = (l if l[2] >= r[2] else r)[:2]
            else:
                w = min((l[:2], r[:2]), key=lambda q: float(np.linalg.norm(q - prev)))
        out[i] = w
        prev = out[i]
    return out


def putt_stroke_speed(frames, window=3, edge_s=0.3, parts=False):
    """Horizontal hand speed (px/frame, hands relative to the hips) that only counts while the
    golfer is set up over the ball: head well above the hips and hands near hip height. Bending
    down to put a new ball down moves the hands far more than a putt does, so without this gate
    the 'fastest hand movement' in a practice clip is the ball being placed, not the stroke.
    Frames within edge_s of an unsettled frame read 0 as well (the start and end of a bend)."""
    n = len(frames)
    hands = putt_hand_track(frames)
    x = np.full(n, np.nan)
    settled = np.zeros(n, bool)
    for i, f in enumerate(frames):
        if not _ok(f, ["nose", "left_hip", "right_hip", "left_shoulder", "right_shoulder"]):
            continue
        w = hands[i]
        if np.isnan(w[0]):
            continue
        hip = _mid(f, "left_hip", "right_hip")
        t = _torso(f)
        x[i] = w[0] - hip[0]
        settled[i] = (hip[1] - kp(f, "nose")[1]) > 0.7 * t and (w[1] - hip[1]) < 0.6 * t
    if n >= 2 and frames[-1].timestamp_ms > frames[0].timestamp_ms:
        fps = (n - 1) * 1000.0 / (frames[-1].timestamp_ms - frames[0].timestamp_ms)
    else:
        fps = 30.0
    e = max(1, int(round(edge_s * fps)))
    ok = settled.copy()
    for i in np.where(~settled)[0]:
        ok[max(0, i - e):i + e + 1] = False
    v = np.zeros(n)
    for i in range(window, n - window):
        a, b = x[i - window], x[i + window]
        if ok[i - window:i + window + 1].all() and not (np.isnan(a) or np.isnan(b)):
            v[i] = abs(b - a) / (2 * window)
    return (v, ok, x) if parts else v


def putt_setups(frames, min_s=1.2):
    """[(start, end)] frame ranges where the golfer stands set up over the ball for at least
    min_s seconds. In a practice clip each one normally holds one putt: set up, putt, then
    bend down for the next ball (which ends the stretch)."""
    _, ok, _ = putt_stroke_speed(frames, parts=True)
    n = len(frames)
    if n < 2 or frames[-1].timestamp_ms <= frames[0].timestamp_ms:
        return []
    fps = (n - 1) * 1000.0 / (frames[-1].timestamp_ms - frames[0].timestamp_ms)
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2]) if (b - a) >= min_s * fps]


def _pivots(x, tol):
    """Turning points of a noisy 1D signal (zig-zag with hysteresis tol): index 0, every
    extreme the signal then reverses from by more than tol, and the last extreme."""
    n = len(x)
    if n < 3:
        return []
    piv, d, hi, lo, ext = [0], 0, 0, 0, 0
    for i in range(1, n):
        if d == 0:
            hi = i if x[i] > x[hi] else hi
            lo = i if x[i] < x[lo] else lo
            if x[hi] - x[lo] > tol:
                first, ext, d = (lo, hi, 1) if hi > lo else (hi, lo, -1)
                if first > 0:
                    piv.append(first)
        elif d == 1:
            if x[i] > x[ext]:
                ext = i
            elif x[ext] - x[i] > tol:
                piv.append(ext); ext, d = i, -1
        else:
            if x[i] < x[ext]:
                ext = i
            elif x[i] - x[ext] > tol:
                piv.append(ext); ext, d = i, 1
    if d != 0 and ext != piv[-1]:
        piv.append(ext)
    return piv


# Shoulder-to-ankle ÷ shoulder-to-hip for an adult in golf posture (anthropometric
# segment lengths give ~2.7 standing). Only used when the ankles aren't visible.
BODY_PER_TORSO = 2.7


def _body_height(frames, start, end):
    """Median shoulder-midpoint → ankle-midpoint distance over [start, end] (px).
    Scale used by Martin, Clark & Keshtmand (2026) for down-the-line features, so
    values don't depend on how far the camera is. Returns (B, measured_from_ankles)."""
    vals = []
    for f in frames[max(0, start):end + 1]:
        if _ok(f, ["left_shoulder", "right_shoulder", "left_ankle", "right_ankle"], 0.4):
            vals.append(float(np.linalg.norm(_mid(f, "left_shoulder", "right_shoulder")
                                             - _mid(f, "left_ankle", "right_ankle"))))
    if len(vals) >= 3:
        return float(np.median(vals)), True
    torsos = [_torso(f) for f in frames[max(0, start):end + 1]
              if _ok(f, ["left_shoulder", "right_shoulder", "left_hip", "right_hip"])]
    if not torsos:
        return None, False
    return float(np.median(torsos)) * BODY_PER_TORSO, False


def _ear_hip_tilt(f):
    """Forward tilt of the ear→hip line from vertical (degrees), using whichever
    side the camera sees better. Yamamoto et al. (2023) used right ear → right hip
    from a single down-the-line camera."""
    best = None
    for side in ("right", "left"):
        e, h = f"{side}_ear", f"{side}_hip"
        if _ok(f, [e, h], 0.4):
            c = f.keypoints[KP[e], 2] + f.keypoints[KP[h], 2]
            if best is None or c > best[0]:
                best = (c, line_angle_from_vertical(kp(f, h), kp(f, e)))
    return None if best is None else float(best[1])


def detect_view(frames, addr_idx, window=15):
    """Return (view, shoulder_ratio, confidence 0–1) from frames around address."""
    ratios = []
    for i in range(max(0, addr_idx - window), min(len(frames), addr_idx + window + 1)):
        f = frames[i]
        if not _ok(f, ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]):
            continue
        width = abs(kp(f, "left_shoulder")[0] - kp(f, "right_shoulder")[0])
        ratios.append(width / _torso(f))
    if not ratios:
        return FACE_ON, None, 0.0
    r = float(np.median(ratios))
    view = FACE_ON if r >= VIEW_RATIO_THRESHOLD else DTL
    conf = float(min(1.0, abs(r - VIEW_RATIO_THRESHOLD) / 0.25))
    return view, round(r, 2), round(conf, 2)


def _crossing_x(points, y_ref):
    """x where a list of (x, y) points first crosses height y_ref (interpolated)."""
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if (y0 - y_ref) * (y1 - y_ref) <= 0 and y0 != y1:
            t = (y_ref - y0) / (y1 - y0)
            return x0 + t * (x1 - x0)
    return None


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------

class GolfAnalyzer(SportAnalyzer):

    @property
    def sport_name(self) -> str:
        return "golf"

    @property
    def phase_names(self) -> list[str]:
        return ["address", "top_of_backswing", "impact", "finish"]

    # ── Phases ──────────────────────────────────────────────────────────────
    # Real videos start with walking in, waggles and practice moves, so phases
    # are anchored on the swing itself (the fastest hand movement) and found
    # relative to it, using time rather than fractions of the clip.
    def detect_phases(self, frames: list[PoseFrame], club: str = None) -> list[Phase]:
        if club == "putter":
            return self._putt_phases(frames)
        n = len(frames)
        fps = self._fps(frames)
        sec = lambda s: max(1, int(round(s * fps)))

        # 1. Anchor: fastest hand movement in the clip (just before or after impact).
        #    The hands bottom out at impact, so the lowest hands from just before the
        #    peak to 0.5 s after it = rough impact (the follow-through rises again).
        speeds = wrist_velocity(frames)
        peak = int(np.argmax(speeds)) if n else 0
        rough_impact = self._lowest_hands(frames, max(0, peak - sec(0.15)), min(n, peak + sec(0.5) + 1))
        if rough_impact is None:
            rough_impact = peak

        # 2. Top: hands highest in the 1.5 s before impact
        top_idx = self._highest_hands(frames, max(0, rough_impact - sec(1.5)), rough_impact + 1)

        # 3. Address: stillest moment 0.3–3 s before the top (the set-up, not
        #    the walk-in at the start of the clip)
        a0, a1 = max(0, top_idx - sec(3.0)), max(1, top_idx - sec(0.3))
        addr_idx = find_stillest_frame(frames, a0, a1) if a1 > a0 else 0

        # 4. Impact: hands return closest to their address position, within 0.6 s of the top
        impact_idx = self._hands_back_at_address(frames, addr_idx, top_idx, min(n, top_idx + sec(0.6)))
        if impact_idx is None:
            impact_idx = find_peak_wrist_speed(frames, top_idx, min(n, top_idx + sec(0.6)))

        # 3b. Address = the last still frame before the club starts back. The stillest
        #     frame can be seconds earlier (checked on 100 GolfDB pro swings: it was a
        #     median 0.9 s before the hand-labelled address; this brings it to ~0.3 s).
        addr_idx = self.find_takeaway(frames, addr_idx, top_idx, tol_frac=0.03)

        # 5. Finish: first moment after impact the hands have slowed to 10% of their
        #    peak speed (the follow-through has stopped). The stillest frame after
        #    impact was ~1 s late against GolfDB's labels; this is within ~0.3 s.
        f0 = min(n - 1, impact_idx + sec(0.25))
        peak_v = float(speeds[top_idx:min(n, impact_idx + sec(0.2)) + 1].max()) if impact_idx >= top_idx else 0.0
        finish_idx = f0
        while finish_idx < n - 1 and speeds[finish_idx] > 0.10 * peak_v:
            finish_idx += 1

        return [
            Phase("address",          addr_idx,   0.85),
            Phase("top_of_backswing", top_idx,    0.80),
            Phase("impact",           impact_idx, 0.75),
            Phase("finish",           finish_idx, 0.70),
        ]

    @staticmethod
    def _fps(frames):
        if len(frames) >= 2 and frames[-1].timestamp_ms > frames[0].timestamp_ms:
            return (len(frames) - 1) * 1000.0 / (frames[-1].timestamp_ms - frames[0].timestamp_ms)
        return 30.0

    # ── Putting stroke phases ──────────────────────────────────────────────
    # No fast downswing: the stroke is a small back-and-through of the hands.
    # Anchor on the fastest hand movement (the forward stroke), find the set-up
    # before it, then read the backstroke end, impact and finish from where the
    # hands are relative to their address position.
    def _putt_phases(self, frames, strikes_ms=None):
        """Backstroke, forward stroke and finish from the hands' side-to-side position.
        Only the part of the clip where the golfer is set up over the ball is used. The
        hands' path is cut into one-way runs at its turning points; the forward stroke is
        the longest run near the fastest settled movement (it covers the backstroke and the
        follow-through, so it is longer than the backstroke before it and than the
        hands drifting back to the ball after it)."""
        n = len(frames)
        fps = self._fps(frames)
        sec = lambda s: max(1, int(round(s * fps)))
        speeds, ok, x = putt_stroke_speed(frames, parts=True)
        if not n or speeds.max() <= 0:
            return self._putt_phases_fallback(frames)
        peak = int(np.argmax(speeds))
        lo, hi = peak, peak                       # the settled stretch around the peak
        while lo > 0 and ok[lo - 1]:
            lo -= 1
        while hi < n - 1 and ok[hi + 1]:
            hi += 1
        seg = x[lo:hi + 1].copy()
        idx = np.arange(len(seg))
        good = ~np.isnan(seg)
        if good.sum() < 6:
            return self._putt_phases_fallback(frames)
        seg = np.interp(idx, idx[good], seg[good])
        seg = np.convolve(np.pad(seg, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        torsos = [_torso(f) for f in frames[lo:hi + 1] if _ok(f, ["left_shoulder", "right_shoulder", "left_hip", "right_hip"])]
        tol = 0.04 * float(np.median(torsos)) if torsos else 8.0
        piv = _pivots(seg, tol)
        if len(piv) < 2:
            return self._putt_phases_fallback(frames)
        amp = lambda j: abs(seg[piv[j + 1]] - seg[piv[j]])
        # a stroke = a clear move away from the set-up (backstroke) followed by a move back
        # through that starting point and past it (forward stroke + follow-through)
        def impact_of(f):                         # hands back through where the backstroke began
            t0, t1 = piv[f], piv[f + 1]
            r = seg[piv[f - 1]] if f >= 1 else seg[max(0, t0 - sec(0.6))]
            sg = np.sign(seg[t0] - r) or 1.0
            return lo + next((i for i in range(t0 + 1, t1 + 1) if (seg[i] - r) * sg <= 0), (t0 + t1) // 2)

        # candidates: a clear backstroke, then a forward stroke back through the starting point.
        # Waggles and practice strokes look like that too. A stroke with the strike click at its
        # impact (when the video has sound) wins; otherwise the biggest forward stroke that
        # starts from a still set-up (hands steady for 0.3 s, not still settling after
        # standing up over the ball).
        cands, calm = [], set()
        for j in range(len(piv) - 2):
            start = seg[piv[j]]
            back = seg[piv[j + 1]] - start
            through = seg[piv[j + 2]] - start
            if amp(j) > 2 * tol and back * through < 0 and abs(through) > tol:
                cands.append(j + 1)
                p0 = piv[j]
                if p0 >= sec(0.3) and np.ptp(seg[p0 - sec(0.3):p0 + 1]) < 3 * tol:
                    calm.add(j + 1)
        heard = [f for f in cands if strikes_ms and
                 min(abs(c - frames[impact_of(f)].timestamp_ms) for c in strikes_ms) <= 350]
        pool = heard or [f for f in cands if f in calm] or cands
        fwd = max(pool, key=amp) if pool else None
        if fwd is None:                           # no clean back-and-through: longest run near the peak
            k = max(0, min(len(piv) - 2, int(np.searchsorted(piv, peak - lo, side="right")) - 1))
            fwd = max((j for j in (k - 1, k, k + 1) if 0 <= j <= len(piv) - 2), key=amp)
        top, fin = lo + piv[fwd], lo + piv[fwd + 1]
        # address = the moment the backstroke starts: the last frame before the top where the
        # hands are still at their starting level (the stillest-frame rule used for full swings
        # lands on noise when the hands barely move)
        if fwd >= 1:
            p0, ref0 = piv[fwd - 1], seg[piv[fwd - 1]]
            near = max(0.15 * abs(seg[top - lo] - ref0), tol / 2)
            addr = lo + max(i for i in range(p0, top - lo) if abs(seg[i] - ref0) <= near) if top - lo > p0 else lo + p0
        else:
            addr = max(lo, top - sec(0.6))
        imp = impact_of(fwd)
        return [Phase("address", addr, 0.8), Phase("top_of_backswing", top, 0.75),
                Phase("impact", imp, 0.7), Phase("finish", fin, 0.7)]

    def _putt_phases_fallback(self, frames):
        """Never set up over the ball long enough to read a stroke: rough phases from the
        fastest hand movement (low confidence)."""
        n = len(frames)
        sec = lambda s: max(1, int(round(s * self._fps(frames))))
        speeds = wrist_velocity(frames)
        peak = int(np.argmax(speeds)) if n else 0
        a0, a1 = max(0, peak - sec(3.0)), max(1, peak - sec(0.4))
        addr = find_stillest_frame(frames, a0, a1) if a1 > a0 else 0
        return [Phase("address", addr, 0.4), Phase("top_of_backswing", max(addr, peak - sec(0.3)), 0.3),
                Phase("impact", peak, 0.3), Phase("finish", min(n - 1, peak + sec(0.5)), 0.3)]

    def _putt_metrics(self, frames, phases, ref, goal, view):
        metrics = []
        add = lambda m: m is not None and metrics.append(m)
        rng = lambda key: ref.get(key, {"range": [-1e9, 1e9]})["range"]
        ph = {p.name: p.frame_idx for p in phases}
        addr_i, top_i, imp_i, fin_i = (ph.get(k) for k in ("address", "top_of_backswing", "impact", "finish"))
        addr = self._nearest_kp_frame(frames, addr_i)
        if addr is None or top_i is None or imp_i is None:
            return metrics
        torso = _torso(addr)
        fps = self._fps(frames)
        take_i = addr_i      # the putt phase finder puts address at the start of the backstroke
        win = range(take_i, min(len(frames), imp_i + max(1, int(0.25 * fps)) + 1))

        # Tempo: backstroke time ÷ forward-stroke time
        back_ms = frames[top_i].timestamp_ms - frames[take_i].timestamp_ms
        fwd_ms = frames[imp_i].timestamp_ms - frames[top_i].timestamp_ms
        if back_ms > 0 and fwd_ms > 0:
            t = back_ms / fwd_ms
            add(self._metric(ref, "tempo_putt", goal, "", label=METRIC_LABELS["tempo_putt"],
                value=round(t, 2), unit=":1", higher_is_better=True,
                explanation=(f"Backstroke time ÷ forward-stroke time ({back_ms:.0f} ms : {fwd_ms:.0f} ms). "
                             "A steady rhythm makes distance easier to control. Short strokes need 60 fps or more."),
                fix=self._directional_fix(t, rng("tempo_putt"),
                    "Your backstroke is rushed compared with the forward stroke. Let the putter swing back "
                    "at the same pace it comes through.",
                    "Your forward stroke is quick compared with the backstroke — often a hit or a jab. "
                    "Let the putter swing through, like a pendulum.",
                    "Your putting tempo is in the target range.")))

        # Stroke length: through ÷ back (face-on only: the stroke runs across the frame)
        hands = putt_hand_track(frames)
        hand = lambda i: None if i is None or i >= len(frames) or np.isnan(hands[i][0]) else hands[i]
        w0 = hand(addr_i)
        if view == FACE_ON and w0 is not None and fin_i is not None:
            wt, wf = hand(top_i), hand(fin_i)
            if wt is not None and wf is not None and abs(wt[0] - w0[0]) > 0.02 * torso:
                ratio = abs(wf[0] - w0[0]) / abs(wt[0] - w0[0])
                add(self._metric(ref, "stroke_ratio", goal, FACE_ON, label=METRIC_LABELS["stroke_ratio"],
                    value=round(ratio, 2), unit="×", higher_is_better=True,
                    explanation="How far the hands travel through the ball compared with the backstroke. "
                                "A through-stroke at least as long as the backstroke means you're accelerating, "
                                "not decelerating, through the ball.",
                    fix=self._directional_fix(ratio, rng("stroke_ratio"),
                        "Your through-stroke is shorter than your backstroke — a sign of decelerating. "
                        "Take a shorter backstroke and swing through to a held finish.",
                        "Your through-stroke is much longer than the backstroke — the backstroke may be "
                        "too short, forcing a push. Match the two more closely.",
                        "Your stroke lengths are balanced.")))

        def max_move(pt):
            base = pt(addr)
            if base is None:
                return None
            vals = [float(np.linalg.norm(pt(frames[i]) - base)) for i in win if pt(frames[i]) is not None]
            if len(vals) >= 5:     # keypoints jitter a few pixels; a 5-frame median keeps one bad frame out
                vals = [float(np.median(vals[max(0, j - 2):j + 3])) for j in range(len(vals))]
            return max(vals) / torso * 100 if vals else None

        nose = lambda f: kp(f, "nose")[:2] if _ok(f, ["nose"]) else None
        hips = lambda f: _mid(f, "left_hip", "right_hip") if _ok(f, ["left_hip", "right_hip"]) else None
        head = max_move(nose)
        if head is not None:
            add(self._metric(ref, "head_movement", goal, "", label=METRIC_LABELS["head_movement"],
                value=round(head, 1), unit="% torso", higher_is_better=False,
                explanation="Largest head movement from address until just after impact, as a % of torso "
                            "length. In putting the head should barely move: movement turns the shoulders "
                            "and pulls the start line offline.",
                fix=self._directional_fix(head, rng("head_movement"), "Very still head — keep it.",
                    "Your head moves during the stroke. Keep your eyes on the spot where the ball was until "
                    "you hear it drop or count to two.", "Your head stays still through the stroke.")))
        sway = max_move(hips)
        if sway is not None:
            add(self._metric(ref, "hip_sway", goal, "", label=METRIC_LABELS["hip_sway"],
                value=round(sway, 1), unit="% torso", higher_is_better=False,
                explanation="Largest movement of the hips during the stroke. A putting stroke comes from "
                            "the shoulders; a moving lower body changes where the putter meets the ball.",
                fix=self._directional_fix(sway, rng("hip_sway"), "Rock-solid lower body.",
                    "Your lower body moves during the stroke. Widen your stance slightly and feel your "
                    "weight settled through both feet.", "Your lower body stays quiet.")))

        # Arm triangle: shoulders-to-hands distance should hold its length (no elbow or wrist break)
        sm = lambda f: _mid(f, "left_shoulder", "right_shoulder") if _ok(f, ["left_shoulder", "right_shoulder"]) else None
        d0 = (float(np.linalg.norm(w0 - sm(addr))) if (w0 is not None and sm(addr) is not None) else None)
        if d0:
            ch = [abs(float(np.linalg.norm(_wrists(frames[i]) - sm(frames[i]))) - d0) / d0 * 100
                  for i in range(take_i, imp_i + 1) if _wrists(frames[i]) is not None and sm(frames[i]) is not None]
            if ch:
                tri = max(ch)
                add(self._metric(ref, "arm_triangle", goal, "", label=METRIC_LABELS["arm_triangle"],
                    value=round(tri, 1), unit="% change", higher_is_better=False,
                    explanation="How much the distance from your shoulders to your hands changes during the "
                                "stroke. It should hold steady: a change means the elbows or wrists are "
                                "bending and adding their own motion.",
                    fix=self._directional_fix(tri, rng("arm_triangle"), "Very stable arm triangle.",
                        "Your arms change shape during the stroke. Rock the shoulders and let the arms and "
                        "putter move as one piece.", "Your arms and shoulders move as one unit.")))
        return metrics

    @staticmethod
    def find_takeaway(frames, addr_idx, top_idx=None, tol_frac=0.05):
        """
        Start of the backswing: walking back from the top, the last frame where the
        hands are still within 5% of torso length of their address position.
        (Scanning backwards ignores waggles before the swing.)
        """
        if top_idx is None:
            top_idx = GolfAnalyzer._highest_hands(frames, addr_idx, len(frames))
        a = frames[addr_idx] if addr_idx < len(frames) else None
        w0 = _wrists(a) if a is not None else None
        if w0 is None or not _ok(a, ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]):
            return addr_idx
        tol = tol_frac * _torso(a)
        for i in range(top_idx, addr_idx, -1):
            w = _wrists(frames[i])
            if w is not None and float(np.linalg.norm(w - w0)) <= tol:
                return i
        return addr_idx

    @staticmethod
    def _hands_back_at_address(frames, addr_idx, start, end):
        w0 = _wrists(frames[addr_idx]) if addr_idx < len(frames) else None
        if w0 is None:
            return None
        best, best_d = None, np.inf
        for i in range(start + 1, min(end, len(frames))):
            w = _wrists(frames[i])
            if w is not None:
                d = float(np.linalg.norm(w - w0))
                if d < best_d:
                    best, best_d = i, d
        return best

    @staticmethod
    def _lowest_hands(frames, start, end):
        best, best_y = None, -np.inf
        for i in range(start, min(end, len(frames))):
            w = _wrists(frames[i])
            if w is not None and w[1] > best_y:
                best, best_y = i, w[1]
        return best

    @staticmethod
    def _highest_hands(frames, start, end):
        best, best_y = start, np.inf
        for i in range(start, min(end, len(frames))):
            w = _wrists(frames[i])
            if w is not None and w[1] < best_y:
                best, best_y = i, w[1]
        return best

    @staticmethod
    def _nearest_kp_frame(frames: list[PoseFrame], center: int, window: int = 30) -> PoseFrame | None:
        """
        Return the frame nearest to `center` (within ±window) that has valid
        keypoints.  Guards against phase detection landing on a frame where
        YOLOv8 found no pose, which would silently drop dependent metrics.
        """
        for delta in range(window + 1):
            for idx in (center - delta, center + delta):
                if 0 <= idx < len(frames) and frames[idx].keypoints is not None:
                    return frames[idx]
        return None

    # ── Reference data ──────────────────────────────────────────────────────
    def load_reference(self, goal: str = None, club: str = None) -> dict:
        """golf.json as the base, the club file's metrics layered on top."""
        ref = copy.deepcopy(super().load_reference(goal))
        ref["_club_file"] = None
        if club:
            path = pathlib.Path(__file__).parent.parent.parent / "data" / "pro_refs" / f"golf_{club}.json"
            if path.exists():
                club_ref = json.loads(path.read_text())
                for key, fields in club_ref.get("metrics", {}).items():
                    ref[key] = {**ref.get(key, {}), **fields}
                ref["_coaching_cues"] = club_ref.get("coaching_cues", {})
                ref["_club_file"] = path.name
        return ref

    # ── Error bars: timing sensitivity ──────────────────────────────────────
    # Median error of each swing position against GolfDB's hand labels (calibration run 1,
    # 100 pro swings, AUDIT.md). Finish isn't used by full-swing metrics but is shifted too.
    PHASE_ERR_MS = {"address": 290, "top_of_backswing": 83, "impact": 37, "finish": 290}

    def timing_uncertainty(self, frames, phases, metrics, kwargs):
        """Set m.uncertainty = the largest change in each metric when one swing position is moved
        its typical detection error early or late. This is timing sensitivity only: keypoint
        noise and 2D camera effects come on top. Putts: their timing isn't validated yet, so none."""
        if kwargs.get("club") == "putter" or not metrics:
            return
        fps = self._fps(frames)
        base = {m.key: float(m.value) for m in metrics}
        worst = {k: 0.0 for k in base}
        n = len(frames)
        for i, p in enumerate(phases):
            err = self.PHASE_ERR_MS.get(p.name)
            if not err:
                continue
            d = max(1, int(round(err * fps / 1000)))
            for sgn in (-1, 1):
                j = min(n - 1, max(0, p.frame_idx + sgn * d))
                moved = list(phases)
                moved[i] = Phase(p.name, j, p.confidence)
                idx = [q.frame_idx for q in moved]
                if idx != sorted(idx):
                    continue          # the shift would put positions out of order
                for m in self.compute_metrics(frames, moved, **kwargs):
                    if m.key in base:
                        worst[m.key] = max(worst[m.key], abs(float(m.value) - base[m.key]))
        for m in metrics:
            m.uncertainty = round(worst[m.key], 2)

    # ── Context: resolve the camera view ────────────────────────────────────
    def prepare_context(self, frames, phases, ctx):
        ctx = dict(ctx)
        addr = next((p.frame_idx for p in phases if p.name == "address"), 0)
        detected, ratio, conf = detect_view(frames, addr)
        chosen = ctx.get("view")
        if chosen in (FACE_ON, DTL):
            ctx["view_source"] = "selected"
        else:
            chosen = detected
            ctx["view_source"] = "auto-detected"
        ctx.update(view=chosen, view_detected=detected, view_ratio=ratio, view_confidence=conf)
        return ctx

    def report_extras(self, frames, phases, metrics, ctx):
        ref = self.load_reference(ctx.get("goal"), ctx.get("club"))
        view = ctx.get("view")
        kind = "putter" if ctx.get("club") == "putter" else "full"
        other = DTL if view == FACE_ON else FACE_ON
        got = {m.key for m in metrics}
        exp = EXPECTED[kind]
        unavailable = (
            [{"key": k, "label": METRIC_LABELS[k], "reason": "Couldn't measure reliably on this swing"}
             for k in exp[view] + exp["any"] if k not in got] +
            [{"key": k, "label": METRIC_LABELS[k], "reason": f"Needs a {VIEW_LABELS[other].lower()} video"}
             for k in exp[other] if k not in got])
        notes = []
        if kind == "putter":
            if view == DTL:
                notes.append("Stroke length needs a face-on video (camera facing your chest).")
        elif view == FACE_ON:
            notes.append("Heads-up: the face-on turn measurements (shoulder/hip turn, X-factor, arc) "
                         "are still being calibrated for phone video, so they count only a little and "
                         "this score leans on few numbers. A down-the-line video gives a fuller read.")
            notes.append("Spine tilt, knee flex, posture held, posture stability, early extension and "
                         "transition hand path need a down-the-line video (camera behind you, looking at the target).")
            if not any(m.key == "shoulder_turn_top" for m in metrics):
                notes.append("Shoulder and hip turn couldn't be measured: the body wasn't square "
                             "to the camera at address.")
        else:
            notes.append("Shoulder and hip turn, X-factor, X-factor stretch and shoulder arc need a "
                         "face-on video (camera facing your chest).")
        if (ctx.get("view_source") == "selected" and ctx.get("view_detected") != view
                and (ctx.get("view_confidence") or 0) >= 0.5):
            notes.insert(0, f"This video looks like a {VIEW_LABELS[ctx['view_detected']].lower()} "
                            f"angle, but {VIEW_LABELS[view].lower()} was selected — some numbers may be off.")
        return {
            "view": view,
            "view_source": ctx.get("view_source"),
            "view_detected": ctx.get("view_detected"),
            "view_confidence": ctx.get("view_confidence"),
            "view_notes": notes,
            "goal_cues": (ref.get("_coaching_cues") or {}).get(ctx.get("goal") or "full", []),
            "reference_file": ref.get("_club_file") or "golf.json",
            "unavailable": unavailable,
        }

    # ── Metrics ─────────────────────────────────────────────────────────────
    def _metric(self, ref, key, goal, view_needed, range_view=None, **kw) -> Metric | None:
        r = ref.get(key)
        if not r:
            return None
        lo, hi = r["range"]
        avg = r["avg"]
        # Some metrics read differently from each camera angle (e.g. the nose moves
        # sideways in face-on video when the head simply rotates).
        by_view = (r.get("range_by_view") or {}).get(range_view or view_needed)
        if by_view:
            lo, hi = by_view["range"]
            avg = by_view.get("avg", avg)
        dist = ((r.get("pro_dist_by_view") or {}).get(range_view or view_needed) if r.get("pro_dist_by_view") else None) \
            or r.get("pro_dist")
        m = Metric(
            key=key,
            pro_avg=avg,
            pro_range=(lo, hi),
            provisional=r.get("verified", True) is False,
            priority=(r.get("goal_priority") or {}).get(goal or "full", "medium"),
            view=view_needed,
            **kw,
        )
        m.shape = r.get("shape") or "style"
        m.pro_dist = {k: v for k, v in dist.items() if k.startswith("p") or k == "n"} if dist else None
        return m

    @staticmethod
    def _turn_series(frames, addr_i, a, b, window=5):
        """Per-frame turn (degrees, 0–180) of the a→b segment, from its signed width
        relative to address. None where either point is missing."""
        widths = []
        for i in range(max(0, addr_i - window), min(len(frames), addr_i + window + 1)):
            f = frames[i]
            if _ok(f, [a, b]):
                widths.append(kp(f, a)[0] - kp(f, b)[0])
        if not widths:
            return None
        w0 = float(np.median(widths))
        if abs(w0) < 10:          # side-on at address: can't use foreshortening
            return None
        raw = []
        for f in frames:
            if _ok(f, [a, b]):
                raw.append(float(np.clip((kp(f, a)[0] - kp(f, b)[0]) / w0, -1, 1)))
            else:
                raw.append(None)
        # 3-frame median smooths single-frame keypoint jitter
        out = []
        for i in range(len(raw)):
            vals = [v for v in raw[max(0, i - 1):i + 2] if v is not None]
            out.append(float(np.degrees(np.arccos(np.median(vals)))) if vals and raw[i] is not None else None)
        return out

    @staticmethod
    def _at(series, i):
        if series is None or i is None or i < 0 or i >= len(series):
            return None
        return series[i]

    @staticmethod
    def _directional_fix(value, rng, low, high, ok):
        if value < rng[0]:
            return low
        if value > rng[1]:
            return high
        return ok

    def compute_metrics(self, frames: list[PoseFrame], phases: list[Phase],
                        goal: str = None, club: str = None, view: str = None) -> list[Metric]:
        ref = self.load_reference(goal, club)
        view = view or FACE_ON
        if club == "putter":
            return self._putt_metrics(frames, phases, ref, goal, view)
        metrics: list[Metric] = []

        def add(m):
            if m is not None:
                metrics.append(m)

        def rng(key):
            return ref.get(key, {"range": [-1e9, 1e9]})["range"]

        phase_idx = {p.name: p.frame_idx for p in phases if p.frame_idx < len(frames)}
        addr_i = phase_idx.get("address", 0)
        top_i = phase_idx.get("top_of_backswing")
        imp_i = phase_idx.get("impact")
        addr = self._nearest_kp_frame(frames, addr_i)
        imp = self._nearest_kp_frame(frames, imp_i) if imp_i is not None else None

        # ════════════════ DOWN-THE-LINE METRICS ════════════════
        if view == DTL and addr is not None:
            # 1. Spine Tilt at Address
            spine_addr = line_angle_from_vertical(_mid(addr, "left_hip", "right_hip"),
                                                  _mid(addr, "left_shoulder", "right_shoulder"))
            add(self._metric(
                ref, "spine_tilt_address", goal, DTL,
                label="Spine Tilt (Address)", value=round(spine_addr, 1), unit="degrees",
                higher_is_better=True,
                explanation=("Forward lean from the hips at address sets your swing plane. Tour "
                             "pros measured the same way average about 26° with a driver, 30° with "
                             "a fairway wood and 33° with an iron — longer clubs stand you taller."),
                fix=self._directional_fix(
                    spine_addr, rng("spine_tilt_address"),
                    "You're standing too upright. Push hips back and tilt your chest toward "
                    "the ball until you feel tension in your hamstrings.",
                    "You're bent over too far. Stand a little taller so your arms hang "
                    "straight down from your shoulders.",
                    "Your address posture is in the target range.")))

            # 2. Knee Flex at Address (average of both legs that are visible)
            flexes = []
            for side in ("left", "right"):
                if _ok(addr, [f"{side}_hip", f"{side}_knee", f"{side}_ankle"]):
                    flexes.append(180.0 - angle_2d(kp(addr, f"{side}_hip"),
                                                   kp(addr, f"{side}_knee"),
                                                   kp(addr, f"{side}_ankle")))
            if flexes:
                flex = float(np.mean(flexes))
                add(self._metric(
                    ref, "knee_flex_address", goal, DTL,
                    label="Knee Flex (Address)", value=round(flex, 1),
                    unit="degrees", higher_is_better=True,
                    explanation=("Knee flexion at address enables hip hinge and athletic posture. "
                                 "Too straight reduces ground force; too bent restricts rotation."),
                    fix=self._directional_fix(
                        flex, rng("knee_flex_address"),
                        "Your legs are too straight. Soften the knees until you feel slight "
                        "pressure in the quads — imagine sitting back onto a tall stool.",
                        "Your knees are too bent, which restricts your turn. Stand a little taller.",
                        "Your knee flex is in the target range.")))

            # Direction toward the ball: hands sit in front of the hips at address
            w_addr = _wrists(addr)
            hip_addr = _mid(addr, "left_hip", "right_hip")
            to_ball = 1.0
            if w_addr is not None and abs(w_addr[0] - hip_addr[0]) > 1:
                to_ball = float(np.sign(w_addr[0] - hip_addr[0]))
            torso = _torso(addr)

            if imp is not None:
                # 3. Posture held, address → impact
                spine_imp = line_angle_from_vertical(_mid(imp, "left_hip", "right_hip"),
                                                     _mid(imp, "left_shoulder", "right_shoulder"))
                change = spine_imp - spine_addr
                add(self._metric(
                    ref, "posture_retention", goal, DTL,
                    label="Posture Held (Address → Impact)", value=round(change, 1),
                    unit="°", higher_is_better=True,
                    explanation=("Change in forward spine tilt between address and impact "
                                 "(− = standing up). Losing posture moves the low point of the "
                                 "swing and the hands, a common cause of thin and pushed shots."),
                    fix=self._directional_fix(
                        change, rng("posture_retention"),
                        "You're standing up through impact. Keep your chest over the ball "
                        "and feel your backside stay on an imaginary wall behind you.",
                        "You're bending further forward at impact than at address — "
                        "check that you're not diving toward the ball.",
                        "You keep your posture well through impact.")))

            # 3b. Posture stability: how much the ear–hip tilt wobbles address → impact.
            # Yamamoto et al. 2023 (27 golfers, single DTL camera, 7-iron): the mean
            # tilt did NOT relate to skill, but its within-swing SD did (r = 0.60 with
            # average score, 0.45 with smash factor).
            if imp_i is not None and imp_i > addr_i:
                tilts = [t for f in frames[addr_i:imp_i + 1] if (t := _ear_hip_tilt(f)) is not None]
                if len(tilts) >= max(6, 0.6 * (imp_i - addr_i + 1)):
                    sd = float(np.std(tilts))
                    add(self._metric(
                        ref, "posture_stability", goal, DTL,
                        label="Posture Stability (Tilt Wobble)", value=round(sd, 1),
                        unit="degrees", higher_is_better=False,
                        explanation=("How much your forward tilt (ear to hip) wobbles between "
                                     "address and impact, as a standard deviation. In a 2D video "
                                     "study, better players kept this steadier — the amount of "
                                     f"tilt itself didn't matter (Yamamoto et al. 2023). Your "
                                     f"average tilt: {np.mean(tilts):.0f}° from vertical."),
                        fix=self._directional_fix(
                            sd, rng("posture_stability"),
                            "Your posture stays very steady.",
                            "Your upper body bobs up and down during the swing. Keep the same "
                            "chest-over-ball angle from setup to impact — feel your head stay "
                            "level as you turn.",
                            "Your posture stays steady through the swing.")))

            if imp is not None:
                # 4. Early extension: hips moving toward the ball by impact, scaled by
                # body height B (median shoulder→ankle). Martin, Clark & Keshtmand 2026
                # (preprint): hip shift alone separated early-extension swings with
                # AUC 0.91 — median 3.3% B toward the ball vs 0.3% B in clean swings.
                hip_conf_ok = _ok(addr, ["left_hip", "right_hip"], 0.5) and _ok(imp, ["left_hip", "right_hip"], 0.5)
                B, from_ankles = _body_height(frames, addr_i, imp_i)
                if hip_conf_ok and B:
                    # median of the frames around impact: one jittery frame shouldn't decide it
                    xs = [_mid(f, "left_hip", "right_hip")[0] for f in frames[max(0, imp_i - 1):imp_i + 2]
                          if _ok(f, ["left_hip", "right_hip"], 0.5)]
                    hip_x = float(np.median(xs)) if xs else _mid(imp, "left_hip", "right_hip")[0]
                    ee = float((hip_x - hip_addr[0]) * to_ball / B * 100)
                else:
                    ee = None
            if imp is not None and ee is not None:
                scale_note = "" if from_ankles else " (ankles not visible, so body height was estimated from your torso)"
                add(self._metric(
                    ref, "early_extension", goal, DTL,
                    label="Early Extension (Hips → Ball)", value=round(ee, 1),
                    unit="% body height", higher_is_better=False,
                    explanation=("How far your hips move toward the ball between address and "
                                 "impact, as a % of shoulder-to-ankle height (+ = toward the ball)"
                                 + scale_note + ". In a 2D phone-video study, swings a coach "
                                 "flagged for early extension moved about 3% toward the ball; "
                                 "clean swings barely moved (Martin et al. 2026, preprint). Hips "
                                 "thrusting forward crowds the arms and leads to blocks, hooks "
                                 "and inconsistent contact."),
                    fix=self._directional_fix(
                        ee, rng("early_extension"),
                        "Your hips move well away from the ball — fine if you stay balanced; "
                        "check you're not falling back.",
                        "Your hips thrust toward the ball in the downswing (early extension). "
                        "Drill: set a chair against your backside at address and keep "
                        "touching it through impact.",
                        "Your hips hold their depth well through impact.")))

            # 5. Hand path in transition (over-the-top proxy)
            if top_i is not None and imp_i is not None and w_addr is not None:
                take_i = self.find_takeaway(frames, addr_i, top_i)
                back = [tuple(w) for f in frames[take_i:top_i + 1] if (w := _wrists(f)) is not None]
                down = [tuple(w) for f in frames[top_i:imp_i + 1] if (w := _wrists(f)) is not None]
                w_top = _wrists(frames[top_i])
                if len(back) >= 3 and len(down) >= 3 and w_top is not None:
                    y_ref = w_top[1] + 0.5 * (w_addr[1] - w_top[1])   # halfway down
                    x_back = _crossing_x(back[::-1], y_ref)          # last crossing before top
                    x_down = _crossing_x(down, y_ref)
                    if x_back is not None and x_down is not None:
                        th = float((x_down - x_back) * to_ball / torso * 100)
                        add(self._metric(
                            ref, "transition_hand_path", goal, DTL,
                            label="Hand Path in Transition", value=round(th, 1),
                            unit="% torso", higher_is_better=False,
                            explanation=("Where your hands are halfway down, compared with where "
                                         "they were at the same height going back (+ = further "
                                         "toward the ball). Hands moving out at the start of the "
                                         "downswing ('over the top') is the classic cause of an "
                                         "out-to-in path — the most common source of a slice. "
                                         "This tracks the hands, not the clubface: from the body "
                                         "alone it's a moderate signal (Martin et al. 2026 "
                                         "preprint, AUC 0.82 with the lead wrist), and some loop "
                                         "is personal style (Yamamoto et al. 2023)."),
                            fix=self._directional_fix(
                                th, rng("transition_hand_path"),
                                "Your hands drop well inside the backswing path — good for a "
                                "draw, but too far can cause pushes and hooks.",
                                "Your hands move out toward the ball at the start of the downswing "
                                "('over the top'). Start down by letting the trail elbow drop "
                                "toward your hip before the shoulders turn.",
                                "Your hands shallow into the downswing on a good path.")))

        # ════════════════ FACE-ON METRICS ════════════════
        # Rotation from foreshortening: facing the camera at address, a body
        # segment of width W shows width W·cos(θ) after turning θ. The SIGNED
        # width (left minus right) goes negative once it turns past 90°, so
        # arccos covers 0–180°. Checked on a real face-on driver swing: the
        # shoulders' signed width crossed zero in the follow-through as expected.
        if view == FACE_ON:
            sh_turn = self._turn_series(frames, addr_i, "left_shoulder", "right_shoulder")
            hip_turn = self._turn_series(frames, addr_i, "left_hip", "right_hip")
            fin_i = phase_idx.get("finish", len(frames) - 1)
            note2d = (" Estimated from how narrow the shoulders and hips look as they turn "
                      "(2D video). Lab studies with 3D markers report much bigger angles; the target "
                      "here is what tour pros measure with this same 2D method (GolfDB clips), and it "
                      "counts only a little toward your score until we confirm it on sharper footage.")

            if sh_turn is not None and top_i is not None:
                s_top = self._at(sh_turn, top_i)
                h_top = self._at(hip_turn, top_i) if hip_turn is not None else None
                if s_top is not None:
                    add(self._metric(
                        ref, "shoulder_turn_top", goal, FACE_ON,
                        label="Shoulder Turn (Top)", value=round(s_top, 1), unit="degrees",
                        higher_is_better=True,
                        explanation="How far your shoulders have turned away from the target at the top." + note2d,
                        fix=self._directional_fix(
                            s_top, rng("shoulder_turn_top"),
                            "Your shoulders stop turning early. Feel your back face the target at the top.",
                            "Your shoulders turn past the target range for this club; a shorter turn "
                            "is easier to repeat.",
                            "Your shoulder turn at the top is in the target range.")))
                if h_top is not None:
                    add(self._metric(
                        ref, "hip_turn_top", goal, FACE_ON,
                        label="Hip Turn (Top)", value=round(h_top, 1), unit="degrees",
                        higher_is_better=False,
                        explanation="How far your hips have turned at the top. Some turn is needed; "
                                    "too much lets the coil leak out." + note2d,
                        fix=self._directional_fix(
                            h_top, rng("hip_turn_top"),
                            "Your hips barely turn. Let the trail hip turn back so the backswing "
                            "isn't all arms.",
                            "Your hips turn a lot in the backswing, which shrinks your coil. Feel the "
                            "trail knee keep its flex and resist the turn.",
                            "Your hip turn is in the target range.")))
                if s_top is not None and h_top is not None:
                    # X-factor: largest shoulder-minus-hip gap from the top into the start
                    # of the downswing (the gap often grows as the hips start first).
                    win = range(top_i, min(len(frames), top_i + max(1, (imp_i - top_i) // 2) + 1)) if imp_i else [top_i]
                    gaps = [self._at(sh_turn, i) - self._at(hip_turn, i) for i in win
                            if self._at(sh_turn, i) is not None and self._at(hip_turn, i) is not None]
                    xf = max(gaps) if gaps else s_top - h_top
                    m = self._metric(
                        ref, "x_factor", goal, FACE_ON,
                        label="X-Factor (Shoulders vs Hips)", value=round(xf, 1), unit="degrees",
                        higher_is_better=True,
                        explanation=("How much further your shoulders turn than your hips, at the top and "
                                     "into the start of the downswing (McLean 1992). This coil stores "
                                     "energy for clubhead speed." + note2d),
                        fix=self._directional_fix(
                            xf, rng("x_factor"),
                            "Not much coil: your hips turn almost as far as your shoulders. Keep "
                            "the lower body quieter while the shoulders keep turning.",
                            "Very large separation — make sure the hips still turn and you're not "
                            "straining your lower back.",
                            "Good coil between shoulders and hips."))
                    if m:
                        m.provisional = True
                        add(m)

                    # X-factor stretch: how much the gap grows from the top into the
                    # downswing, as % of the gap at the top. Cheetham et al.: 19% in
                    # skilled vs 13% in less-skilled players, while the gap AT the top
                    # didn't differ. Meister 2011 / Myers 2008 also found the peak (in
                    # early downswing), not the top value, tracks speed.
                    xf_top = s_top - h_top
                    if gaps and xf_top >= 20:      # a small gap at the top makes % meaningless (2° noise = 10%+)
                        stretch = (xf - xf_top) / xf_top * 100
                        m = self._metric(
                            ref, "x_factor_stretch", goal, FACE_ON,
                            label="X-Factor Stretch (Top → Downswing)", value=round(stretch, 1),
                            unit="%", higher_is_better=True,
                            explanation=(f"How much your shoulder–hip gap grows as the downswing starts "
                                         f"({xf_top:.0f}° at the top → {xf:.0f}° at its widest). The "
                                         "hips should start turning toward the target while the "
                                         "shoulders are still finishing the backswing. Skilled players "
                                         "stretched it ~19%, less-skilled ~13% (Cheetham et al.)." + note2d),
                            fix=self._directional_fix(
                                stretch, rng("x_factor_stretch"),
                                "Your shoulders and hips start down together, so the coil doesn't "
                                "stretch. Start the downswing with a bump and turn of the lead hip "
                                "while your back still faces the target.",
                                "Big stretch — make sure the arms catch up and you're not stuck behind.",
                                "Your hips lead the downswing and stretch the coil well."))
                        if m:
                            m.provisional = True
                            add(m)

            # Shoulder arc: furthest turn back + furthest turn through to the finish
            if sh_turn is not None and top_i is not None and imp_i is not None:
                back = [self._at(sh_turn, i) for i in range(addr_i, top_i + 1)]
                thru = [self._at(sh_turn, i) for i in range(imp_i, min(len(frames), fin_i + 1))]
                back = [v for v in back if v is not None]
                thru = [v for v in thru if v is not None]
                if back and thru:
                    arc = max(back) + max(thru)
                    m = self._metric(
                        ref, "shoulder_arc", goal, FACE_ON,
                        label="Shoulder Rotation Arc", value=round(arc, 1), unit="degrees",
                        higher_is_better=True,
                        explanation=("Total shoulder rotation: the furthest turn back plus the furthest "
                                     "turn through to the finish." + note2d),
                        fix=self._directional_fix(
                            arc, rng("shoulder_arc"),
                            "Your turn is short — back, through or both. Think 'lead shoulder under "
                            "chin' at the top and 'chest to the target' at the finish.",
                            "Your shoulder turn is longer than the target for this club — for "
                            "control, shorten the backswing slightly.",
                            "Your shoulder turn is in the target range."))
                    if m:
                        m.provisional = True
                        add(m)

        # ════════════════ EITHER VIEW ════════════════
        # 8. Head movement, address → impact
        if addr is not None and imp is not None and _ok(addr, ["nose"]) and _ok(imp, ["nose"]):
            d = kp(imp, "nose")[:2] - kp(addr, "nose")[:2]
            move = float(np.linalg.norm(d)) / _torso(addr) * 100
            # Say which way it went — dipping and swaying need different fixes
            if abs(d[1]) >= abs(d[0]):
                way = ("Your head drops toward the ball by impact. Keep your chest height "
                       "through the downswing — feel tall through the ball." if d[1] > 0 else
                       "Your head rises by impact, which usually means you're standing up "
                       "out of the shot. Keep your chest over the ball.")
            else:
                way = ("Your head sways sideways between address and impact. Turn around your "
                       "spine instead of sliding — keep your head inside a circle drawn around "
                       "it at address.")
            add(self._metric(
                ref, "head_movement", goal, "", range_view=view,
                label="Head Movement (Address → Impact)", value=round(move, 1),
                unit="% torso", higher_is_better=False,
                explanation=("How far your head travels between address and impact, as a % of "
                             "torso length. Some movement is normal; a lot makes the low point "
                             "of the swing hard to repeat."),
                fix=self._directional_fix(
                    move, rng("head_movement"),
                    "Your head stays very still.",
                    way,
                    "Your head stays nicely stable.")))

        # 9. Tempo: backswing time ÷ downswing time
        if top_i is not None and imp_i is not None and imp_i > top_i:
            take_i = self.find_takeaway(frames, addr_i, top_i)
            back_ms = frames[top_i].timestamp_ms - frames[take_i].timestamp_ms
            down_ms = frames[imp_i].timestamp_ms - frames[top_i].timestamp_ms
            # A downswing outside 0.12–0.8 s means the phases were found in the wrong
            # place (e.g. a replay in the clip); a ratio from that would be noise.
            if back_ms > 0 and 120 <= down_ms <= 800 and 1.0 <= back_ms / down_ms <= 8.0:
                tempo = back_ms / down_ms
                low_fps = self._fps(frames) < 59
                m_tempo = self._metric(
                    ref, "tempo_ratio", goal, "",
                    label="Tempo (Back : Down)", value=round(tempo, 2), unit=":1",
                    higher_is_better=True,
                    explanation=(f"Backswing time ÷ downswing time ({back_ms:.0f} ms : "
                                 f"{down_ms:.0f} ms). Tour pros measured 2.5–3.5 (mean ~3) "
                                 "with backswings of ~0.7–0.8 s (Grober & Cholewicki); skilled "
                                 "amateurs in a lab ran ~2.6–2.75 (Sinclair 2014). At 30 fps the "
                                 "downswing is only ~8 frames, so one frame shifts this by ~0.3 — "
                                 "film at 60 fps or more for a precise number."),
                    fix=self._directional_fix(
                        tempo, rng("tempo_ratio"),
                        "Your backswing is quick compared with your downswing. Let the "
                        "takeaway breathe — count 'one-two-three' to the top, 'four' at impact.",
                        "Your backswing is slow compared with your downswing — often a sign of "
                        "decelerating into the ball. Keep accelerating through impact.",
                        "Your tempo is in the tour range."))
                # Checked on 100 GolfDB pro swings at 30 fps: one frame either way at top or
                # impact moves the ratio by ~0.3–0.4, and per-swing tempo was too scattered to
                # trust. Below 60 fps it is shown but barely counts toward the score.
                if m_tempo is not None and low_fps:
                    m_tempo.priority = "low"
                    m_tempo.explanation += (" Filmed under 60 fps, so this counts only a little "
                                            "toward your score.")
                add(m_tempo)

        return metrics


# Register this analyzer
ANALYZER = GolfAnalyzer()
