"""
core/timebase.py
Slow-motion handling.

Phone slow-motion clips are often exported so the FILE says 30 fps while the
camera actually captured 120 or 240 fps (the video plays back slowed down).
Everything we measure in seconds — the 3 s window used to find address, the
backswing and downswing times, the frame-rate warning — is then off by the
slow-down factor. Ratios (tempo) survive; absolute times don't.

Two ways to get the real capture rate:
  1. The user tells us (capture_fps), e.g. "filmed at 240 fps".
  2. We infer it for full golf swings: the downswing (top → impact) takes about
     0.25–0.33 s in skilled and recreational golfers (Sinclair 2014: 0.28–0.31 s;
     Grober & Cholewicki: ~8 frames at 30 fps). We try the usual slow-down
     factors and keep the one that makes the downswing land nearest 0.29 s.
"""

from dataclasses import replace
import math

import numpy as np

FACTORS = (1, 2, 4, 8)            # 30 fps file from 30 / 60 / 120 / 240 fps capture
DOWNSWING_S = 0.29                # typical full-swing downswing
PLAUSIBLE_DOWNSWING = (0.17, 0.55)


def file_fps(frames) -> float:
    """Analysed frames per second of file time. Uses the span of the clip rather than
    the typical gap: iPhone slow-mo is variable-frame-rate (1/240 s gaps with regular
    1/80 s gaps), and a pose stride doubles every gap."""
    ts = [f.timestamp_ms for f in frames]
    if len(ts) < 2:
        return 30.0
    span = (ts[-1] - ts[0]) / 1000.0
    return (len(ts) - 1) / span if span > 0 else 30.0


def rescale(frames, factor: float):
    """Copy of frames with timestamps divided by factor (real time = file time / factor)."""
    if not factor or abs(factor - 1.0) < 1e-6:
        return frames
    return [replace(f, timestamp_ms=f.timestamp_ms / factor) for f in frames]


def _downswing_s(analyzer, frames, club):
    phases = {p.name: p.frame_idx for p in analyzer.detect_phases(frames, club=club)}
    top, imp = phases.get("top_of_backswing"), phases.get("impact")
    if top is None or imp is None or imp <= top:
        return None
    return (frames[imp].timestamp_ms - frames[top].timestamp_ms) / 1000.0


# Peak hand speed in torso-lengths per second of FILE time. On 100 GolfDB pro clips
# (30 fps files) real-time swings measured a median 7.6 (5.2–8.1 IQR-ish) and slowed
# clips 4.4. Above this, a clip is treated as real time even if its downswing looks
# long — the false "slow motion" calls on real-time clips dropped from 9 to 1.
REALTIME_HAND_SPEED = 7.0


def _hand_speed(frames, fps):
    from core.phase_detector import wrist_velocity
    from core.pose_extractor import KP
    torsos = []
    for f in frames:
        if f.keypoints is not None and (f.keypoints[[KP["left_shoulder"], KP["right_shoulder"],
                                                       KP["left_hip"], KP["right_hip"]], 2] >= 0.25).all():
            k = f.keypoints
            sh = (k[KP["left_shoulder"], :2] + k[KP["right_shoulder"], :2]) / 2
            hp = (k[KP["left_hip"], :2] + k[KP["right_hip"], :2]) / 2
            torsos.append(float(np.linalg.norm(sh - hp)))
    if not torsos:
        return None
    v = wrist_velocity(frames)
    return float(np.percentile(v, 99)) / float(np.median(torsos)) * fps


def infer_time_scale(frames, analyzer, sport: str, club: str = None) -> dict:
    """Guess the slow-down factor. Returns {"factor", "inferred", "downswing_s", "reason"}.
    Only full golf swings have a well-known downswing time; everything else returns 1."""
    if sport != "golf" or club == "putter":
        return {"factor": 1, "inferred": False, "downswing_s": None,
                "reason": "no slow-motion check for this swing type"}
    base_fps = file_fps(frames)
    best = None
    # Slowed-down exports are written at normal playback rates (24–60 fps). A file
    # that is already 120/240 fps is real time.
    speed = _hand_speed(frames, base_fps)
    fast = speed is not None and speed > REALTIME_HAND_SPEED
    for f in (FACTORS if base_fps <= 65 and not fast else (1,)):
        if base_fps * f > 1000:            # nothing films faster than ~960 fps on a phone
            break
        try:
            d = _downswing_s(analyzer, rescale(frames, f), club)
        except Exception:                   # noqa: BLE001 — a bad candidate just loses
            d = None
        if d is None:
            continue
        err = abs(math.log(d / DOWNSWING_S))
        if PLAUSIBLE_DOWNSWING[0] <= d <= PLAUSIBLE_DOWNSWING[1] and (best is None or err < best[1]):
            best = (f, err, d)
    if best is None:
        return {"factor": 1, "inferred": False, "downswing_s": None,
                "reason": "couldn't find a plausible downswing at any speed"}
    return {"factor": best[0], "inferred": best[0] != 1, "downswing_s": round(best[2], 3),
            "reason": f"downswing {best[2]:.2f} s at {best[0]}× real time"}


def source_fps(frames) -> float:
    """Frames per second stored in the video file itself (before any pose stride),
    from the original frame numbers and their real timestamps."""
    if len(frames) < 2:
        return 30.0
    span = (frames[-1].timestamp_ms - frames[0].timestamp_ms) / 1000.0
    n = (frames[-1].frame_idx - frames[0].frame_idx) if frames[-1].frame_idx is not None else len(frames) - 1
    return n / span if span > 0 else 30.0


def resolve_time_scale(frames, analyzer, sport, club=None, capture_fps=None) -> dict:
    """User-given capture rate wins (only for files that play slowed down); otherwise
    infer. Adds "file_fps" and "capture_fps"."""
    fps0 = file_fps(frames)
    src = source_fps(frames)
    if src >= 90:
        # The file already holds high-frame-rate footage on a real-time clock (e.g. an
        # original iPhone slo-mo .MOV copied over USB: 240 fps, timestamps in real time).
        # Nothing is slowed down, so a capture rate the user picked must not rescale it.
        out = {"factor": 1, "inferred": False, "downswing_s": None,
               "reason": f"file already stores ~{src:.0f} fps in real time"}
        out["file_fps"] = round(fps0, 2)
        out["capture_fps"] = round(fps0, 1)
        out["source_fps"] = round(src, 1)
        return out
    if capture_fps and capture_fps > fps0 * 1.05:
        out = {"factor": capture_fps / fps0, "inferred": False, "downswing_s": None,
               "reason": f"you said it was filmed at {capture_fps:.0f} fps"}
    else:
        out = infer_time_scale(frames, analyzer, sport, club)
    out["file_fps"] = round(fps0, 2)
    out["capture_fps"] = round(fps0 * out["factor"], 1)
    return out
