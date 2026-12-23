"""
core/quality.py
Footage checks run before any analysis, so the app refuses to score a video it
can't read reliably instead of guessing.

A frame is "usable" when YOLO found a person AND the core joints (shoulders,
hips, wrists, ankles) are confidently placed. Checked on real footage: a golf
swing filmed outdoors scored 0.96 core-joint confidence; a video with no person
in it (robot arms, chairs) still produced "detections" in 86% of frames, but
their core-joint confidence was only 0.20 — so detections alone aren't enough.
"""

import numpy as np
from .pose_extractor import KP

CORE_JOINTS = [KP[n] for n in (
    "left_shoulder", "right_shoulder", "left_hip", "right_hip",
    "left_wrist", "right_wrist", "left_ankle", "right_ankle",
)]

MIN_CORE_CONF = 0.5        # per-frame mean confidence of the core joints
MIN_USABLE_FRACTION = 0.5  # share of frames that must be usable
MIN_USABLE_FRAMES = 30
SMALL_PERSON = 0.25        # person shorter than 25% of the frame height → warning
LOW_FPS = 50.0


def frame_core_conf(f) -> float:
    if f.keypoints is None:
        return 0.0
    return float(f.keypoints[CORE_JOINTS, 2].mean())


def assess_quality(frames, frame_height: int = None, fps: float = None) -> dict:
    """
    Returns {"ok", "level", "reasons", "warnings", "usable_fraction", "core_conf",
    "person_height"}. "ok" False means the video should not be scored.
    """
    n = len(frames)
    confs = [frame_core_conf(f) for f in frames]
    usable = [c >= MIN_CORE_CONF for c in confs]
    n_usable = int(sum(usable))
    frac = n_usable / n if n else 0.0
    core_conf = float(np.mean([c for c, u in zip(confs, usable) if u])) if n_usable else 0.0

    heights = [(f.bbox[3] - f.bbox[1]) / frame_height
               for f, u in zip(frames, usable) if u and f.bbox is not None and frame_height]
    person_h = float(np.median(heights)) if heights else None

    reasons, warnings = [], []
    if n_usable < MIN_USABLE_FRAMES or frac < MIN_USABLE_FRACTION:
        reasons.append(
            f"We could only see a person's body clearly in "
            f"{'under 1%' if frac < 0.01 else f'{frac:.0%}'} of the video. "
            "Make sure your whole body is in frame, the camera is steady, and the lighting is good.")
    if person_h is not None and person_h < SMALL_PERSON:
        warnings.append("You're small in the frame — move the camera closer so your body fills more of it.")
    if fps and fps < LOW_FPS:
        warnings.append(f"Video is {fps:.0f} fps — timing metrics like tempo are only accurate to "
                        f"about ±{1000 / fps:.0f} ms. Slow-motion (120–240 fps) gives sharper results.")

    if reasons:
        level = "poor"
    elif warnings or core_conf < 0.75:
        level = "fair"
    else:
        level = "good"

    return {
        "ok": not reasons,
        "level": level,
        "reasons": reasons,
        "warnings": warnings,
        "usable_fraction": round(frac, 2),
        "core_conf": round(core_conf, 2),
        "person_height": round(person_h, 2) if person_h is not None else None,
    }


def mask_unusable(frames):
    """Drop keypoints on frames the checks consider unreliable, so phase detection
    and metrics ignore them (the frames themselves stay, keeping indices aligned)."""
    for f in frames:
        if f.keypoints is not None and frame_core_conf(f) < MIN_CORE_CONF:
            f.keypoints = None
    return frames
