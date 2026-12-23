"""
Generic phase detection utilities shared across sports.

The sport module provides a list of phase definitions; this module finds them
in the keypoint sequence using motion cues (velocity, joint angles, stillness).
"""

import numpy as np
from .pose_extractor import PoseFrame, KP, midpoint


def wrist_velocity(frames: list[PoseFrame], window: int = 3) -> np.ndarray:
    """
    Compute per-frame average wrist speed (px/frame) using a rolling window.
    Useful for finding swing start, impact, and finish.
    """
    n = len(frames)
    speeds = np.zeros(n)
    for i in range(window, n - window):
        f_prev = frames[i - window]
        f_next = frames[i + window]
        if f_prev.keypoints is None or f_next.keypoints is None:
            continue
        for wrist in [KP["left_wrist"], KP["right_wrist"]]:
            d = np.linalg.norm(
                f_next.keypoints[wrist, :2] - f_prev.keypoints[wrist, :2]
            )
            speeds[i] += d / (2 * window)
        speeds[i] /= 2
    return speeds


def hip_shoulder_separation(frames: list[PoseFrame]) -> np.ndarray:
    """
    Per-frame hip-shoulder separation angle (degrees).
    Positive = shoulders more rotated than hips (good X-factor).
    """
    angles = np.zeros(len(frames))
    for i, f in enumerate(frames):
        if f.keypoints is None:
            continue
        ls, rs = f.keypoints[KP["left_shoulder"]], f.keypoints[KP["right_shoulder"]]
        lh, rh = f.keypoints[KP["left_hip"]], f.keypoints[KP["right_hip"]]

        sh_angle = np.degrees(np.arctan2(rs[1] - ls[1], rs[0] - ls[0]))
        hip_angle = np.degrees(np.arctan2(rh[1] - lh[1], rh[0] - lh[0]))
        angles[i] = abs(sh_angle - hip_angle)
    return angles


def find_stillest_frame(frames: list[PoseFrame], start: int = 0, end: int = None) -> int:
    """
    Find the frame with the least body motion — useful for detecting address/setup.
    """
    end = end or len(frames)
    speeds = wrist_velocity(frames)
    # Also consider hip movement
    hip_speeds = np.zeros(len(frames))
    for i in range(1, len(frames) - 1):
        if frames[i].keypoints is None or frames[i-1].keypoints is None:
            continue
        lh = frames[i].keypoints[KP["left_hip"], :2]
        lh_prev = frames[i-1].keypoints[KP["left_hip"], :2]
        hip_speeds[i] = np.linalg.norm(lh - lh_prev)

    total_motion = (speeds + hip_speeds).astype(float)
    # Speed is only defined where both neighbours 3 frames away have a pose. Elsewhere
    # (clip edges, frames with no person) it reads 0, which would look perfectly still
    # — exclude those, unless nothing else is left.
    n, w = len(frames), 3
    valid = np.zeros(n, bool)
    for i in range(w, n - w):
        valid[i] = frames[i - w].keypoints is not None and frames[i + w].keypoints is not None \
                   and frames[i].keypoints is not None
    window = np.where(valid, total_motion, np.inf)[start:end]
    if len(window) == 0:
        return start
    if not np.isfinite(window).any():
        return start + int(np.argmin(total_motion[start:end]))
    return start + int(np.argmin(window))


def find_peak_wrist_speed(frames: list[PoseFrame], start: int = 0, end: int = None) -> int:
    """
    Find frame of maximum wrist speed — approximates impact moment across sports.
    """
    end = end or len(frames)
    speeds = wrist_velocity(frames)
    return start + int(np.argmax(speeds[start:end]))


def find_max_shoulder_rotation(frames: list[PoseFrame], start: int = 0, end: int = None) -> int:
    """
    Find frame of maximum hip-shoulder separation — approximates top of backswing.
    """
    end = end or len(frames)
    sep = hip_shoulder_separation(frames)
    return start + int(np.argmax(sep[start:end]))


def smooth(arr: np.ndarray, window: int = 5) -> np.ndarray:
    """Simple moving average smoothing."""
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode='same')
