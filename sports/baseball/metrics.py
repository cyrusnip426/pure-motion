"""
Baseball batting analyzer module.

Key biomechanical metrics (evidence-based):
  - Hip-Shoulder Separation at Contact  [Welch et al. 1995; Driveline Baseball research]
  - Shoulder Tilt at Contact  [back shoulder drops 15-20° in elite hitters]
  - Stride Length/Direction  [Escamilla et al. 2009]
  - Hip Rotation Lead  [hips fire before hands — timing metric]
  - Weight Transfer  [lateral hip shift from load to contact]
  - Hand Path Angle into Contact  [PROVISIONAL — wrist-trajectory proxy for bat path;
                                   targets depend on the hitter's goal]

Camera note: face-on (pitcher's perspective) gives best view of rotation metrics.
              side view gives best stride/weight transfer data.
"""

import numpy as np
from core.metric_base import SportAnalyzer, Phase, Metric
from core.pose_extractor import PoseFrame, kp, kp_visible, angle_2d, line_angle_from_vertical, midpoint, KP
from core.phase_detector import (
    find_stillest_frame, find_peak_wrist_speed,
    find_max_shoulder_rotation, hip_shoulder_separation, wrist_velocity
)


# How far back before contact to measure the hand path (milliseconds).
HAND_PATH_WINDOW_MS = 60.0


def _wrist_mid(frame, min_conf: float = 0.3):
    """Midpoint of both wrists (x, y) or None if either wrist is low-confidence."""
    if frame is None or frame.keypoints is None:
        return None
    lw = frame.keypoints[KP["left_wrist"]]
    rw = frame.keypoints[KP["right_wrist"]]
    if lw[2] < min_conf or rw[2] < min_conf:
        return None
    return ((lw[0] + rw[0]) / 2.0, (lw[1] + rw[1]) / 2.0)


def hand_path_window(frames, contact_idx: int, window_ms: float = HAND_PATH_WINDOW_MS):
    """Frame indices [start, contact] covering `window_ms` before contact."""
    t_c = frames[contact_idx].timestamp_ms
    start = contact_idx
    while start > 0 and t_c - frames[start - 1].timestamp_ms <= window_ms:
        start -= 1
    if start == contact_idx and contact_idx > 0:
        start = contact_idx - 1          # very low fps: use at least one frame
    return start, contact_idx


def hand_path_angle(frames, contact_idx: int):
    """
    Angle (degrees) of the hands' travel into contact, relative to horizontal.
    Positive = hands moving upward, negative = moving downward.

    Uses image coordinates (y grows downward), so it needs a side-on view where
    the hands travel across the frame. Returns None when the horizontal travel
    is too small to measure reliably (e.g. a face-on camera).
    """
    start, end = hand_path_window(frames, contact_idx)
    p0 = p1 = None
    for i in range(start, end + 1):            # first usable point
        p0 = _wrist_mid(frames[i])
        if p0 is not None:
            break
    for i in range(end, start - 1, -1):        # last usable point
        p1 = _wrist_mid(frames[i])
        if p1 is not None:
            break
    if p0 is None or p1 is None:
        return None

    dx = abs(p1[0] - p0[0])
    dy = p0[1] - p1[1]                         # flip: up is positive

    # Need horizontal travel of at least ~15% of torso height to trust the angle
    f = frames[contact_idx]
    if f.keypoints is None:
        return None
    torso = abs(f.keypoints[KP["left_shoulder"], 1] - f.keypoints[KP["left_hip"], 1]) + 1e-9
    if dx < 0.15 * torso:
        return None
    return float(np.degrees(np.arctan2(dy, dx)))


class BaseballAnalyzer(SportAnalyzer):

    # Subclasses (e.g. softball) can replace explanation / fix text per metric key.
    TEXT_OVERRIDES: dict = {}

    def _txt(self, key: str, field: str, default: str) -> str:
        return self.TEXT_OVERRIDES.get(key, {}).get(field, default)

    @staticmethod
    def _provisional(r: dict) -> bool:
        return r.get("verified", True) is False

    @property
    def sport_name(self) -> str:
        return "baseball"

    @property
    def phase_names(self) -> list[str]:
        return ["stance", "load", "stride", "contact", "extension", "finish"]

    def detect_phases(self, frames: list[PoseFrame]) -> list[Phase]:
        n = len(frames)

        # Stance: stillest moment in first 20%
        stance_idx = find_stillest_frame(frames, 0, n // 5)

        # Load: backward hip shift (weight shifts to back foot)
        # Proxy: find where back hip reaches maximum rearward position
        load_idx = self._find_load(frames, stance_idx, int(n * 0.5))

        # Contact: peak wrist/hand speed (bat moving fastest)
        contact_idx = find_peak_wrist_speed(frames, load_idx, min(load_idx + n // 2, n))

        # Finish: last 10%, stillest
        finish_idx = find_stillest_frame(frames, int(n * 0.85), n)

        return [
            Phase("stance",   stance_idx,  0.85),
            Phase("load",     load_idx,    0.75),
            Phase("contact",  contact_idx, 0.80),
            Phase("finish",   finish_idx,  0.70),
        ]

    def _find_load(self, frames, start, end):
        """Approximate load position: max hip lateral displacement rearward."""
        # For now, use max shoulder-hip separation as proxy for load
        return find_max_shoulder_rotation(frames, start, end)

    def compute_metrics(self, frames: list[PoseFrame], phases: list[Phase], goal: str = None) -> list[Metric]:
        ref = self.load_reference(goal)
        metrics = []

        phase_map = {p.name: frames[p.frame_idx] for p in phases
                     if p.frame_idx < len(frames)}

        contact = phase_map.get("contact")
        stance  = phase_map.get("stance")

        # ── 1. Hip-Shoulder Separation at Contact ───────────────────────────
        # This is THE most important metric in baseball batting.
        # Hips open first, shoulders follow — that lag = power.
        sep_series = hip_shoulder_separation(frames)
        if contact:
            xfactor = float(sep_series[contact.frame_idx]) if contact.frame_idx < len(sep_series) else 0.0
            xfactor = min(xfactor, 80.0)  # cap camera artifacts

            r = ref["hip_shoulder_separation_contact"]
            metrics.append(Metric(
                key="hip_shoulder_separation_contact",
                label="Hip-Shoulder Separation (Contact)",
                value=round(xfactor, 1),
                unit="degrees",
                pro_avg=r["avg"],
                pro_range=(r["range"][0], r["range"][1]),
                higher_is_better=True,
                provisional=self._provisional(r),
                explanation=self._txt("hip_shoulder_separation_contact", "explanation",
                    "Separation between hip and shoulder rotation at contact "
                    "(Welch et al. 1995). MLB average is ~40-50°. This lag "
                    "is the primary source of bat speed — hips fire first, "
                    "then the kinematic chain transfers that energy through "
                    "the torso to the bat."
                ),
                fix=self._txt("hip_shoulder_separation_contact", "fix",
                    "Think 'show your hip pocket to the pitcher' before your "
                    "hands start forward. Hips lead, hands follow.")
            ))

        # ── 2. Shoulder Tilt at Contact ──────────────────────────────────────
        if contact and contact.keypoints is not None:
            ls = kp(contact, "left_shoulder")
            rs = kp(contact, "right_shoulder")
            # Tilt = how much back shoulder (right for righties) drops below front
            shoulder_tilt = float(abs(rs[1] - ls[1]))  # pixel diff, normalized below

            # Normalize by torso height
            lh = kp(contact, "left_hip")
            torso_h = abs(ls[1] - lh[1]) + 1e-9
            tilt_pct = shoulder_tilt / torso_h * 100

            r = ref["shoulder_tilt_contact"]
            metrics.append(Metric(
                key="shoulder_tilt_contact",
                label="Shoulder Tilt at Contact",
                value=round(tilt_pct, 1),
                unit="% of torso height",
                pro_avg=r["avg"],
                pro_range=(r["range"][0], r["range"][1]),
                higher_is_better=True,
                provisional=self._provisional(r),
                explanation=self._txt("shoulder_tilt_contact", "explanation",
                    "Back shoulder drop at contact. Elite hitters (Trout, Guerrero) "
                    "show 15-20° of back-shoulder drop at contact, which keeps the "
                    "bat on the ball's plane longer and increases the contact window."
                ),
                fix=self._txt("shoulder_tilt_contact", "fix",
                    "Let the back elbow slot down toward the hip during the swing. "
                    "Don't cast the hands — drive the elbow down first.")
            ))

        # ── 3. Total Hip Rotation Arc ────────────────────────────────────────
        hip_angles = []
        for f in frames:
            if f.keypoints is None:
                continue
            lh = f.keypoints[KP["left_hip"], :2]
            rh = f.keypoints[KP["right_hip"], :2]
            angle = np.degrees(np.arctan2(rh[1] - lh[1], rh[0] - lh[0]))
            hip_angles.append(angle)

        if len(hip_angles) >= 2:
            hip_arc = abs(max(hip_angles) - min(hip_angles))
            r = ref["hip_rotation_arc"]
            metrics.append(Metric(
                key="hip_rotation_arc",
                label="Hip Rotation Arc",
                value=round(hip_arc, 1),
                unit="degrees",
                pro_avg=r["avg"],
                pro_range=(r["range"][0], r["range"][1]),
                higher_is_better=True,
                provisional=self._provisional(r),
                explanation=self._txt("hip_rotation_arc", "explanation",
                    "Total hip rotation from stance through finish. "
                    "Full hip rotation (90°+) is essential for power transfer "
                    "and indicates proper weight shift from back to front foot."
                ),
                fix=self._txt("hip_rotation_arc", "fix",
                    "Finish with your belly button facing the pitcher and "
                    "your weight fully on your front foot.")
            ))

        # ── 4. Hand Path Angle into Contact (provisional) ───────────────────
        # Proxy for bat path: direction the hands travel over the last ~60 ms
        # before contact. The barrel's attack angle is usually steeper than the
        # hands' path, so this is a trend indicator, not a bat-sensor reading.
        contact_phase = next((p for p in phases if p.name == "contact"), None)
        if contact_phase is not None and "hand_path_angle" in ref:
            angle = hand_path_angle(frames, contact_phase.frame_idx)
            if angle is not None:
                r = ref["hand_path_angle"]
                lo, hi = r["range"]
                if angle < lo:
                    fix = self._txt("hand_path_angle", "fix_low",
                        "Your hands are working down into contact more than your goal calls for. "
                        "Feel the back elbow stay connected and let the barrel match the pitch plane "
                        "instead of chopping at the ball.")
                elif angle > hi:
                    fix = self._txt("hand_path_angle", "fix_high",
                        "Your hands are lifting into contact more than your goal calls for. "
                        "Stay through the ball longer and avoid dropping the back shoulder to uppercut.")
                else:
                    fix = "Your hand path matches the target for your goal — keep it."
                metrics.append(Metric(
                    key="hand_path_angle",
                    label="Hand Path into Contact",
                    value=round(angle, 1),
                    unit="°",
                    pro_avg=r["avg"],
                    pro_range=(lo, hi),
                    higher_is_better=True,
                    provisional=self._provisional(r),
                    explanation=self._txt("hand_path_angle", "explanation",
                        "Direction your hands travel over the last ~60 ms before contact "
                        "(+ = upward, − = downward). It's a proxy for bat path: matching "
                        "the pitch's plane gives you more margin for timing error. "
                        "Measured from the wrists, not the bat — needs a side-on camera."),
                    fix=fix,
                ))

        return metrics


ANALYZER = BaseballAnalyzer()
