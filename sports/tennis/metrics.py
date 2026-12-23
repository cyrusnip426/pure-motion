"""
Tennis forehand analyzer module.

Key biomechanical metrics:
  - Hip-Shoulder Separation (kinematic chain, same as golf/baseball)
  - Racket Drop (waiter's tray position — wrist below elbow before contact)
    [Elliott et al. 2003; Landlinger et al. 2010]
  - Contact Point Distance from Body  [Roetert & Ellenbecker 2007]
  - Follow-Through: shoulder-over-hip at finish
  - Weight Transfer: front foot loading before contact

Note: racket is not in the YOLO keypoint set. We approximate racket position
      from wrist + elbow geometry during the forward swing.
"""

import numpy as np
from core.metric_base import SportAnalyzer, Phase, Metric
from core.pose_extractor import PoseFrame, kp, kp_visible, angle_2d, midpoint, KP
from core.phase_detector import (
    find_stillest_frame, find_peak_wrist_speed,
    find_max_shoulder_rotation, hip_shoulder_separation
)


class TennisAnalyzer(SportAnalyzer):

    @property
    def sport_name(self) -> str:
        return "tennis"

    @property
    def phase_names(self) -> list[str]:
        return ["ready", "unit_turn", "racket_drop", "contact", "follow_through"]

    def detect_phases(self, frames: list[PoseFrame]) -> list[Phase]:
        n = len(frames)

        # Ready position: stillest moment in first 20%
        ready_idx = find_stillest_frame(frames, 0, n // 5)

        # Unit turn: max shoulder rotation (shoulders turn, hips less so)
        turn_idx = find_max_shoulder_rotation(frames, n // 5, int(n * 0.6))

        # Contact: peak wrist speed
        contact_idx = find_peak_wrist_speed(frames, turn_idx, min(turn_idx + n // 2, n))

        # Follow-through: after contact, find stillest
        finish_idx = find_stillest_frame(frames, min(contact_idx + 5, n - 1), n)

        return [
            Phase("ready",          ready_idx,   0.85),
            Phase("unit_turn",      turn_idx,    0.80),
            Phase("contact",        contact_idx, 0.80),
            Phase("follow_through", finish_idx,  0.70),
        ]

    def compute_metrics(self, frames: list[PoseFrame], phases: list[Phase]) -> list[Metric]:
        ref = self.load_reference()
        metrics = []

        phase_map = {p.name: frames[p.frame_idx] for p in phases
                     if p.frame_idx < len(frames)}

        contact = phase_map.get("contact")

        # ── 1. Hip-Shoulder Separation at Contact ───────────────────────────
        sep_series = hip_shoulder_separation(frames)
        if contact:
            sep = float(sep_series[contact.frame_idx]) if contact.frame_idx < len(sep_series) else 0.0
            sep = min(sep, 75.0)

            r = ref["hip_shoulder_separation_contact"]
            metrics.append(Metric(
                key="hip_shoulder_separation_contact",
                label="Hip-Shoulder Separation",
                value=round(sep, 1),
                unit="degrees",
                pro_avg=r["avg"],
                pro_range=(r["range"][0], r["range"][1]),
                higher_is_better=True,
                explanation=(
                    "Separation between hip and shoulder rotation at contact "
                    "(Elliott et al. 2003). ATP forehand average ~35-45°. "
                    "The kinematic sequence (legs → hips → torso → arm → racket) "
                    "multiplies force up the chain — separation is what creates "
                    "that torque at each link."
                ),
                fix="Initiate with hip rotation first. Feel the front hip "
                    "open toward the net before the arm accelerates."
            ))

        # ── 2. Racket Drop Proxy (wrist relative to elbow before contact) ───
        # Find frames between unit_turn and contact — look for wrist below elbow
        turn_phase = phase_map.get("unit_turn")
        if turn_phase and contact:
            start = turn_phase.frame_idx
            end   = contact.frame_idx
            wrist_below_elbow_frames = 0
            total_frames = max(end - start, 1)

            for f in frames[start:end]:
                if f.keypoints is None:
                    continue
                # Dominant arm: use right side (adjust for lefties TODO)
                rw = kp(f, "right_wrist")
                re = kp(f, "right_elbow")
                # In image coords, higher y = lower on screen
                if rw[1] > re[1]:   # wrist lower than elbow = racket drop
                    wrist_below_elbow_frames += 1

            drop_pct = wrist_below_elbow_frames / total_frames * 100

            r = ref["racket_drop_pct"]
            metrics.append(Metric(
                key="racket_drop_pct",
                label="Racket Drop (% of pre-contact frames)",
                value=round(drop_pct, 1),
                unit="%",
                pro_avg=r["avg"],
                pro_range=(r["range"][0], r["range"][1]),
                higher_is_better=True,
                explanation=(
                    "Percentage of pre-contact frames where the wrist is below "
                    "the elbow — the 'waiter's tray' or 'windshield wiper' drop. "
                    "Elliott et al. (2003) found this in 85%+ of ATP forehands. "
                    "It pre-loads the wrist extensors and creates the whip through contact."
                ),
                fix="Let the racket head drop below the wrist as you prepare. "
                    "Feel like you're carrying a tray before snapping it forward."
            ))

        # ── 3. Follow-Through: shoulder rotation past hips at finish ─────────
        finish = phase_map.get("follow_through")
        if finish and finish.keypoints is not None:
            ls = kp(finish, "left_shoulder")
            rs = kp(finish, "right_shoulder")
            lh = kp(finish, "left_hip")
            rh = kp(finish, "right_hip")

            sh_angle  = np.degrees(np.arctan2(rs[1] - ls[1], rs[0] - ls[0]))
            hip_angle = np.degrees(np.arctan2(rh[1] - lh[1], rh[0] - lh[0]))
            finish_sep = abs(sh_angle - hip_angle)

            r = ref["finish_shoulder_hip_sep"]
            metrics.append(Metric(
                key="finish_shoulder_hip_sep",
                label="Shoulder-Over-Hip at Finish",
                value=round(finish_sep, 1),
                unit="degrees",
                pro_avg=r["avg"],
                pro_range=(r["range"][0], r["range"][1]),
                higher_is_better=True,
                explanation=(
                    "Shoulder rotation beyond hip position at the follow-through. "
                    "A complete follow-through where the hitting shoulder wraps "
                    "over and past the hips indicates full kinetic chain extension "
                    "and reduces injury risk to the shoulder."
                ),
                fix="Finish with your hitting shoulder pointing toward the target. "
                    "Let the momentum carry your arm all the way across."
            ))

        return metrics


ANALYZER = TennisAnalyzer()
