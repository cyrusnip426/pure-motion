"""
Fastpitch softball hitting analyzer.

Reuses the baseball kinematic pipeline (same phases, same metrics) with its own
reference file — data/pro_refs/softball.json — and softball-specific coaching text.

Key differences from baseball that the reference ranges should reflect:
  - Pitch released at hip height from 43 ft → flatter pitch plane, less reaction time
  - Shorter, more compact load
  - Bat path near-level to slightly upward (not a downward chop) for most hitters
  - Slap hitting is NOT supported yet — its mechanics are completely different

ALL softball reference values are currently provisional (verified: false).
"""

from sports.baseball.metrics import BaseballAnalyzer


class SoftballAnalyzer(BaseballAnalyzer):

    TEXT_OVERRIDES = {
        "hip_shoulder_separation_contact": {
            "explanation": (
                "Separation between hip and shoulder rotation at contact. Hips open "
                "first and the shoulders lag behind — that stretch is where bat speed "
                "comes from. Fastpitch hitters use a shorter load than baseball "
                "hitters, but the same hips-before-hands sequence."
            ),
        },
        "shoulder_tilt_contact": {
            "explanation": (
                "Back-shoulder drop at contact, as a % of torso height. Because a "
                "fastpitch pitch arrives on a flatter plane than a baseball pitch, "
                "softball hitters typically need less back-shoulder drop — too much "
                "tilts the bat under rise balls."
            ),
            "fix": (
                "Keep the shoulders closer to level through contact. Let the back elbow "
                "slot in, but don't dump the back shoulder to lift the ball."
            ),
        },
        "hip_rotation_arc": {
            "explanation": (
                "Total hip rotation from stance through finish. Full rotation shows "
                "you transferred weight to the front side instead of arm-swinging."
            ),
            "fix": "Finish with your belt buckle facing the pitcher and your back heel off the ground.",
        },
        "hand_path_angle": {
            "explanation": (
                "Direction your hands travel over the last ~60 ms before contact "
                "(+ = upward, − = downward). Fastpitch pitches come in on a flat plane, "
                "so matching that plane — near-level to slightly up — gives you the most "
                "margin for timing error. The old 'swing down / chop' cue mostly "
                "produces ground balls. Measured from the wrists, not the bat; "
                "needs a side-on camera."
            ),
            "fix_low": (
                "You're chopping down into contact more than your goal calls for. "
                "Feel the barrel stay on the pitch plane longer — 'through the ball', "
                "not 'down at it'."
            ),
            "fix_high": (
                "You're lifting into contact more than your goal calls for — risky "
                "against rise balls. Stay on top of the ball and keep the shoulders more level."
            ),
        },
    }

    @property
    def sport_name(self) -> str:
        return "softball"


ANALYZER = SoftballAnalyzer()
