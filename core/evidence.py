"""
core/evidence.py
How much each golf metric's target can be trusted, and the research behind the metric.

Single source of truth: data/pro_refs/AUDIT.md.
  * the per-club table gives each target's status (Calibrated / Cited / Provisional / NOT MEASURED)
  * the "Papers read" table gives each paper's key, citation and trust rating
METRIC_BASIS below says which of those papers each metric rests on (why it matters).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

AUDIT = Path(__file__).resolve().parent.parent / "data" / "pro_refs" / "AUDIT.md"

# why each metric matters: AUDIT paper keys (see the "Papers read" table)
METRIC_BASIS = {
    "spine_tilt_address": ["sinclair", "yamamoto"],
    "knee_flex_address": ["sinclair"],
    "posture_retention": ["sinclair"],
    "posture_stability": ["yamamoto"],
    "early_extension": ["martin"],
    "transition_hand_path": ["martin"],
    "head_movement": [],
    "tempo_ratio": ["grober", "sinclair"],
    "shoulder_turn_top": ["meister", "myers"],
    "hip_turn_top": ["meister", "myers"],
    "x_factor": ["myers", "meister"],
    "x_factor_stretch": ["cheetham", "meister"],
    "shoulder_arc": ["meister"],
    "tempo_putt": ["grober_putt"],
    "stroke_ratio": [],
    "hip_sway": [],
    "arm_triangle": [],
}

LEVELS = {
    "calibrated": "Calibrated on tour pros",
    "cited": "From published studies",
    "provisional": "Provisional",
    "not_measured": "Not measured",
}


@lru_cache(maxsize=1)
def _audit():
    """(status[(club, key)] -> (level, detail), papers[key] -> {paper, type, trust})."""
    status, papers = {}, {}
    try:
        text = AUDIT.read_text(encoding="utf-8")
    except OSError:
        return status, papers
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[1].startswith("`"):
            club, key, detail = cells[0], cells[1].strip("`"), cells[4]
            plain = detail.replace("*", "")
            level = ("calibrated" if plain.startswith("Calibrated") else
                     "cited" if plain.startswith("Cited") else
                     "not_measured" if plain.startswith("NOT MEASURED") else "provisional")
            status[(club, key)] = (level, plain)
        elif len(cells) == 5 and re.fullmatch(r"[a-z_]+", cells[0] or "") and cells[0] != "key":
            papers[cells[0]] = {"key": cells[0], "paper": cells[1], "type": cells[2], "trust": cells[3]}
    return status, papers


def evidence_for(key: str, club: str | None, provisional: bool = False) -> dict:
    """{"level", "label", "detail", "basis": [{key, paper, type, trust}]} for one metric."""
    base_key = key.split("__")[0]
    status, papers = _audit()
    level, detail = status.get((club or "driver", base_key), (None, ""))
    if level is None:
        level = "provisional"
        detail = "No audit entry for this club; treated as provisional."
    if provisional and level in ("calibrated", "cited"):
        level = "provisional"           # the metric object knows best (e.g. view-specific fallbacks)
    basis = [papers[k] for k in METRIC_BASIS.get(base_key, []) if k in papers]
    return {"level": level, "label": LEVELS[level], "detail": detail, "basis": basis}
