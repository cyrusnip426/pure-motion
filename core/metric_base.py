"""
Base class every sport module inherits from.

Adding a new sport = subclass SportAnalyzer, implement the three methods below.
Everything else (pose extraction, comparison, report gen) is handled by the core.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
import copy, inspect, json, pathlib


@dataclass
class Phase:
    name: str           # e.g. "address", "top_of_backswing", "impact"
    frame_idx: int      # which frame this phase was detected at
    confidence: float   # 0-1 how confident the detector is


@dataclass
class Metric:
    key: str            # snake_case identifier, e.g. "spine_tilt"
    label: str          # human label, e.g. "Spine Tilt"
    value: float        # measured value
    unit: str           # "degrees", "ratio", "cm", etc.
    pro_avg: float      # tour/pro average
    pro_range: tuple    # (low_1sd, high_1sd) normal range
    higher_is_better: bool = True
    explanation: str = ""    # why this metric matters
    fix: str = ""            # one-line coaching cue if off
    provisional: bool = False  # True when the pro range is not yet backed by a cited source
    priority: str = "medium"   # how much this metric matters for the chosen goal:
                               # critical | high | medium | low
    view: str = ""             # camera view this metric needs ("face_on", "down_the_line", "" = any)
    uncertainty: float = None  # ± how far the value moves when a swing position is detected a typical
                               # error early or late (timing sensitivity); None = not estimated


@dataclass
class AnalysisResult:
    sport: str
    phases: list[Phase]
    metrics: list[Metric]
    summary: str = ""
    raw_keypoints: Any = None   # full keypoint timeseries if needed
    extras: dict = field(default_factory=dict)  # goal cues, camera view info, notes


class SportAnalyzer(ABC):
    """
    Base class for all sport modules.
    Each sport implements: detect_phases(), compute_metrics(), sport_name.
    """

    @property
    @abstractmethod
    def sport_name(self) -> str:
        """e.g. 'golf', 'baseball', 'tennis'"""
        ...

    @property
    @abstractmethod
    def phase_names(self) -> list[str]:
        """Ordered list of phases, e.g. ['address','backswing','top','impact','finish']"""
        ...

    @abstractmethod
    def detect_phases(self, keypoints_sequence: list) -> list[Phase]:
        """
        Given the full per-frame keypoint list, return the detected phases.
        keypoints_sequence: list of (17, 3) arrays [x, y, confidence] per frame.
        """
        ...

    @abstractmethod
    def compute_metrics(self, keypoints_sequence: list, phases: list[Phase]) -> list[Metric]:
        """
        Given keypoints + detected phases, return the sport's key metrics.
        Each metric includes pro comparison data inline.
        """
        ...

    def analyze(self, keypoints_sequence: list, goal: str = None,
                club: str = None, view: str = None, phases: list = None) -> AnalysisResult:
        """Full pipeline: phases → metrics → result. Called by the core.

        Context (goal, club, camera view) is first resolved by prepare_context(),
        then passed to compute_metrics only for the keywords it accepts — so a
        sport module can opt in to any of them.
        """
        raw_ctx = {"goal": goal, "club": club, "view": view}
        if phases is None:      # callers that already found the phases (multi-swing clips) pass them in
            dp_params = inspect.signature(self.detect_phases).parameters
            phases = self.detect_phases(keypoints_sequence, **{k: v for k, v in raw_ctx.items() if k in dp_params})
        ctx = self.prepare_context(keypoints_sequence, phases, raw_ctx)
        accepted = inspect.signature(self.compute_metrics).parameters
        kwargs = {k: v for k, v in ctx.items() if k in accepted}
        metrics = self.compute_metrics(keypoints_sequence, phases, **kwargs)
        if hasattr(self, "timing_uncertainty"):
            try:
                self.timing_uncertainty(keypoints_sequence, phases, metrics, kwargs)
            except Exception:      # noqa: BLE001 — error bars are a bonus, never fail the analysis
                pass
        summary = self._build_summary(metrics)
        return AnalysisResult(
            sport=self.sport_name,
            phases=phases,
            metrics=metrics,
            summary=summary,
            raw_keypoints=keypoints_sequence,
            extras=self.report_extras(keypoints_sequence, phases, metrics, ctx),
        )

    def prepare_context(self, keypoints_sequence: list, phases: list[Phase], ctx: dict) -> dict:
        """Hook: resolve context before metrics (e.g. auto-detect the camera view)."""
        return ctx

    def report_extras(self, keypoints_sequence: list, phases: list[Phase],
                      metrics: list[Metric], ctx: dict) -> dict:
        """Hook: extra report fields (goal cues, view notes). Default: none."""
        return {}

    def _build_summary(self, metrics: list[Metric]) -> str:
        """Auto-generate a summary sentence from metric deltas."""
        off = [m for m in metrics if not self._in_range(m)]
        strong = [m for m in metrics if self._above_avg(m)]
        parts = []
        if strong:
            parts.append(f"Strength: {', '.join(m.label for m in strong[:2])}.")
        if off:
            parts.append(f"Priority fix: {off[0].label} — {off[0].fix}")
        return "  ".join(parts)

    @staticmethod
    def _in_range(m: Metric) -> bool:
        return m.pro_range[0] <= m.value <= m.pro_range[1]

    @staticmethod
    def _above_avg(m: Metric) -> bool:
        if m.higher_is_better:
            return m.value >= m.pro_avg
        return m.value <= m.pro_avg

    def load_reference(self, goal: str = None) -> dict:
        """Load the sport's pro reference JSON.

        If the file has a `goal_overrides` block and `goal` matches one of its keys,
        those per-metric fields (avg / range / verified / note) replace the defaults.
        """
        ref_path = pathlib.Path(__file__).parent.parent / "data" / "pro_refs" / f"{self.sport_name}.json"
        with open(ref_path) as f:
            ref = json.load(f)
        overrides = (ref.get("goal_overrides") or {}).get(goal or "", {})
        if overrides:
            ref = copy.deepcopy(ref)
            for key, fields in overrides.items():
                if isinstance(ref.get(key), dict):
                    ref[key].update(fields)
        return ref
