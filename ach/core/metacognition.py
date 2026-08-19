"""Metacognition: the runtime evaluating its own behavior (Section 28).

The MetaMonitor watches what the Harness *did* — which escalations were
triggered at which uncertainty, and whether they actually changed the answer —
and turns that into a policy adjustment. This makes metacognition an
architectural operation rather than a prompt trick: the observation loop is

    act -> measure outcome -> evaluate -> adjust policy -> act

The first concrete adjustment is threshold adaptation. Escalations are
bucketed by the uncertainty that triggered them:

- a bucket where escalation rarely changed the answer is *wasted* computation
  and argues for a higher threshold there;
- a bucket where escalation often corrected the answer is *useful* and argues
  for keeping the threshold at or below it.

The suggested threshold sits between the highest wasted-dominant bucket and
the lowest useful-dominant one, so the policy escalates only where it has
evidence that escalation pays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class EscalationRecord:
    """One escalation observed by the monitor."""

    uncertainty: float
    overridden: bool
    mechanism: str = "critic"


@dataclass(slots=True)
class MetaReport:
    """Aggregate self-evaluation of observed runs."""

    tasks: int
    quality: float
    cost: float
    efficiency: float
    escalations: int
    useful: int
    wasted: int
    budget_exhausted: int
    suggested_threshold: float | None
    recommendation: str


class MetaMonitor:
    """Accumulates run outcomes and suggests policy adjustments."""

    def __init__(
        self,
        bucket_width: float = 0.1,
        min_threshold: float = 0.05,
        max_threshold: float = 0.95,
    ):
        if bucket_width <= 0:
            raise ValueError("bucket_width must be positive")
        self.bucket_width = bucket_width
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self.records: list[EscalationRecord] = []
        self.tasks = 0
        self.total_quality = 0.0
        self.total_cost = 0.0
        self.budget_exhausted = 0

    def record_run(self, outcome: dict[str, Any], quality: float | None = None) -> None:
        """Fold one runtime outcome into the monitor's statistics."""
        self.tasks += 1
        if quality is not None:
            self.total_quality += quality
        self.total_cost += outcome.get("budget_spent", 0.0)
        if outcome.get("budget_exhausted"):
            self.budget_exhausted += 1
        for entry in outcome.get("escalations", []):
            uncertainty = entry.get("uncertainty")
            if isinstance(uncertainty, (int, float)):
                self.records.append(
                    EscalationRecord(
                        uncertainty=float(uncertainty),
                        overridden=bool(entry.get("overridden")),
                        mechanism=str(entry.get("mechanism", "critic")),
                    )
                )

    def suggest_threshold(self) -> float | None:
        """Suggest an escalation threshold from observed escalations.

        Returns None when there is no evidence to act on (no records, or no
        boundary between wasted-dominant and useful-dominant buckets).
        """
        if not self.records:
            return None
        useful: dict[int, int] = {}
        wasted: dict[int, int] = {}
        for record in self.records:
            level = round(record.uncertainty / self.bucket_width)
            if record.overridden:
                useful[level] = useful.get(level, 0) + 1
            else:
                wasted[level] = wasted.get(level, 0) + 1

        useful_levels = {level for level in useful if useful[level] > wasted.get(level, 0)}
        wasted_levels = {level for level in wasted if wasted[level] >= useful.get(level, 0)}
        if not useful_levels or not wasted_levels:
            return None
        candidates = [level for level in wasted_levels if level < min(useful_levels)]
        if not candidates:
            return None
        boundary = (max(candidates) + min(useful_levels)) / 2.0 * self.bucket_width
        return max(self.min_threshold, min(self.max_threshold, boundary))

    def report(self, current_threshold: float | None = None) -> MetaReport:
        """Summarize observations and the recommended adjustment."""
        useful = sum(1 for record in self.records if record.overridden)
        wasted = len(self.records) - useful
        efficiency = self.total_quality / self.total_cost if self.total_cost else 0.0
        suggested = self.suggest_threshold()

        if not self.records:
            recommendation = "no escalations observed; keep current policy"
        elif suggested is None:
            recommendation = "no clear threshold boundary; keep current policy"
        elif current_threshold is None:
            recommendation = f"set threshold to {suggested:.2f}"
        elif suggested > current_threshold + 1e-9:
            recommendation = (
                f"raise threshold {current_threshold:.2f} -> {suggested:.2f} "
                f"({wasted} wasted vs {useful} useful escalations)"
            )
        elif suggested < current_threshold - 1e-9:
            recommendation = (
                f"lower threshold {current_threshold:.2f} -> {suggested:.2f} "
                f"({useful} useful escalations worth catching earlier)"
            )
        else:
            recommendation = f"threshold {current_threshold:.2f} already near optimal"

        return MetaReport(
            tasks=self.tasks,
            quality=self.total_quality,
            cost=self.total_cost,
            efficiency=efficiency,
            escalations=len(self.records),
            useful=useful,
            wasted=wasted,
            budget_exhausted=self.budget_exhausted,
            suggested_threshold=suggested,
            recommendation=recommendation,
        )
