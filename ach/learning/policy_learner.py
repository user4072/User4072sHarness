"""Learning: the Harness learns how to organize itself (Phase 9).

The Harness searches over its own organizational configurations — escalation
threshold and mechanism — evaluates them on experience, keeps the best, and
persists it. A later session can load the learned policy and apply it without
re-learning. This is runtime learning over *organization*, complementing
Phase 7's learning over *answers* (skills) and Phase 6's single online
threshold adjustment (metacognition).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ach.core.runtime import AdaptivePolicy


@dataclass(slots=True)
class LearnedPolicy:
    """The organizational configuration discovered by search."""

    threshold: float
    mechanism: str
    training_efficiency: float
    training_quality: float
    training_cost: float
    training_tasks: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "mechanism": self.mechanism,
            "training_efficiency": self.training_efficiency,
            "training_quality": self.training_quality,
            "training_cost": self.training_cost,
            "training_tasks": self.training_tasks,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LearnedPolicy:
        return cls(
            threshold=float(data["threshold"]),
            mechanism=str(data["mechanism"]),
            training_efficiency=float(data.get("training_efficiency", 0.0)),
            training_quality=float(data.get("training_quality", 0.0)),
            training_cost=float(data.get("training_cost", 0.0)),
            training_tasks=int(data.get("training_tasks", 0)),
        )

    def to_adaptive_policy(self, **kwargs) -> AdaptivePolicy:
        """Materialize as a runtime policy."""
        return AdaptivePolicy(
            uncertainty_threshold=self.threshold, escalation=self.mechanism, **kwargs
        )


def save_policy(policy: LearnedPolicy, path: str) -> None:
    """Persist a learned policy as JSON."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(policy.to_dict(), handle, indent=2)


def load_policy(path: str) -> LearnedPolicy:
    """Load a previously persisted policy."""
    with open(path, encoding="utf-8") as handle:
        return LearnedPolicy.from_dict(json.load(handle))


class PolicyLearner:
    """Searches the space of escalation policies on real experience.

    ``run_stream(policy)`` must run a fixed stream of tasks under the given
    policy and return one ``(outcome, quality)`` pair per task. The learner
    evaluates every (threshold, mechanism) candidate on the same stream and
    keeps the most efficient one (ties: higher quality, then lower cost).
    """

    def __init__(
        self,
        thresholds: tuple[float, ...] = (0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9),
        mechanisms: tuple[str, ...] = ("critic", "ensemble"),
    ):
        self.thresholds = tuple(thresholds)
        self.mechanisms = tuple(mechanisms)
        self.results: dict[tuple[float, str], tuple[float, float, float]] = {}
        self.training_tasks = 0

    def evaluate(
        self, run_stream: Callable[[AdaptivePolicy], list[tuple[dict, float]]]
    ) -> dict[tuple[float, str], tuple[float, float, float]]:
        """Run every candidate policy over the stream.

        Returns ``{(threshold, mechanism): (quality, cost, efficiency)}``.
        """
        self.results = {}
        for threshold in self.thresholds:
            for mechanism in self.mechanisms:
                policy = AdaptivePolicy(
                    uncertainty_threshold=threshold, escalation=mechanism
                )
                pairs = run_stream(policy)
                self.training_tasks = len(pairs)
                quality = sum(quality for _outcome, quality in pairs)
                cost = sum(outcome.get("budget_spent", 0.0) for outcome, _q in pairs)
                efficiency = quality / cost if cost else float("inf")
                self.results[(threshold, mechanism)] = (quality, cost, efficiency)
        return self.results

    def learn(
        self, run_stream: Callable[[AdaptivePolicy], list[tuple[dict, float]]]
    ) -> LearnedPolicy:
        """Evaluate all candidates and return the best policy."""
        if not self.results:
            self.evaluate(run_stream)
        best_key = max(
            self.results,
            key=lambda key: (
                self.results[key][2],  # efficiency first
                self.results[key][0],  # then quality
                -self.results[key][1],  # then lower cost
            ),
        )
        quality, cost, efficiency = self.results[best_key]
        threshold, mechanism = best_key
        return LearnedPolicy(
            threshold=threshold,
            mechanism=mechanism,
            training_efficiency=efficiency,
            training_quality=quality,
            training_cost=cost,
            training_tasks=self.training_tasks,
        )
