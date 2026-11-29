"""v21 whole-window allocation, independent of the legacy allocator.

Calibration contract
--------------------
``observe(stage, success)`` accepts exactly one bool for a completed, PAID
``direct``, ``child``, or ``assembly`` window (including early success within
that window). Do not submit individual attempts, aborted windows, free library
proofs, or synthetic failures. For ``planner``, submit one bool per proposal:
did it admit usable children? It is not a proof-success observation. Only
accepted calls to ``observe`` increment counters; choosing never trains.

Each stage has an independent Beta posterior. Window means apply ONLY to the
window size and sampling policy used to collect them. Keep separate allocators
for different window sizes/policies; this API cannot verify observation
provenance. A positive direct continuation must match ``node_samples``;
``continuation_samples=0`` disables continuation, and None means node_samples.
No per-sample exponentiation, child boost, or extra local failure penalty is
used. These observations cannot be reconstructed/calibrated from legacy logs.

Policy and limitations
----------------------
Choose the smallest cost - value * predicted_gain, with stop fixed at zero.
Sampling uses the direct posterior mean: it beats stop only when confidence
exceeds full_window_cost / value. This is an explicit risk-neutral confidence
trade, NOT a credible-bound test or an exploration bonus. Sparse priors may
therefore stop useful exploration. With equal priors and sampling available,
sampling dominates decomposition; prior-only decomposition is possible when
continuation is disabled.

Decomposition uses p_planner * (1 - (1 - p_child)**width) * p_assembly.
This is a heuristic independence/proxy assumption: ANY proved child makes
assembly eligible, not all children. Planner retries increase reserve, not the
surrogate probability; per-proposal evidence does not establish independent
retry gains. Dependence, selection bias, and distribution shifts remain.
Reserve the FULL planner + child + assembly package, not expected tokens or
early-stop expenditure. The caller must enforce that reserve and record actual
costs. This greedy policy neither spends budget itself nor guarantees optimality.

The JSON report schema is version 1: parameters plus per-stage successes and
failures (excluding prior pseudocounts). It deliberately excludes derived means
and decision history. Restoration rejects extra/missing keys and invalid data.
"""

from __future__ import annotations

import math
from typing import Any

_STAGES = ("direct", "planner", "child", "assembly")
_PARAMETERS = ("value", "prior_success", "prior_failure", "sample_cost", "plan_cost")


def _number(name: str, value: Any, *, allow_zero: bool = False) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result) or result < 0 or (result == 0 and not allow_zero):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return result


def _integer(name: str, value: Any, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    _number(name, value, allow_zero=minimum == 0)
    return value


def _keys(name: str, value: Any, expected: tuple[str, ...]) -> None:
    if type(value) is not dict or set(value) != set(expected):
        raise ValueError(f"{name} must contain exactly {expected}")


class StageAllocator:
    """Four independent Beta estimates with conservative package affordability."""

    def __init__(
        self,
        value: float = 24.0,
        prior_success: float = 1.0,
        prior_failure: float = 1.0,
        sample_cost: float = 1.0,
        plan_cost: float = 1.0,
    ) -> None:
        self._parameters = {
            name: _number(name, parameter)
            for name, parameter in zip(
                _PARAMETERS,
                (value, prior_success, prior_failure, sample_cost, plan_cost),
                strict=True,
            )
        }
        self._counts = {stage: {"successes": 0, "failures": 0} for stage in _STAGES}

    def observe(self, stage: str, success: bool) -> None:
        """Accept one paid window outcome, or one planner admission outcome."""
        if type(stage) is not str or stage not in _STAGES:
            raise ValueError(f"stage must be one of {_STAGES}")
        if type(success) is not bool:
            raise ValueError("success must be a bool")
        counter = "successes" if success else "failures"
        count = self._counts[stage][counter] + 1
        _integer(counter, count, minimum=0)
        self._counts[stage][counter] = count

    def report(self) -> dict[str, Any]:
        """Return a detached, JSON-compatible state snapshot, not live counters."""
        return {
            "version": 1,
            "parameters": dict(self._parameters),
            "counts": {stage: dict(counts) for stage, counts in self._counts.items()},
        }

    @classmethod
    def from_report(cls, report: dict[str, Any]) -> StageAllocator:
        """Strictly restore a version-1 report; do not infer missing fields."""
        _keys("report", report, ("version", "parameters", "counts"))
        if type(report["version"]) is not int or report["version"] != 1:
            raise ValueError("unsupported report version")
        _keys("parameters", report["parameters"], _PARAMETERS)
        _keys("counts", report["counts"], _STAGES)
        allocator = cls(**report["parameters"])
        for stage in _STAGES:
            counts = report["counts"][stage]
            _keys(f"counts.{stage}", counts, ("successes", "failures"))
            allocator._counts[stage] = {
                name: _integer(f"counts.{stage}.{name}", count, minimum=0)
                for name, count in counts.items()
            }
        return allocator

    def _estimates(self) -> dict[str, float]:
        estimates = {}
        for stage, counts in self._counts.items():
            # Scale before addition so finite, very large priors cannot overflow.
            terms = (
                self._parameters["prior_success"],
                counts["successes"],
                self._parameters["prior_failure"],
                counts["failures"],
            )
            scale = max(terms)
            a, successes, b, failures = (term / scale for term in terms)
            estimates[stage] = (a + successes) / (a + successes + b + failures)
        return estimates

    def choose(
        self,
        *,
        budget_left: float,
        width: int,
        node_samples: int,
        planner_tries: int,
        can_decompose: bool = True,
        continuation_samples: int | None = None,
    ) -> dict[str, Any]:
        """Return action, width, reserved_cost, margins, estimates, and config.

        Width is 0 for stop, 1 for sample, and the purchased child count for
        decompose. Margins contains ``stop``, an affordable offered ``sample``,
        and ``decompose:<width>`` for each affordable whole package. Missing
        candidates are unavailable, not zero-cost. Config includes all inputs
        (with continuation_samples resolved) and constructor parameters.
        Exact ties prefer stop, then sample, then the smallest child width.
        """
        budget_left = _number("budget_left", budget_left, allow_zero=True)
        width = _integer("width", width)
        node_samples = _integer("node_samples", node_samples)
        planner_tries = _integer("planner_tries", planner_tries)
        if type(can_decompose) is not bool:
            raise ValueError("can_decompose must be a bool")
        if continuation_samples is None:
            continuation_samples = node_samples
        continuation_samples = _integer(
            "continuation_samples", continuation_samples, minimum=0
        )
        if continuation_samples not in (0, node_samples):
            raise ValueError("positive continuation_samples must equal node_samples")

        config = {
            **self._parameters,
            "budget_left": budget_left,
            "width": width,
            "node_samples": node_samples,
            "planner_tries": planner_tries,
            "can_decompose": can_decompose,
            "continuation_samples": continuation_samples,
        }
        estimates = self._estimates()
        margins = {"stop": 0.0}
        action, chosen_width, reserved_cost, best_margin = "stop", 0, 0.0, 0.0
        window_cost = node_samples * self._parameters["sample_cost"]
        value = self._parameters["value"]
        if continuation_samples and window_cost <= budget_left:
            margin = window_cost - value * estimates["direct"]
            margins["sample"] = margin
            if margin < best_margin:
                action, chosen_width, reserved_cost = "sample", 1, window_cost
                best_margin = margin
        if can_decompose:
            planning_cost = planner_tries * self._parameters["plan_cost"]
            for candidate_width in range(2, width + 1):
                cost = planning_cost + (candidate_width + 1) * window_cost
                if cost > budget_left:
                    break
                gain = (
                    estimates["planner"]
                    * (1 - (1 - estimates["child"]) ** candidate_width)
                    * estimates["assembly"]
                )
                margin = cost - value * gain
                margins[f"decompose:{candidate_width}"] = margin
                if margin < best_margin:
                    action, chosen_width, reserved_cost = (
                        "decompose",
                        candidate_width,
                        cost,
                    )
                    best_margin = margin
        return {
            "action": action,
            "width": chosen_width,
            "reserved_cost": reserved_cost,
            "margins": margins,
            "estimates": estimates,
            "config": config,
        }
