"""Minimum Necessary Cognition (Section 20).

> **Use the minimum computational organization necessary to solve the task
> reliably.**

A simple task needs one inference; a difficult one may need decomposition,
multiple agents, memory, criticism, and synthesis. The runtime already
embodies the principle — it escalates only when uncertainty is high, probes
cheaply, answers repeated tasks from cached skills, and reaps stalled agents
— but this module makes it *explicit* and measurable.

Every outcome is reduced to the cognitive structure it actually used and an
ordinal ``structure_level`` (how much organization the task drew). The
principle then becomes a testable statement: across a stream, easy tasks
should not draw more structure than hard ones. If they do, the Harness is
spending cognition it did not need.

The tiers, cheapest first:

    0  cached skill          (no inference at all)
    1  single solver         (one inference)
    2  verification          (a critic and/or self-consistency probes)
    3  ensemble              (parallel solvers + majority vote)
    4  decomposition         (subtask agents + a composer)
"""

from __future__ import annotations

from typing import Any

#: Ordinal tiers of cognitive structure, cheapest first.
TIERS: tuple[str, ...] = (
    "skill",
    "solver",
    "verification",
    "ensemble",
    "decomposition",
)


def cognitive_structure(outcome: dict[str, Any]) -> dict[str, bool]:
    """Which mechanisms a run actually used (its cognitive structure)."""
    return {
        "skill": bool(outcome.get("skill_used")),
        "decomposed": bool(outcome.get("decomposed")),
        "ensemble": outcome.get("ensemble_spawned", 0) > 0,
        "critic": outcome.get("critics_spawned", 0) > 0,
        "measured": outcome.get("resamples", 0) > 0,
    }


def structure_level(outcome: dict[str, Any]) -> int:
    """Ordinal level of the heaviest structure a run used (Section 20).

    Returns an index into :data:`TIERS`. A cached skill is 0 (no inference);
    a lone solver is 1; verification (critic or self-consistency probes) is
    2; an ensemble is 3; decomposition — the most organization — is 4.
    """
    if outcome.get("skill_used"):
        return 0
    if outcome.get("decomposed"):
        return 4
    if outcome.get("ensemble_spawned", 0) > 0:
        return 3
    if outcome.get("critics_spawned", 0) > 0 or outcome.get("resamples", 0) > 0:
        return 2
    return 1


def cognition_from_outcome(outcome: dict[str, Any]) -> dict[str, Any]:
    """The Section 20 report embedded in every runtime outcome."""
    level = structure_level(outcome)
    return {
        "structure": cognitive_structure(outcome),
        "level": level,
        "tier": TIERS[level],
    }


def _mean(levels: list[int]) -> float:
    return sum(levels) / len(levels) if levels else 0.0


def scaled_with_difficulty(
    easy_outcomes: list[dict[str, Any]], hard_outcomes: list[dict[str, Any]]
) -> bool:
    """Section 20 as a verdict: did structure scale with difficulty?

    True when the average structure level drawn by easy tasks does not
    exceed that drawn by hard tasks. Easy tasks spending more organization
    than hard ones means the Harness used more cognition than necessary.
    """
    return _mean([structure_level(o) for o in easy_outcomes]) <= _mean(
        [structure_level(o) for o in hard_outcomes]
    )


def minimum_cognition_report(
    easy_outcomes: list[dict[str, Any]], hard_outcomes: list[dict[str, Any]]
) -> dict[str, Any]:
    """Summarize whether the Harness spent the minimum necessary cognition."""
    easy_levels = [structure_level(o) for o in easy_outcomes]
    hard_levels = [structure_level(o) for o in hard_outcomes]
    easy_level = _mean(easy_levels)
    hard_level = _mean(hard_levels)
    return {
        "easy_tasks": len(easy_levels),
        "hard_tasks": len(hard_levels),
        "easy_level": easy_level,
        "hard_level": hard_level,
        "easy_tier": TIERS[round(easy_level)] if easy_levels else None,
        "hard_tier": TIERS[round(hard_level)] if hard_levels else None,
        "scaled": easy_level <= hard_level,
    }
