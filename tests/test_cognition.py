"""Tests for Section 20 minimum necessary cognition (ach.core.cognition)."""

from __future__ import annotations

import pytest

from ach.core.cognition import (
    TIERS,
    cognition_from_outcome,
    cognitive_structure,
    minimum_cognition_report,
    scaled_with_difficulty,
    structure_level,
)
from ach.core.runtime import AdaptivePolicy, Runtime
from ach.core.task import make_task
from ach.inference.mock import MockEngine
from experiments.v0_benchmark import TASKS, build_difficulty


def test_structure_level_tiers():
    assert structure_level({"skill_used": "skill-1"}) == 0
    assert structure_level({}) == 1
    assert structure_level({"critics_spawned": 1}) == 2
    assert structure_level({"resamples": 2}) == 2
    assert structure_level({"ensemble_spawned": 2}) == 3
    # Decomposition is the heaviest structure, even with a critic attached.
    assert structure_level({"decomposed": True, "critics_spawned": 1}) == 4
    assert TIERS == ("skill", "solver", "verification", "ensemble", "decomposition")


def test_cognitive_structure_flags():
    outcome = {
        "decomposed": True,
        "critics_spawned": 1,
        "ensemble_spawned": 0,
        "resamples": 3,
        "skill_used": None,
    }
    structure = cognitive_structure(outcome)
    assert structure == {
        "skill": False,
        "decomposed": True,
        "ensemble": False,
        "critic": True,
        "measured": True,
    }


def test_cognition_from_outcome_reports_tier():
    report = cognition_from_outcome({"critics_spawned": 1})
    assert report["level"] == 2
    assert report["tier"] == "verification"
    assert report["structure"]["critic"] is True


def test_scaled_with_difficulty_verdict():
    easy = [{"critics_spawned": 0}] * 3
    hard = [{"critics_spawned": 1}] * 3
    assert scaled_with_difficulty(easy, hard)
    # Inversion: easy tasks drawing more structure than hard ones fails.
    assert not scaled_with_difficulty(hard, easy)
    # Equal structure is still minimum-necessary.
    assert scaled_with_difficulty(easy, easy)


def test_minimum_cognition_report_fields():
    easy = [{}] * 2
    hard = [{"ensemble_spawned": 2}] * 2
    report = minimum_cognition_report(easy, hard)
    assert report["easy_tasks"] == 2 and report["hard_tasks"] == 2
    assert report["easy_level"] == 1.0 and report["hard_level"] == 3.0
    assert report["easy_tier"] == "solver" and report["hard_tier"] == "ensemble"
    assert report["scaled"] is True


def test_outcome_carries_cognition_field():
    engine = MockEngine(fixed_cost=1.0, seed=42)
    outcome = Runtime(engine, budget=10.0).run(
        make_task("What is 2 + 2?", budget=10.0), max_steps=5
    )
    assert outcome["cognition"]["tier"] == "solver"
    assert outcome["cognition"]["level"] == 1


def test_structure_scales_with_task_difficulty_on_mock():
    """The principle end-to-end: calibrated model, easy vs hard tasks.

    Hard tasks (high injected error rate) report high uncertainty and draw
    verification; easy tasks answer with a lone solver. The Harness must
    spend no more structure on easy tasks than on hard ones.
    """
    tasks = TASKS[:6]
    difficulty = build_difficulty(tasks, hard=0.9, hard_every=2)
    easy_outcomes, hard_outcomes = [], []
    key_fn = MockEngine.task_key_fn
    for goal, _expected in tasks:
        engine = MockEngine(
            fixed_cost=1.0,
            solver_error_rate=0.1,
            difficulty=difficulty,
            uncertainty_mode="calibrated",
            seed=42,
        )
        policy = AdaptivePolicy(uncertainty_threshold=0.5)
        outcome = Runtime(engine, budget=20.0, policy=policy).run(
            make_task(goal, budget=20.0), max_steps=10
        )
        bucket = hard_outcomes if key_fn(goal) in difficulty else easy_outcomes
        bucket.append(outcome)
    assert easy_outcomes and hard_outcomes
    assert scaled_with_difficulty(easy_outcomes, hard_outcomes)
    report = minimum_cognition_report(easy_outcomes, hard_outcomes)
    assert report["scaled"] is True
    assert report["easy_level"] < report["hard_level"]
