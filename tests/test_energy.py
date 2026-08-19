"""Tests for the Section 19 energy objective."""

from __future__ import annotations

import pytest

from ach.core.energy import energy, energy_from_outcome
from ach.core.runtime import AdaptivePolicy, Runtime
from ach.core.task import make_task
from ach.core.uncertainty import SelfConsistencyEstimator
from ach.inference.mock import MockEngine


def test_energy_is_weighted_sum():
    assert energy(1.0, 0.5, 2.0, 3.0) == pytest.approx(6.5)
    assert energy(1.0, 0.5, 2.0, 3.0, alpha=2.0) == pytest.approx(7.5)
    assert energy(1.0, 1.0, 1.0, 1.0, alpha=1, beta=2, gamma=3, delta=4) == pytest.approx(10.0)


def test_energy_zero_weights_ignore_terms():
    assert energy(5.0, 5.0, 5.0, 5.0, alpha=0, beta=0, gamma=0, delta=0) == 0.0


def test_energy_rejects_negative_terms():
    with pytest.raises(ValueError):
        energy(-1.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        energy(0.0, -0.1, 0.0, 0.0)


def test_energy_from_outcome_maps_fields():
    outcome = {
        "budget_spent": 2.0,
        "uncertainty": 0.25,
        "broadcasts": 1,
        "num_agents": 3,
    }
    # 2.0 + 0.25 + 1 + 3 = 6.25 with unit weights.
    assert energy_from_outcome(outcome) == pytest.approx(6.25)


def test_energy_from_outcome_defaults_missing_fields():
    assert energy_from_outcome({}) == 0.0


def test_runtime_outcome_reports_energy_and_uncertainty():
    engine = MockEngine(fixed_cost=1.0, uncertainty_mode="calibrated", seed=1)
    policy = AdaptivePolicy(
        uncertainty_threshold=0.5, estimator=SelfConsistencyEstimator(samples=3)
    )
    runtime = Runtime(engine, budget=20.0, policy=policy)
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    assert "energy" in outcome
    assert "uncertainty" in outcome
    # Energy must equal the weighted sum of the reported resource terms.
    assert outcome["energy"] == pytest.approx(energy_from_outcome(outcome))
    assert outcome["energy"] >= outcome["budget_spent"]


def test_runtime_energy_without_policy_has_zero_uncertainty():
    engine = MockEngine(fixed_cost=1.0, seed=1)
    runtime = Runtime(engine, budget=20.0)
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    # No policy -> no uncertainty measurement -> U term is 0.
    assert outcome["uncertainty"] == 0.0
    assert outcome["energy"] == pytest.approx(
        outcome["budget_spent"] + outcome["num_agents"]
    )
