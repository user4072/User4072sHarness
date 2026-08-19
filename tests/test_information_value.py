"""Tests for the Section 29 information value of communication."""

from __future__ import annotations

import pytest

from ach.core.information_value import information_value, is_useful
from ach.core.runtime import AdaptivePolicy, Runtime
from ach.core.task import make_task
from ach.core.uncertainty import SelfConsistencyEstimator
from ach.inference.mock import MockEngine


def test_information_value_subtracts_cost():
    assert information_value(1.0, 0.0) == pytest.approx(1.0)
    assert information_value(1.0, 0.4) == pytest.approx(0.6)
    assert information_value(0.2, 0.5) == pytest.approx(-0.3)


def test_information_value_rejects_negative_cost():
    with pytest.raises(ValueError):
        information_value(1.0, -0.1)


def test_is_useful_threshold():
    assert is_useful(1.0, 0.5) is True
    assert is_useful(0.5, 0.5) is False  # zero value is not strictly useful
    assert is_useful(0.1, 0.5) is False


def _correcting_runtime(communication_cost: float) -> Runtime:
    """A run where the solver always errs and the critic corrects it.

    solver_error_rate=1.0 with calibrated uncertainty makes the solver wrong
    and confident-enough-to-flag (uncertainty >= 0.7), so the policy spawns a
    critic that overturns the claim and broadcasts the correction.
    """
    engine = MockEngine(
        fixed_cost=1.0,
        solver_error_rate=1.0,
        uncertainty_mode="calibrated",
        seed=1,
    )
    policy = AdaptivePolicy(
        uncertainty_threshold=0.5, estimator=SelfConsistencyEstimator(samples=3)
    )
    return Runtime(
        engine, budget=20.0, policy=policy, communication_cost=communication_cost
    )


def test_broadcast_charges_communication_cost():
    runtime = _correcting_runtime(communication_cost=0.5)
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    assert outcome["answer"] == "4"
    assert outcome["broadcasts"] >= 1
    assert outcome["communication_spent"] == pytest.approx(
        0.5 * outcome["broadcasts"]
    )
    # A correction flips the decision: improvement 1.0 minus cost 0.5.
    assert outcome["message_value"] == pytest.approx(
        (1.0 - 0.5) * outcome["broadcasts"]
    )


def test_free_communication_has_full_value():
    runtime = _correcting_runtime(communication_cost=0.0)
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    assert outcome["broadcasts"] >= 1
    assert outcome["communication_spent"] == 0.0
    assert outcome["message_value"] == pytest.approx(1.0 * outcome["broadcasts"])


def test_no_broadcast_means_no_communication():
    engine = MockEngine(fixed_cost=1.0, uncertainty_mode="calibrated", seed=1)
    runtime = Runtime(
        engine,
        budget=20.0,
        policy=AdaptivePolicy(
            uncertainty_threshold=0.5, estimator=SelfConsistencyEstimator(samples=3)
        ),
        communication_cost=0.5,
    )
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    # Correct answer, no override, no broadcast.
    assert outcome["broadcasts"] == 0
    assert outcome["communication_spent"] == 0.0
    assert outcome["message_value"] == 0.0
