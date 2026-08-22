"""Tests for topology states: adaptive, incremental topology transitions."""

from __future__ import annotations

import pytest

from ach.core.decompose import ArithmeticDecomposer
from ach.core.runtime import AdaptivePolicy, Runtime
from ach.core.task import make_task
from ach.core.types import StepStats
from ach.core.uncertainty import SelfConsistencyEstimator
from ach.inference.base import InferenceEngine, InferenceResult
from ach.inference.mock import MockEngine
from ach.topology.states import (
    STATE_LEVEL,
    TopologyState,
    TopologyStateMachine,
)

# -- pure state machine -------------------------------------------------


def test_state_levels_align_with_cognition_tiers():
    assert STATE_LEVEL[TopologyState.SOLO] == 1
    assert STATE_LEVEL[TopologyState.PROBE] == 1
    assert STATE_LEVEL[TopologyState.CRITIC] == 2
    assert STATE_LEVEL[TopologyState.ENSEMBLE] == 3
    assert STATE_LEVEL[TopologyState.ENSEMBLE_VERIFIED] == 3
    assert STATE_LEVEL[TopologyState.DECOMPOSITION] == 4


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        TopologyStateMachine(uncertainty_threshold=1.5)
    with pytest.raises(ValueError):
        TopologyStateMachine(ensemble_margin=-0.1)
    with pytest.raises(ValueError):
        TopologyStateMachine(min_step_budget=0.0)
    with pytest.raises(ValueError):
        TopologyStateMachine(max_transitions=0)


def test_confident_answer_resolves_solo():
    fsm = TopologyStateMachine()
    transition = fsm.observe_answer(
        uncertainty=0.1, agreement=None, escalate=False, mechanism="critic"
    )
    assert transition.target is None
    assert transition.reason == "confidence"
    assert fsm.resolved
    assert fsm.path() == ["solo"]


def test_probe_then_critic_climb():
    fsm = TopologyStateMachine()
    probe = fsm.begin_probe()
    assert probe is not None and probe.target is TopologyState.PROBE
    # A second probe is not recorded: the state is already probe.
    assert fsm.begin_probe() is None
    transition = fsm.observe_answer(
        uncertainty=0.8, agreement=0.34, escalate=True, mechanism="critic"
    )
    assert transition.target is TopologyState.CRITIC
    assert fsm.path() == ["solo", "probe", "critic"]
    assert fsm.level() == 2


def test_ensemble_route():
    fsm = TopologyStateMachine()
    transition = fsm.observe_answer(
        uncertainty=0.9, agreement=None, escalate=True, mechanism="ensemble"
    )
    assert transition.target is TopologyState.ENSEMBLE
    assert fsm.level() == 3


def test_strong_vote_resolves():
    fsm = TopologyStateMachine()
    fsm.observe_answer(
        uncertainty=0.9, agreement=None, escalate=True, mechanism="ensemble"
    )
    transition = fsm.observe_vote(margin=1.0, thin=False)
    assert transition.target is None
    assert transition.reason == "majority vote"
    assert fsm.resolved


def test_thin_vote_climbs_to_verified():
    fsm = TopologyStateMachine()
    fsm.observe_answer(
        uncertainty=0.9, agreement=None, escalate=True, mechanism="ensemble"
    )
    transition = fsm.observe_vote(margin=0.34, thin=True)
    assert transition.target is TopologyState.ENSEMBLE_VERIFIED
    assert fsm.path() == ["solo", "ensemble", "ensemble_verified"]


def test_budget_guard_vetoes_answer_escalation():
    fsm = TopologyStateMachine(min_step_budget=1.0)
    transition = fsm.observe_answer(
        uncertainty=0.9,
        agreement=None,
        escalate=True,
        mechanism="critic",
        remaining_budget=0.5,
    )
    assert transition.target is None
    assert transition.reason == "budget_guard"
    assert fsm.budget_guarded == 1
    assert fsm.resolved
    assert fsm.path() == ["solo"]


def test_budget_guard_vetoes_vote_verification():
    fsm = TopologyStateMachine(min_step_budget=1.0)
    fsm.observe_answer(
        uncertainty=0.9, agreement=None, escalate=True, mechanism="ensemble"
    )
    transition = fsm.observe_vote(margin=0.34, thin=True, remaining_budget=0.5)
    assert transition.target is None
    assert transition.reason == "budget_guard"
    assert fsm.budget_guarded == 1


def test_budget_guard_passes_when_affordable():
    fsm = TopologyStateMachine(min_step_budget=1.0)
    transition = fsm.observe_answer(
        uncertainty=0.9,
        agreement=None,
        escalate=True,
        mechanism="critic",
        remaining_budget=1.0,
    )
    assert transition.target is TopologyState.CRITIC
    assert fsm.budget_guarded == 0


def test_critic_doubt_climbs_to_ensemble():
    fsm = TopologyStateMachine(climb_on_critic_doubt=True)
    fsm.observe_answer(
        uncertainty=0.9, agreement=None, escalate=True, mechanism="critic"
    )
    transition = fsm.observe_verdict(uncertainty=0.8)
    assert transition.target is TopologyState.ENSEMBLE
    assert transition.reason == "critic doubt"
    assert fsm.path() == ["solo", "critic", "ensemble"]
    # The ensemble then resolves on a strong vote.
    final = fsm.observe_vote(margin=1.0, thin=False)
    assert final.target is None
    assert fsm.resolved


def test_critic_doubt_disabled_resolves():
    fsm = TopologyStateMachine(climb_on_critic_doubt=False)
    fsm.observe_answer(
        uncertainty=0.9, agreement=None, escalate=True, mechanism="critic"
    )
    transition = fsm.observe_verdict(uncertainty=0.8)
    assert transition.target is None
    assert transition.reason == "critic verdict"


def test_confident_verdict_resolves_even_with_climb():
    fsm = TopologyStateMachine(climb_on_critic_doubt=True)
    fsm.observe_answer(
        uncertainty=0.9, agreement=None, escalate=True, mechanism="critic"
    )
    transition = fsm.observe_verdict(uncertainty=0.1)
    assert transition.target is None


def test_decomposition_jump():
    fsm = TopologyStateMachine()
    transition = fsm.begin_decomposition()
    assert transition is not None
    assert transition.target is TopologyState.DECOMPOSITION
    assert fsm.level() == 4
    # Already decomposing: no second jump.
    assert fsm.begin_decomposition() is None
    # The composer answer ends the run from the decomposition state.
    done = fsm.finish("composer answered")
    assert done is not None and done.target is None
    assert fsm.resolved


def test_halted_after_resolve():
    fsm = TopologyStateMachine()
    fsm.observe_answer(
        uncertainty=0.1, agreement=None, escalate=False, mechanism="critic"
    )
    transition = fsm.observe_answer(
        uncertainty=0.9, agreement=None, escalate=True, mechanism="critic"
    )
    assert transition.target is None
    assert transition.reason == "halted"
    assert fsm.path() == ["solo"]


def test_max_transitions_cap():
    fsm = TopologyStateMachine(max_transitions=2, climb_on_critic_doubt=True)
    fsm.observe_answer(
        uncertainty=0.9, agreement=None, escalate=True, mechanism="critic"
    )
    fsm.observe_verdict(uncertainty=0.9)  # climb to ensemble (2nd transition)
    transition = fsm.observe_vote(margin=1.0, thin=False)
    assert transition.target is None
    assert transition.reason == "halted"
    assert len(fsm.transitions) == 3  # the halted marker is recorded
    assert fsm.state is TopologyState.ENSEMBLE


def test_report_shape():
    fsm = TopologyStateMachine()
    fsm.begin_probe()
    fsm.observe_answer(
        uncertainty=0.9, agreement=0.34, escalate=True, mechanism="critic"
    )
    report = fsm.report()
    assert report["path"] == ["solo", "probe", "critic"]
    assert report["final_state"] == "critic"
    assert report["level"] == 2
    assert report["resolved"] is False
    assert report["budget_guarded"] == 0
    assert [t["to"] for t in report["transitions"]] == ["probe", "critic"]
    assert report["transitions"][1]["signal"]["uncertainty"] == 0.9


# -- runtime integration -------------------------------------------------

HARD_GOAL = "What is 17 * 23? Reply with just the number."
EASY_GOAL = "What is 128 + 274? Reply with just the number."


def hard_engine(seed: int = 42) -> MockEngine:
    """An engine that always errs (calibrated high uncertainty) on HARD_GOAL."""
    key = MockEngine.task_key_fn(HARD_GOAL)
    assert key is not None
    return MockEngine(
        fixed_cost=1.0,
        solver_error_rate=0.0,
        difficulty={key: 1.0},
        uncertainty_mode="calibrated",
        seed=seed,
    )


def test_runtime_records_critic_path_on_hard_task():
    policy = AdaptivePolicy(uncertainty_threshold=0.5)
    runtime = Runtime(hard_engine(), budget=50.0, policy=policy, topology_states=True)
    outcome = runtime.run(make_task(HARD_GOAL, budget=50.0), max_steps=20)
    topology = outcome["topology"]
    assert topology is not None
    assert topology["path"] == ["solo", "critic"]
    assert topology["resolved"] is True
    assert outcome["critics_spawned"] == 1
    assert "391" in outcome["answer"]


def test_runtime_resolves_solo_on_easy_task():
    policy = AdaptivePolicy(uncertainty_threshold=0.5)
    runtime = Runtime(hard_engine(), budget=50.0, policy=policy, topology_states=True)
    outcome = runtime.run(make_task(EASY_GOAL, budget=50.0), max_steps=20)
    topology = outcome["topology"]
    assert topology["path"] == ["solo"]
    assert topology["level"] == 1
    assert "402" in outcome["answer"]


def test_runtime_probe_state_under_silent_model():
    engine = MockEngine(
        fixed_cost=1.0,
        solver_uncertainty=None,  # protocol-ignoring model
        solver_error_rate=0.0,
        seed=42,
    )
    policy = AdaptivePolicy(
        uncertainty_threshold=0.5, estimator=SelfConsistencyEstimator(samples=3)
    )
    runtime = Runtime(engine, budget=50.0, policy=policy, topology_states=True)
    outcome = runtime.run(make_task(EASY_GOAL, budget=50.0), max_steps=20)
    topology = outcome["topology"]
    assert topology["path"] == ["solo", "probe"]
    assert outcome["resamples"] == 2


def test_runtime_budget_guard_refuses_unaffordable_critic():
    policy = AdaptivePolicy(uncertainty_threshold=0.5)
    runtime = Runtime(hard_engine(), budget=1.15, policy=policy, topology_states=True)
    outcome = runtime.run(make_task(HARD_GOAL, budget=1.15), max_steps=20)
    topology = outcome["topology"]
    assert topology["budget_guarded"] == 1
    assert topology["path"] == ["solo"]
    assert outcome["critics_spawned"] == 0
    # The run still resolves with the answer in hand.
    assert topology["resolved"] is True
    assert outcome["answer"]


def test_runtime_decomposition_path():
    policy = AdaptivePolicy(uncertainty_threshold=0.5)
    runtime = Runtime(
        MockEngine(fixed_cost=1.0, seed=42),
        budget=50.0,
        policy=policy,
        decomposer=ArithmeticDecomposer(),
        topology_states=True,
    )
    goal = "What is (17 * 23) + (46 * 13)? Reply with just the number."
    outcome = runtime.run(make_task(goal, budget=50.0), max_steps=30)
    topology = outcome["topology"]
    assert topology["path"][0] == "solo"
    assert "decomposition" in topology["path"]
    assert topology["level"] == 4
    assert outcome["decomposed"] is True


class ScriptedEngine(InferenceEngine):
    """Returns canned JSON responses in order, ignoring the prompt."""

    name = "scripted"

    def __init__(self, responses: list[str]):
        self._responses = list(responses)

    def infer(self, prompt, budget=None, response_format=None):
        text = (
            self._responses.pop(0)
            if self._responses
            else '{"action": "ANSWER", "content": "0"}'
        )
        return InferenceResult(
            text=text, stats=StepStats(cost=1.0, total_tokens=10, latency_ms=1.0)
        )


def test_runtime_critic_doubt_climbs_to_ensemble():
    engine = ScriptedEngine(
        [
            # Solver: wrong answer, high uncertainty -> critic.
            '{"action": "ANSWER", "content": "42", "uncertainty": 0.8}',
            # Critic: corrects but reports high uncertainty about its own
            # verdict -> climb to an ensemble seeded with the correction.
            '{"action": "ANSWER", "verdict": "INCORRECT", "correction": "43",'
            ' "uncertainty": 0.9, "confidence": 0.4}',
            # Two ensemble members agree with the correction.
            '{"action": "ANSWER", "content": "43"}',
            '{"action": "ANSWER", "content": "43"}',
        ]
    )
    policy = AdaptivePolicy(uncertainty_threshold=0.5, ensemble_size=3)
    runtime = Runtime(
        engine,
        budget=50.0,
        policy=policy,
        topology_states=True,
        topology_climb=True,
    )
    outcome = runtime.run(make_task("some task", budget=50.0), max_steps=20)
    topology = outcome["topology"]
    assert topology["path"] == ["solo", "critic", "ensemble"]
    assert topology["resolved"] is True
    assert outcome["answer"] == "43"
    assert outcome["ensemble_spawned"] == 2
    # The climb is visible in the escalation log as an ensemble entry.
    assert outcome["escalations"][-1]["mechanism"] == "ensemble"


def test_runtime_without_topology_states_reports_none():
    policy = AdaptivePolicy(uncertainty_threshold=0.5)
    runtime = Runtime(hard_engine(), budget=50.0, policy=policy)
    outcome = runtime.run(make_task(HARD_GOAL, budget=50.0), max_steps=20)
    assert outcome["topology"] is None
