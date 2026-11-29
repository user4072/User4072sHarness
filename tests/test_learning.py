"""Phase 9 tests: runtime learning over organizational policies."""

from __future__ import annotations

from ach.core.runtime import AdaptivePolicy, Runtime
from ach.core.task import make_task
from ach.inference.mock import MockEngine
from ach.learning.policy_learner import (
    LearnedPolicy,
    PolicyLearner,
    load_policy,
    save_policy,
)
from experiments.benchmark_abc import TASKS, build_difficulty, score


def test_learn_picks_most_efficient_candidate():
    def run_stream(policy):
        if policy.escalation == "critic" and policy.uncertainty_threshold >= 0.7:
            return [({"budget_spent": 1.0}, 1.0)] * 8  # quality 8 at cost 8
        return [({"budget_spent": 2.0}, 1.0)] * 8  # quality 8 at cost 16

    learner = PolicyLearner()
    learned = learner.learn(run_stream)

    assert learned.mechanism == "critic"
    assert learned.threshold == 0.7  # first candidate in the optimal region
    assert learned.training_quality == 8.0
    assert learned.training_cost == 8.0
    assert learned.training_efficiency == 1.0
    assert learned.training_tasks == 8


def test_tie_break_prefers_higher_quality():
    def run_stream(policy):
        if policy.uncertainty_threshold <= 0.3:
            return [({"budget_spent": 1.0}, 1.0)] * 8  # quality 8, cost 8
        return [({"budget_spent": 0.5}, 0.5)] * 8  # quality 4, cost 4

    learner = PolicyLearner()
    learned = learner.learn(run_stream)

    # Both regions have efficiency 1.0; the higher-quality one wins.
    assert learned.training_quality == 8.0
    assert learned.threshold == 0.1


def test_save_and_load_roundtrip(tmp_path):
    policy = LearnedPolicy(
        threshold=0.75,
        mechanism="critic",
        training_efficiency=0.7,
        training_quality=8.0,
        training_cost=11.0,
        training_tasks=8,
    )
    path = str(tmp_path / "policy.json")
    save_policy(policy, path)
    loaded = load_policy(path)

    assert loaded == policy


def test_to_adaptive_policy():
    learned = LearnedPolicy(
        threshold=0.6, mechanism="ensemble", training_efficiency=1.0,
        training_quality=8.0, training_cost=8.0, training_tasks=8,
    )
    policy = learned.to_adaptive_policy(ensemble_size=5)
    assert isinstance(policy, AdaptivePolicy)
    assert policy.uncertainty_threshold == 0.6
    assert policy.escalation == "ensemble"
    assert policy.ensemble_size == 5


def test_learner_discovers_regime_on_miscalibrated_stream():
    # Flat reports: easy tasks say 0.55, hard tasks 0.925. The optimal
    # threshold lies between them; the critic is the reliable mechanism.
    difficulty = build_difficulty(TASKS, hard=0.85, hard_every=3)

    def run_stream(policy):
        pairs = []
        for goal, expected in TASKS:
            engine = MockEngine(
                fixed_cost=1.0,
                solver_error_rate=0.1,
                difficulty=difficulty,
                uncertainty_mode="flat",
                seed=42,
            )
            runtime = Runtime(engine, budget=50.0, policy=policy)
            outcome = runtime.run(make_task(goal, budget=50.0), max_steps=20)
            answer = (outcome.get("answer") or "").strip()
            pairs.append((outcome, score(answer, expected)))
        return pairs

    learner = PolicyLearner(thresholds=(0.5, 0.7, 0.9), mechanisms=("critic", "ensemble"))
    learned = learner.learn(run_stream)

    assert learned.mechanism == "critic"
    assert 0.55 < learned.threshold < 0.925

    # The learned policy beats the naive default on the same stream.
    default_pairs = run_stream(AdaptivePolicy(uncertainty_threshold=0.5))
    default_quality = sum(q for _o, q in default_pairs)
    default_cost = sum(o.get("budget_spent", 0.0) for o, _q in default_pairs)
    assert learned.training_efficiency > default_quality / default_cost
