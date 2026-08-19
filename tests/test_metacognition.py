"""Phase 6 tests: metacognition (self-evaluation and threshold adaptation)."""

from __future__ import annotations

import pytest

from ach.core.agent import Agent
from ach.core.metacognition import MetaMonitor
from ach.core.runtime import AdaptivePolicy, Runtime
from ach.core.task import make_task
from ach.core.types import StepStats
from ach.inference.base import InferenceEngine, InferenceResult
from ach.inference.mock import MockEngine
from experiments.v0_benchmark import TASKS, build_difficulty, score


class ScriptedEngine(InferenceEngine):
    name = "scripted"

    def __init__(self, answers: list[str]):
        self.answers = list(answers)
        self.calls = 0

    def infer(self, prompt, budget=None, response_format=None):
        answer = self.answers[self.calls % len(self.answers)]
        self.calls += 1
        return InferenceResult(text=answer, stats=StepStats(total_tokens=1, cost=1.0))


def _outcome(escalations, cost=2.0, quality=1.0, exhausted=False):
    return {
        "budget_spent": cost,
        "budget_exhausted": exhausted,
        "escalations": escalations,
    }


# -- Monitor mechanics ---------------------------------------------------------


def test_suggest_threshold_finds_boundary():
    monitor = MetaMonitor()
    # Low-uncertainty escalations were wasted; high-uncertainty ones helped.
    for _ in range(4):
        monitor.record_run(_outcome([{"uncertainty": 0.52, "overridden": False}]))
    for _ in range(3):
        monitor.record_run(_outcome([{"uncertainty": 0.93, "overridden": True}]))

    suggested = monitor.suggest_threshold()
    assert suggested is not None
    # The boundary must separate the two regimes.
    assert 0.52 < suggested < 0.93


def test_suggest_threshold_none_without_records():
    assert MetaMonitor().suggest_threshold() is None


def test_suggest_threshold_none_when_all_escalations_useful():
    monitor = MetaMonitor()
    for _ in range(3):
        monitor.record_run(_outcome([{"uncertainty": 0.9, "overridden": True}]))
    assert monitor.suggest_threshold() is None


def test_report_aggregates_and_recommends():
    monitor = MetaMonitor()
    for _ in range(4):
        monitor.record_run(_outcome([{"uncertainty": 0.52, "overridden": False}]), quality=1.0)
    for _ in range(3):
        monitor.record_run(_outcome([{"uncertainty": 0.93, "overridden": True}]), quality=1.0)

    report = monitor.report(current_threshold=0.5)
    assert report.tasks == 7
    assert report.escalations == 7
    assert report.useful == 3
    assert report.wasted == 4
    assert report.quality == 7.0
    assert report.cost == pytest.approx(14.0)
    assert report.efficiency == pytest.approx(0.5)
    assert "raise threshold" in report.recommendation


def test_report_no_escalations():
    monitor = MetaMonitor()
    monitor.record_run(_outcome([]), quality=1.0)
    report = monitor.report(current_threshold=0.5)
    assert report.escalations == 0
    assert report.suggested_threshold is None
    assert "keep current policy" in report.recommendation


# -- Runtime escalation log ----------------------------------------------------


def test_runtime_logs_critic_escalation():
    engine = MockEngine(fixed_cost=1.0, solver_error_rate=1.0, uncertainty_mode="calibrated", seed=5)
    runtime = Runtime(engine, budget=20.0, policy=AdaptivePolicy(uncertainty_threshold=0.5))
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    assert len(outcome["escalations"]) == 1
    entry = outcome["escalations"][0]
    assert entry["mechanism"] == "critic"
    assert entry["overridden"] is True
    assert entry["uncertainty"] in (0.7, 0.8)


def test_runtime_logs_wasted_critic_escalation():
    engine = MockEngine(fixed_cost=1.0, solver_uncertainty=0.9, critic_verdict="CORRECT")
    runtime = Runtime(engine, budget=20.0, policy=AdaptivePolicy(uncertainty_threshold=0.5))
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    assert len(outcome["escalations"]) == 1
    assert outcome["escalations"][0]["overridden"] is False


def test_runtime_logs_ensemble_override():
    engine = ScriptedEngine(["5", "4", "4"])
    policy = AdaptivePolicy(always_spawn=True, escalation="ensemble", ensemble_size=3)
    runtime = Runtime(engine, budget=20.0, policy=policy)
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    assert len(outcome["escalations"]) == 1
    entry = outcome["escalations"][0]
    assert entry["mechanism"] == "ensemble"
    assert entry["overridden"] is True  # majority "4" replaced first vote "5"


# -- End-to-end adaptation -----------------------------------------------------


def test_monitor_discovers_threshold_from_miscalibrated_stream():
    # Flat (miscalibrated) reports: easy tasks say 0.55, hard tasks 0.925.
    difficulty = build_difficulty(TASKS, hard=0.85, hard_every=3)
    monitor = MetaMonitor()
    for goal, expected in TASKS:
        engine = MockEngine(
            fixed_cost=1.0,
            solver_error_rate=0.1,
            difficulty=difficulty,
            uncertainty_mode="flat",
            seed=42,
        )
        runtime = Runtime(engine, budget=50.0, policy=AdaptivePolicy(uncertainty_threshold=0.5))
        outcome = runtime.run(make_task(goal, budget=50.0), max_steps=20)
        monitor.record_run(outcome, score((outcome.get("answer") or "").strip(), expected))

    suggested = monitor.suggest_threshold()
    assert suggested is not None
    # Above the easy-task report (stop wasting verification there), below the
    # hard-task report (keep catching hard errors).
    assert 0.55 < suggested < 0.925
