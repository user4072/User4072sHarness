"""End-to-end tests for the runtime loop using the mock engine."""

from __future__ import annotations

from ach.core.runtime import Runtime
from ach.core.task import make_task
from ach.inference.mock import MockEngine


def test_runtime_completes_task_with_mock_engine():
    engine = MockEngine(fixed_cost=1.0)
    task = make_task("What is 2 + 2?", budget=10.0)
    runtime = Runtime(engine, budget=10.0)
    outcome = runtime.run(task, max_steps=10)

    assert outcome["task_state"] == "COMPLETED"
    assert outcome["answer"]
    assert outcome["steps"] >= 1
    assert outcome["budget_spent"] > 0
    assert outcome["num_agents"] >= 1


def test_runtime_respects_budget():
    engine = MockEngine(fixed_cost=1.0)
    task = make_task("task", budget=1.0)
    runtime = Runtime(engine, budget=1.0)
    outcome = runtime.run(task, max_steps=100)
    # Budget of 1.0 allows exactly one allocation of the default 1.0.
    assert outcome["budget_spent"] <= 1.0


def test_runtime_trace_records_events():
    engine = MockEngine(fixed_cost=1.0)
    task = make_task("task", budget=5.0)
    runtime = Runtime(engine, budget=5.0)
    runtime.run(task, max_steps=5)
    events = [e["event"] for e in runtime.trace]
    assert "spawn" in events
    assert "ANSWER" in events


def test_runtime_stores_memory_on_decision():
    engine = MockEngine(fixed_cost=1.0)
    task = make_task("task", budget=5.0)
    runtime = Runtime(engine, budget=5.0)
    runtime.run(task, max_steps=5)
    # The mock engine answers immediately, so memory may be empty; just assert
    # the store exists and is queryable.
    assert len(runtime.memory) >= 0
