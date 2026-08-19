"""Phase 5 tests: decomposition, composition, and merge (Section 21)."""

from __future__ import annotations

from ach.core.decompose import ArithmeticDecomposer
from ach.core.runtime import Runtime
from ach.core.task import make_task
from ach.inference.mock import MockEngine

COMPOUND = "What is (17 * 23) + (46 * 13)? Reply with just the number."


def test_decomposer_splits_compound_goal():
    decomposition = ArithmeticDecomposer().decompose(COMPOUND)
    assert decomposition is not None
    assert decomposition.subgoals == [
        "What is 17 * 23? Reply with just the number.",
        "What is 46 * 13? Reply with just the number.",
    ]
    assert decomposition.combine == "What is {0} + {1}? Reply with just the number."


def test_decomposer_returns_none_for_atomic_goal():
    decomposer = ArithmeticDecomposer()
    assert decomposer.decompose("What is 17 * 23? Reply with just the number.") is None
    assert decomposer.decompose("Summarize this text.") is None


def test_runtime_decomposes_and_composes():
    engine = MockEngine(fixed_cost=1.0, seed=1)
    runtime = Runtime(engine, budget=20.0, decomposer=ArithmeticDecomposer())
    outcome = runtime.run(make_task(COMPOUND, budget=20.0), max_steps=10)

    # 391 + 598 = 989; a single call could only solve the first operation.
    assert outcome["answer"] == "989"
    assert outcome["task_state"] == "COMPLETED"
    assert outcome["decomposed"] is True
    assert outcome["subtasks"] == 2
    # orchestrator + 2 subtasks + composer
    assert outcome["num_agents"] == 4
    events = [e["event"] for e in runtime.trace]
    assert "decompose" in events
    assert "subtask_result" in events
    assert "compose" in events


def test_without_decomposer_compound_task_is_wrong():
    engine = MockEngine(fixed_cost=1.0, seed=1)
    runtime = Runtime(engine, budget=20.0)
    outcome = runtime.run(make_task(COMPOUND, budget=20.0), max_steps=10)

    # The base solver can only handle the first binary operation.
    assert outcome["answer"] == "391"
    assert outcome["decomposed"] is False


def test_composer_records_merge():
    engine = MockEngine(fixed_cost=1.0, seed=1)
    runtime = Runtime(engine, budget=20.0, decomposer=ArithmeticDecomposer())
    runtime.run(make_task(COMPOUND, budget=20.0), max_steps=10)

    composer = runtime.agents["agent-0.composer"]
    assert composer.state["merged_from"] == ["agent-0.s1", "agent-0.s2"]
    assert runtime.graph.neighbors("agent-0") == {
        "agent-0.s1",
        "agent-0.s2",
        "agent-0.composer",
    }


def test_decomposer_passes_atomic_tasks_through():
    engine = MockEngine(fixed_cost=1.0, seed=1)
    runtime = Runtime(engine, budget=20.0, decomposer=ArithmeticDecomposer())
    outcome = runtime.run(
        make_task("What is 6 * 7? Reply with just the number.", budget=20.0), max_steps=10
    )

    assert outcome["answer"] == "42"
    assert outcome["decomposed"] is False
    assert outcome["num_agents"] == 1
