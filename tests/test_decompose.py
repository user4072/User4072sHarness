"""Phase 5 tests: decomposition, composition, and merge (Section 21)."""

from __future__ import annotations

import pytest

from ach.core.decompose import (
    ArithmeticDecomposer,
    ModelDecomposer,
    parse_decomposition,
)
from ach.core.runtime import Runtime
from ach.core.task import make_task
from ach.core.types import StepStats
from ach.inference.base import InferenceEngine, InferenceResult
from ach.inference.mock import MockEngine

COMPOUND = "What is (17 * 23) + (46 * 13)? Reply with just the number."


class ScriptedEngine(InferenceEngine):
    """Returns a fixed sequence of answers, one per infer() call."""

    name = "scripted"

    def __init__(self, answers: list[str], cost: float = 1.0):
        self.answers = list(answers)
        self.cost = cost
        self.calls = 0
        self.prompts: list[str] = []

    def infer(self, prompt, budget=None, response_format=None):
        self.prompts.append(prompt)
        answer = self.answers[self.calls % len(self.answers)]
        self.calls += 1
        return InferenceResult(text=answer, stats=StepStats(total_tokens=1, cost=self.cost))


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


# -- model-driven decomposer ------------------------------------------

MODEL_REPLY = (
    '{"subgoals": ["What is 17 * 23? Reply with just the number.", '
    '"What is 46 * 13? Reply with just the number."], '
    '"combine": "What is {0} + {1}? Reply with just the number."}'
)


def test_parse_decomposition_valid():
    decomposition = parse_decomposition(MODEL_REPLY)
    assert decomposition is not None
    assert decomposition.subgoals == [
        "What is 17 * 23? Reply with just the number.",
        "What is 46 * 13? Reply with just the number.",
    ]
    assert decomposition.combine == "What is {0} + {1}? Reply with just the number."


def test_parse_decomposition_tolerates_fences_and_prose():
    text = f"Here is my plan:\n```json\n{MODEL_REPLY}\n```\nThat's the split."
    assert parse_decomposition(text) is not None


def test_parse_decomposition_atomic_reply():
    assert parse_decomposition('{"subgoals": []}') is None
    assert parse_decomposition("{}") is None


@pytest.mark.parametrize(
    "text",
    [
        "no json here at all",
        "",
        '{"subgoals": "not a list"}',
        '{"subgoals": ["only one"], "combine": "{0}"}',  # needs >= 2
        '{"subgoals": ["a", "b", "c", "d", "e"], "combine": "{0}{1}{2}{3}{4}"}',  # > 4
        '{"subgoals": ["a", ""], "combine": "{0} {1}"}',  # empty subgoal
        '{"subgoals": ["a", 5], "combine": "{0} {1}"}',  # non-string subgoal
        '{"subgoals": ["a", "b"], "combine": "no placeholders"}',
        '{"subgoals": ["a", "b"], "combine": "{0} only"}',  # missing {1}
        '{"subgoals": ["a", "b"]}',  # missing combine
        '{"subgoals": ["a", "b"], "combine": ""}',
        '{broken json',
    ],
)
def test_parse_decomposition_rejects_invalid(text):
    assert parse_decomposition(text) is None


def test_model_decomposer_uses_engine_and_reports_cost():
    engine = ScriptedEngine([MODEL_REPLY], cost=0.7)
    decomposer = ModelDecomposer(engine)
    decomposition = decomposer.decompose("Plan a two-step research task.")

    assert decomposition is not None
    assert len(decomposition.subgoals) == 2
    assert engine.calls == 1
    assert decomposer.last_cost == pytest.approx(0.7)
    assert "Plan a two-step research task." in engine.prompts[0]


def test_model_decomposer_fallback_short_circuits_engine():
    engine = ScriptedEngine([MODEL_REPLY])
    decomposer = ModelDecomposer(engine, fallback=ArithmeticDecomposer())
    decomposition = decomposer.decompose(COMPOUND)

    assert decomposition is not None
    assert decomposition.combine == "What is {0} + {1}? Reply with just the number."
    assert engine.calls == 0  # the rule matched; no planning call spent
    assert decomposer.last_cost == 0.0


def test_model_decomposer_invalid_reply_returns_none_but_costs():
    engine = ScriptedEngine(["I cannot decide, this is hard."])
    decomposer = ModelDecomposer(engine)
    assert decomposer.decompose("Do something vague.") is None
    assert engine.calls == 1
    assert decomposer.last_cost == pytest.approx(1.0)


def test_model_decomposer_validation_bounds():
    engine = ScriptedEngine([MODEL_REPLY])
    with pytest.raises(ValueError):
        ModelDecomposer(engine, max_subgoals=1)
    with pytest.raises(ValueError):
        ModelDecomposer(engine, budget=0.0)


def test_runtime_with_model_decomposer_charges_planning_call():
    # First call answers the planning prompt, then the two subtasks, then
    # the composer.
    engine = ScriptedEngine([MODEL_REPLY, "391", "598", "989"], cost=1.0)
    runtime = Runtime(engine, budget=20.0, decomposer=ModelDecomposer(engine))
    outcome = runtime.run(make_task("Some compound task", budget=20.0), max_steps=10)

    assert outcome["answer"] == "989"
    assert outcome["decomposed"] is True
    assert outcome["subtasks"] == 2
    # planning call + 3 solving steps, all at cost 1.0
    assert outcome["budget_spent"] == pytest.approx(4.0)
    events = [e["event"] for e in runtime.trace]
    assert "decompose_cost" in events


def test_runtime_model_decomposer_atomic_goal_solves_directly():
    engine = ScriptedEngine(['{"subgoals": []}', "42"], cost=1.0)
    runtime = Runtime(engine, budget=20.0, decomposer=ModelDecomposer(engine))
    outcome = runtime.run(make_task("What is 6 * 7?", budget=20.0), max_steps=10)

    assert outcome["answer"] == "42"
    assert outcome["decomposed"] is False
    assert outcome["num_agents"] == 1
    assert outcome["budget_spent"] == pytest.approx(2.0)  # planning + one step
