"""Phase 2 tests: multiple virtual agents sharing one model.

Covers ensemble escalation (majority vote across parallel solvers) and
inter-agent message routing.
"""

from __future__ import annotations

import pytest

from ach.core.agent import Agent, parse_decision
from ach.core.runtime import AdaptivePolicy, Runtime
from ach.core.task import make_task
from ach.core.types import DecisionKind, StepStats
from ach.inference.base import InferenceEngine, InferenceResult
from ach.inference.mock import MockEngine


class ScriptedEngine(InferenceEngine):
    """Returns a fixed sequence of answers, one per infer() call."""

    name = "scripted"

    def __init__(self, answers: list[str]):
        self.answers = list(answers)
        self.calls = 0
        self.prompts: list[str] = []

    def infer(self, prompt, budget=None, response_format=None):
        self.prompts.append(prompt)
        answer = self.answers[self.calls % len(self.answers)]
        self.calls += 1
        return InferenceResult(text=answer, stats=StepStats(total_tokens=1, cost=1.0))


# -- Ensemble escalation ------------------------------------------------------


def test_ensemble_majority_vote_corrects_wrong_first_answer():
    # First solver is wrong ("5"), the two spawned members answer "4".
    engine = ScriptedEngine(["5", "4", "4"])
    policy = AdaptivePolicy(always_spawn=True, escalation="ensemble", ensemble_size=3)
    runtime = Runtime(engine, budget=20.0, policy=policy)
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    assert outcome["ensemble_spawned"] == 2
    assert outcome["critics_spawned"] == 0
    assert outcome["answer"] == "4"
    assert outcome["task_state"] == "COMPLETED"
    assert outcome["num_agents"] == 3


def test_ensemble_keeps_unanimous_answer():
    engine = ScriptedEngine(["4", "4", "4"])
    policy = AdaptivePolicy(always_spawn=True, escalation="ensemble", ensemble_size=3)
    runtime = Runtime(engine, budget=20.0, policy=policy)
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    assert outcome["answer"] == "4"
    assert outcome["ensemble_spawned"] == 2


def test_ensemble_tie_resolves_to_first_answer():
    # All votes differ; the first vote wins the tie.
    engine = ScriptedEngine(["4", "5", "6"])
    policy = AdaptivePolicy(always_spawn=True, escalation="ensemble", ensemble_size=3)
    runtime = Runtime(engine, budget=20.0, policy=policy)
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    assert outcome["answer"] == "4"


def test_adaptive_ensemble_only_when_uncertain():
    # Calibrated mock: correct answers report uncertainty 0.0 and pass without
    # escalation; wrong answers report high uncertainty and trigger the vote.
    engine = MockEngine(fixed_cost=1.0, solver_error_rate=1.0, uncertainty_mode="calibrated", seed=7)
    policy = AdaptivePolicy(uncertainty_threshold=0.5, escalation="ensemble", ensemble_size=3)
    runtime = Runtime(engine, budget=20.0, policy=policy)
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    assert outcome["ensemble_spawned"] == 2
    assert outcome["task_state"] == "COMPLETED"


def test_low_uncertainty_skips_ensemble():
    engine = MockEngine(fixed_cost=1.0, solver_error_rate=0.0, uncertainty_mode="calibrated", seed=7)
    policy = AdaptivePolicy(uncertainty_threshold=0.5, escalation="ensemble", ensemble_size=3)
    runtime = Runtime(engine, budget=20.0, policy=policy)
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    assert outcome["ensemble_spawned"] == 0
    assert outcome["num_agents"] == 1
    assert outcome["answer"] == "4"


def test_ensemble_members_connected_in_graph():
    engine = ScriptedEngine(["5", "4", "4"])
    policy = AdaptivePolicy(always_spawn=True, escalation="ensemble", ensemble_size=3)
    runtime = Runtime(engine, budget=20.0, policy=policy)
    runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    assert runtime.graph.neighbors("agent-0") == {"agent-0.e2", "agent-0.e3"}


def test_invalid_escalation_rejected():
    with pytest.raises(ValueError):
        AdaptivePolicy(escalation="debate")
    with pytest.raises(ValueError):
        AdaptivePolicy(escalation="ensemble", ensemble_size=1)


# -- Inter-agent messaging ----------------------------------------------------


def test_parse_message_decision_single():
    decision = parse_decision('{"action": "MESSAGE", "to": "b", "content": "hello"}')
    assert decision.kind is DecisionKind.MESSAGE
    assert len(decision.messages) == 1
    assert decision.messages[0].receiver == "b"
    assert decision.messages[0].claim == "hello"
    assert decision.messages[0].sender == ""  # stamped by the runtime


def test_parse_message_decision_list():
    decision = parse_decision(
        '{"action": "MESSAGE", "messages": [{"to": "b", "claim": "x"}, {"to": "c", "claim": "y"}]}'
    )
    assert decision.kind is DecisionKind.MESSAGE
    assert [m.receiver for m in decision.messages] == ["b", "c"]


def test_parse_spawn_decision_spec():
    decision = parse_decision(
        '{"action": "SPAWN", "spec": {"goal": "subtask", "role": "solver"}}'
    )
    assert decision.kind is DecisionKind.SPAWN
    assert decision.spawn_spec["goal"] == "subtask"


def test_message_routed_between_agents():
    # agent-0 sends a message to agent-1, then agent-1 answers. The recipient
    # must see the message in its prompt before it reasons.
    engine = ScriptedEngine(
        [
            '{"action": "MESSAGE", "to": "agent-1", "content": "the answer is 4"}',
            '{"action": "ANSWER", "content": "4"}',
        ]
    )
    runtime = Runtime(engine, budget=20.0)
    runtime.add_agent(Agent(id="agent-1", goal="helper", engine=engine))
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    assert outcome["task_state"] == "COMPLETED"
    assert outcome["answer"] == "4"

    recipient = runtime.agents["agent-1"]
    assert len(recipient.inbox) == 1
    assert recipient.inbox[0].sender == "agent-0"
    assert recipient.inbox[0].claim == "the answer is 4"
    # The message reached the recipient's prompt context.
    assert "the answer is 4" in engine.prompts[-1]
    assert len(runtime.router.delivered) == 1


def test_critic_correction_broadcast_to_neighbors():
    # Local interaction (Section 9.1): when a critic overturns a claim, the
    # correction is broadcast to its graph neighbors (the solver).
    engine = MockEngine(
        fixed_cost=1.0,
        solver_uncertainty=0.9,
        critic_verdict="INCORRECT",
        critic_correction="42",
    )
    runtime = Runtime(engine, budget=10.0, policy=AdaptivePolicy(uncertainty_threshold=0.5))
    outcome = runtime.run(make_task("What is 6 * 7?", budget=10.0), max_steps=10)

    assert outcome["answer"] == "42"
    assert outcome["broadcasts"] == 1
    solver = runtime.agents["agent-0"]
    assert len(solver.inbox) == 1
    assert solver.inbox[0].claim == "Correction: 42"
    events = [e["event"] for e in runtime.trace]
    assert "broadcast" in events


def test_message_broadcast_to_neighbors():
    # agent-0 broadcasts (no receiver) to its graph neighbors.
    engine = ScriptedEngine(
        [
            '{"action": "MESSAGE", "content": "ping"}',
            '{"action": "ANSWER", "content": "done"}',
            '{"action": "ANSWER", "content": "done"}',
        ]
    )
    runtime = Runtime(engine, budget=20.0)
    runtime.add_agent(Agent(id="agent-1", goal="helper", engine=engine))
    runtime.graph.connect("agent-0", "agent-1")
    runtime.run(make_task("task", budget=20.0), max_steps=10)

    assert len(runtime.agents["agent-1"].inbox) == 1
