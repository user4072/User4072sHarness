"""Tests for Section 27 agent death (ach.core.lifecycle + runtime hook)."""

from __future__ import annotations

import json
import re

from ach.core.agent import Agent
from ach.core.lifecycle import LifecyclePolicy, reap
from ach.core.runtime import Runtime
from ach.core.task import make_task
from ach.core.types import AgentStatus, Decision, DecisionKind, StepStats
from ach.core.uncertainty import normalize_answer
from ach.inference.base import InferenceEngine, InferenceResult
from ach.topology.graph import AgentGraph


class _NullEngine(InferenceEngine):
    name = "null"

    def infer(self, prompt, budget=None, response_format=None):
        return InferenceResult(text="{}", stats=StepStats(total_tokens=1, cost=1.0))


def _agent(agent_id: str, goal: str = "goal", answer: str | None = None, stalls: int = 0):
    agent = Agent(id=agent_id, goal=goal, engine=_NullEngine())
    for _ in range(stalls):
        agent.history.append(Decision(kind=DecisionKind.CONTINUE))
    if answer is not None:
        agent.history.append(Decision(kind=DecisionKind.ANSWER, content=answer))
    return agent


# -- unit: the five criteria -------------------------------------------------


def test_task_complete_terminates_everyone():
    agents = {"a": _agent("a"), "b": _agent("b")}
    deaths = reap(agents, task_complete=True)
    assert sorted(deaths) == [("a", "complete"), ("b", "complete")]
    assert agents == {}


def test_low_utility_after_max_stall():
    agents = {"a": _agent("a", stalls=4)}
    deaths = reap(agents, policy=LifecyclePolicy(max_stall=3))
    assert deaths == [("a", "low_utility")]
    # Exactly at the limit the agent still lives.
    agents = {"a": _agent("a", stalls=3)}
    assert reap(agents, policy=LifecyclePolicy(max_stall=3)) == []


def test_budget_criterion_honors_agent_cap_and_policy_cap():
    stalled = _agent("a", stalls=1)
    stalled.state["lifetime_budget"] = 2.0
    stalled.state["budget_spent"] = 2.0
    deaths = reap({"a": stalled}, policy=LifecyclePolicy(max_stall=99))
    assert deaths == [("a", "budget")]

    # No own cap: the policy default applies.
    plain = _agent("b", stalls=1)
    plain.state["budget_spent"] = 5.0
    deaths = reap({"b": plain}, policy=LifecyclePolicy(max_stall=99, lifetime_budget=5.0))
    assert deaths == [("b", "budget")]

    # No cap anywhere: uncapped.
    free = _agent("c", stalls=1)
    free.state["budget_spent"] = 50.0
    assert reap({"c": free}, policy=LifecyclePolicy(max_stall=99)) == []


def test_duplicate_agent_dies_keeper_survives():
    keeper = _agent("a", goal="same goal", answer="42")
    twin = _agent("b", goal="same goal", answer="42")
    different = _agent("c", goal="same goal", answer="43")
    agents = {"a": keeper, "b": twin, "c": different}
    deaths = reap(agents)
    assert deaths == [("b", "duplicate")]
    assert set(agents) == {"a", "c"}


def test_consolidated_when_skill_already_carries_answer():
    class _Consolidator:
        def lookup(self, goal):
            return object() if goal == "known" else None

    done = _agent("a", goal="known", answer="42")
    fresh = _agent("b", goal="unknown", answer="42")
    agents = {"a": done, "b": fresh}
    deaths = reap(agents, consolidator=_Consolidator())
    assert deaths == [("a", "consolidated")]
    assert set(agents) == {"b"}


def test_protected_agent_survives_stall_but_not_completion():
    agent = _agent("primary", stalls=10)
    deaths = reap({"primary": agent}, protected=frozenset({"primary"}))
    assert deaths == []
    assert agent.status is AgentStatus.ACTIVE
    deaths = reap({"primary": agent}, task_complete=True, protected=frozenset({"primary"}))
    assert deaths == [("primary", "complete")]


def test_acting_agent_is_exempt_until_next_pass():
    agent = _agent("a", stalls=10)
    assert reap({"a": agent}, acting=frozenset({"a"})) == []
    assert agent.status is AgentStatus.ACTIVE


def test_remove_false_keeps_registry_for_accounting():
    agent = _agent("a", stalls=10)
    deaths = reap({"a": agent}, remove=False)
    assert deaths == [("a", "low_utility")]
    assert agent.status is AgentStatus.TERMINATED


def test_reaped_agent_leaves_the_graph():
    graph = AgentGraph()
    dead = _agent("a", stalls=10)
    alive = _agent("b")
    graph.add_node("a")
    graph.add_node("b")
    graph.connect("a", "b")
    reap({"a": dead, "b": alive}, graph)
    assert graph.neighbors("b") == set()
    assert "a" not in graph.nodes()


# -- integration: the runtime hook -------------------------------------------


class StallEngine(InferenceEngine):
    """agent-0 answers after ``stalls`` calls; helpers stall forever."""

    name = "stall"

    def __init__(self, answer: str, stalls: int):
        self.answer = answer
        self.stalls = stalls
        self.calls: dict[str, int] = {}

    def infer(self, prompt, budget=None, response_format=None):
        match = re.search(r"You are agent (\S+?)\.", prompt)
        agent_id = match.group(1) if match else ""
        self.calls[agent_id] = self.calls.get(agent_id, 0) + 1
        if agent_id == "agent-0" and self.calls[agent_id] > self.stalls:
            text = json.dumps({"action": "ANSWER", "content": self.answer})
        else:
            text = json.dumps({"action": "CONTINUE"})
        return InferenceResult(text=text, stats=StepStats(total_tokens=1, cost=1.0))


def _run(goal: str, lifecycle: LifecyclePolicy | None) -> dict:
    engine = StallEngine(answer="391", stalls=5)
    runtime = Runtime(engine, budget=30.0, lifecycle=lifecycle)
    for index in range(1, 4):
        runtime.add_agent(Agent(id=f"helper-{index}", goal=f"helper {index}", engine=engine))
    return runtime.run(make_task(goal, budget=30.0), max_steps=40)


def test_lifecycle_reaps_stalled_helpers_and_saves_budget():
    plain = _run("What is 17 * 23?", lifecycle=None)
    reaped = _run("What is 17 * 23?", lifecycle=LifecyclePolicy(max_stall=2))

    assert plain["answer"] == reaped["answer"] == "391"
    assert plain["task_state"] == reaped["task_state"] == "COMPLETED"
    assert plain["deaths"] == 0 and plain["death_log"] == []
    # Three stalled helpers die of low utility; the solver completes the task.
    reasons = dict(reaped["death_log"])
    assert reasons["agent-0"] == "complete"
    assert all(reasons[f"helper-{i}"] == "low_utility" for i in range(1, 4))
    assert reaped["budget_spent"] < plain["budget_spent"]


def test_lifecycle_keeps_answer_source_alive():
    # Even with an aggressive policy the primary solver is protected from
    # low-utility death, so the run still ends with its answer.
    outcome = _run("What is 17 * 23?", lifecycle=LifecyclePolicy(max_stall=0))
    assert outcome["answer"] == "391"
    assert outcome["task_state"] == "COMPLETED"


def test_v11_experiment_lifecycle_saves_budget():
    from experiments.v11_lifecycle import run_task

    goal, expected = "What is 17 * 23? Reply with just the number.", "391"
    plain = run_task(goal, expected, lifecycle=None, helpers=3)
    reaped = run_task(goal, expected, lifecycle=LifecyclePolicy(max_stall=2), helpers=3)
    assert plain["quality"] == reaped["quality"] == 1.0
    assert reaped["cost"] < plain["cost"]
    reasons = {reason for _agent_id, reason in reaped["death_log"]}
    assert "low_utility" in reasons and "complete" in reasons
