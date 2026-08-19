"""Phase 4 tests: budget-aware scheduling and resource allocation."""

from __future__ import annotations

from ach.core.agent import Agent
from ach.core.runtime import AdaptivePolicy, Runtime
from ach.core.task import make_task
from ach.core.types import AgentStatus, StepStats
from ach.inference.base import InferenceEngine, InferenceResult
from ach.inference.mock import MockEngine
from ach.scheduling.priority import uncertainty_priority
from ach.scheduling.scheduler import Scheduler


class ScriptedEngine(InferenceEngine):
    """Returns a fixed sequence of answers, one per infer() call."""

    name = "scripted"

    def __init__(self, answers: list[str]):
        self.answers = list(answers)
        self.calls = 0

    def infer(self, prompt, budget=None, response_format=None):
        answer = self.answers[self.calls % len(self.answers)]
        self.calls += 1
        return InferenceResult(text=answer, stats=StepStats(total_tokens=1, cost=1.0))


def _agent(agent_id: str, uncertainty: float | None = None) -> Agent:
    agent = Agent(id=agent_id, goal="g", engine=MockEngine())
    if uncertainty is not None:
        agent.state["uncertainty"] = uncertainty
    return agent


# -- Scheduler -----------------------------------------------------------------


def test_scheduler_default_keeps_insertion_order():
    scheduler = Scheduler()
    agents = [_agent("a"), _agent("b"), _agent("c")]
    assert [a.id for a in scheduler.select_agents(agents)] == ["a", "b", "c"]


def test_scheduler_orders_by_priority():
    scheduler = Scheduler(priority=uncertainty_priority)
    agents = [_agent("a", 0.1), _agent("b", 0.9), _agent("c", 0.5)]
    assert [a.id for a in scheduler.select_agents(agents)] == ["b", "c", "a"]


def test_scheduler_priority_stable_on_ties():
    scheduler = Scheduler(priority=uncertainty_priority)
    agents = [_agent("a", 0.5), _agent("b"), _agent("c", 0.5)]
    # Equal priorities keep insertion order; unmeasured agents rank lowest.
    assert [a.id for a in scheduler.select_agents(agents)] == ["a", "c", "b"]


def test_scheduler_skips_inactive_agents():
    scheduler = Scheduler(priority=uncertainty_priority)
    busy = _agent("b", 0.9)
    busy.status = AgentStatus.WAITING
    agents = [_agent("a", 0.1), busy]
    assert [a.id for a in scheduler.select_agents(agents)] == ["a"]


def test_uncertainty_priority_unmeasured_is_zero():
    assert uncertainty_priority(_agent("a")) == 0.0
    assert uncertainty_priority(_agent("a", 0.7)) == 0.7


# -- Runtime integration -------------------------------------------------------


def test_priority_decides_who_answers_first():
    # All three agents could answer; the highest-priority one runs first and
    # completes the task before the others get any budget.
    engine = ScriptedEngine(["9", "8", "7"])
    runtime = Runtime(engine, budget=20.0, priority=uncertainty_priority)
    runtime.add_agent(_agent_with(engine, "agent-1", 0.9))
    runtime.add_agent(_agent_with(engine, "agent-2", 0.5))
    outcome = runtime.run(make_task("task", budget=20.0), max_steps=10)

    assert outcome["task_state"] == "COMPLETED"
    assert len(runtime.agents["agent-1"].history) == 1
    assert len(runtime.agents["agent-2"].history) == 0
    assert len(runtime.agents["agent-0"].history) == 0


def test_without_priority_insertion_order_wins():
    engine = ScriptedEngine(["9", "8", "7"])
    runtime = Runtime(engine, budget=20.0)
    runtime.add_agent(_agent_with(engine, "agent-1", 0.9))
    outcome = runtime.run(make_task("task", budget=20.0), max_steps=10)

    assert outcome["task_state"] == "COMPLETED"
    assert len(runtime.agents["agent-0"].history) == 1
    assert len(runtime.agents["agent-1"].history) == 0


def test_scarce_budget_goes_to_high_priority_agents():
    # Budget allows exactly two allocations. agent-1 (uncertain) spends the
    # first on a CONTINUE, agent-2 spends the second on the ANSWER, and
    # agent-0 (unmeasured, lowest priority) never runs.
    engine = ScriptedEngine(
        ['{"action": "CONTINUE"}', '{"action": "ANSWER", "content": "done"}']
    )
    runtime = Runtime(engine, budget=2.0, priority=uncertainty_priority)
    runtime.add_agent(_agent_with(engine, "agent-1", 0.9))
    runtime.add_agent(_agent_with(engine, "agent-2", 0.5))
    outcome = runtime.run(make_task("task", budget=2.0), max_steps=10)

    assert outcome["task_state"] == "COMPLETED"
    assert outcome["answer"] == "done"
    assert outcome["budget_exhausted"] is True
    assert len(runtime.agents["agent-1"].history) == 1
    assert len(runtime.agents["agent-2"].history) == 1
    assert len(runtime.agents["agent-0"].history) == 0


def test_runtime_records_measured_uncertainty():
    engine = MockEngine(fixed_cost=1.0, solver_error_rate=1.0, uncertainty_mode="calibrated", seed=5)
    policy = AdaptivePolicy(uncertainty_threshold=0.5)
    runtime = Runtime(engine, budget=20.0, policy=policy)
    runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    measured = runtime.agents["agent-0"].state.get("uncertainty")
    assert measured in (0.7, 0.8)


def _agent_with(engine, agent_id: str, uncertainty: float) -> Agent:
    agent = Agent(id=agent_id, goal="g", engine=engine)
    agent.state["uncertainty"] = uncertainty
    return agent
