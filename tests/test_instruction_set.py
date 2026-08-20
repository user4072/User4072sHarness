"""Tests for the Section 31 cognitive instruction set."""

from __future__ import annotations

import pytest

from ach.core.agent import Agent
from ach.core.instruction_set import INSTRUCTIONS, CognitiveInstructionSet
from ach.core.runtime import Runtime
from ach.core.task import make_task
from ach.core.types import AgentStatus
from ach.inference.mock import MockEngine
from ach.skills.consolidation import SkillConsolidator
from ach.skills.skill import SkillLibrary


def _runtime(**kwargs) -> Runtime:
    return Runtime(MockEngine(fixed_cost=1.0, seed=42), budget=20.0, **kwargs)


def _agent(runtime: Runtime, agent_id: str = "agent-0", goal: str = "solve it") -> Agent:
    agent = Agent(id=agent_id, goal=goal, engine=runtime.engine)
    runtime.add_agent(agent)
    return agent


def test_instruction_names_match_spec():
    assert INSTRUCTIONS == (
        "SPAWN", "MERGE", "QUERY", "RETRIEVE", "STORE", "SUMMARIZE",
        "COMPRESS", "REFLECT", "BROADCAST", "MESSAGE", "SLEEP", "WAKE",
        "CALL_MODEL", "CALL_TOOL", "CREATE_SKILL", "EXECUTE_SKILL",
        "TERMINATE",
    )


def test_supported_and_unsupported_partition():
    isa = CognitiveInstructionSet(_runtime())
    assert isa.unsupported == ["CALL_TOOL"]
    assert set(isa.supported) == set(INSTRUCTIONS) - {"CALL_TOOL"}


def test_unknown_instruction_rejected():
    isa = CognitiveInstructionSet(_runtime())
    with pytest.raises(ValueError, match="unknown instruction"):
        isa.execute("TELEPORT")


def test_call_tool_declared_but_unimplemented():
    isa = CognitiveInstructionSet(_runtime())
    with pytest.raises(NotImplementedError):
        isa.execute("CALL_TOOL")


def test_lifecycle_instructions():
    runtime = _runtime()
    agent = _agent(runtime)
    isa = CognitiveInstructionSet(runtime)

    isa.execute("SLEEP", agent)
    assert agent.status is AgentStatus.SLEEPING
    isa.execute("WAKE", agent)
    assert agent.status is AgentStatus.ACTIVE

    child = isa.execute("SPAWN", agent, spec={"goal": "subgoal", "suffix": "c1"})
    assert child.id in runtime.agents
    assert child.goal == "subgoal"

    isa.execute("MERGE", agent, other=child)
    assert child.id in agent.state["merged_from"]

    isa.execute("TERMINATE", agent)
    assert agent.status is AgentStatus.TERMINATED


def test_memory_instructions():
    runtime = _runtime()
    agent = _agent(runtime)
    isa = CognitiveInstructionSet(runtime)

    entry = isa.execute(
        "STORE", agent, content="the sky is blue", kind="semantic", importance=0.9
    )
    assert entry.kind == "semantic"
    assert len(runtime.memory) == 1

    hits = isa.execute("QUERY", agent, query="sky blue", k=3)
    assert hits and hits[0].id == entry.id

    view = isa.execute("RETRIEVE", agent, query="sky")
    assert view == ["sky"]

    summary = isa.execute("SUMMARIZE", agent)
    assert summary == {"semantic": 1}


def test_communication_instructions():
    runtime = _runtime()
    sender = _agent(runtime, "s", "goal s")
    receiver = _agent(runtime, "r", "goal r")
    runtime.graph.connect("s", "r")
    isa = CognitiveInstructionSet(runtime)

    message = isa.execute("MESSAGE", sender, to="r", claim="hello")
    assert message.sender == "s"
    assert any(m.claim == "hello" for m in receiver.inbox)

    isa.execute("BROADCAST", sender, claim="to everyone")
    assert any(m.claim == "to everyone" for m in receiver.inbox)


def test_call_model_spends_budget():
    runtime = _runtime()
    isa = CognitiveInstructionSet(runtime)
    before = runtime.budget_pool.remaining
    result = isa.execute("CALL_MODEL", prompt="What is 2 + 2?")
    assert result.text
    assert runtime.budget_pool.remaining < before


def test_compress_returns_hierarchy():
    runtime = _runtime()
    a = _agent(runtime, "a", "shared goal words")
    b = _agent(runtime, "b", "shared goal words")
    runtime.graph.connect("a", "b")
    isa = CognitiveInstructionSet(runtime)
    levels = isa.execute("COMPRESS", max_levels=1)
    assert levels and any(len(cluster.members) == 2 for cluster in levels[0])
    assert a is not None and b is not None


def test_reflect_records_and_reports():
    runtime = _runtime()
    isa = CognitiveInstructionSet(runtime)
    outcome = {"budget_spent": 2.0, "escalations": [], "answer": "42"}
    report = isa.execute("REFLECT", outcome=outcome, quality=1.0)
    assert report.tasks == 1


def test_skill_instructions_require_consolidator():
    runtime = _runtime()
    isa = CognitiveInstructionSet(runtime)
    with pytest.raises(ValueError, match="consolidator"):
        isa.execute("CREATE_SKILL", goal="g", answer="a")

    library = SkillLibrary()
    runtime.consolidator = SkillConsolidator(library, min_repeats=2)
    # A skill is promoted only after two agreeing repeats (Section 14).
    assert isa.execute("CREATE_SKILL", goal="What is 2+2?", answer="4") is None
    skill = isa.execute("CREATE_SKILL", goal="What is 2+2?", answer="4")
    assert skill is not None
    found = isa.execute("EXECUTE_SKILL", goal="What is 2+2?")
    assert found is not None and found.id == skill.id


def test_instructions_run_inside_a_completed_task():
    """The instruction set works against a runtime mid-task, not just bare."""
    runtime = _runtime()
    isa = CognitiveInstructionSet(runtime)
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=5)
    assert outcome["task_state"] == "COMPLETED"
    # REFLECT over the real outcome is the metacognitive use case.
    report = isa.execute("REFLECT", outcome=outcome, quality=1.0)
    assert report.tasks == 1
