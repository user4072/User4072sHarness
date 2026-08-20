"""Phase 3 tests: dynamic topology (similarity edges, shortcuts, diversity)."""

from __future__ import annotations

import random

import pytest

from ach.core.agent import Agent, parse_decision
from ach.core.runtime import Runtime
from ach.core.task import make_task
from ach.core.types import Decision, DecisionKind
from ach.inference.mock import MockEngine
from ach.topology.graph import AgentGraph
from ach.topology.manager import (
    TopologyManager,
    novelty_shortcut,
    uncertainty_shortcut,
)


def _agent(agent_id: str, goal: str) -> Agent:
    return Agent(id=agent_id, goal=goal, engine=MockEngine())


def test_similarity_edge_created_between_similar_agents():
    graph = AgentGraph()
    manager = TopologyManager(graph, similarity_threshold=0.3, shortcut_probability=0.0)
    agents = {
        "a": _agent("a", "compute the total sum"),
        "b": _agent("b", "compute the total sum"),
    }
    for agent in agents.values():
        graph.add_node(agent.id)

    changes = manager.rewire(agents)

    assert ("similarity", "a", "b") in changes
    assert graph.neighbors("a") == {"b"}
    assert frozenset(("a", "b")) in manager.similarity_edges


def test_dissimilar_agents_stay_disconnected():
    graph = AgentGraph()
    manager = TopologyManager(graph, similarity_threshold=0.3, shortcut_probability=0.0)
    agents = {
        "a": _agent("a", "alpha beta gamma"),
        "b": _agent("b", "one two three"),
    }
    for agent in agents.values():
        graph.add_node(agent.id)

    changes = manager.rewire(agents)

    assert changes == []
    assert graph.edge_count() == 0


def test_similarity_edge_pruned_when_agents_drift_apart():
    graph = AgentGraph()
    manager = TopologyManager(graph, similarity_threshold=0.3, shortcut_probability=0.0)
    agents = {
        "a": _agent("a", "shared goal words"),
        "b": _agent("b", "shared goal words"),
    }
    for agent in agents.values():
        graph.add_node(agent.id)
    manager.rewire(agents)
    assert graph.neighbors("a") == {"b"}

    # The agents drift apart: different goals, non-overlapping latest answers.
    agents["a"].goal = "alpha unique one"
    agents["b"].goal = "beta distinct two"
    agents["a"].history.append(parse_decision('{"action":"ANSWER","content":"red"}'))
    agents["b"].history.append(parse_decision('{"action":"ANSWER","content":"blue"}'))

    changes = manager.rewire(agents)

    assert ("prune", "a", "b") in changes
    assert graph.edge_count() == 0
    assert frozenset(("a", "b")) not in manager.similarity_edges


def test_shortcut_adds_random_edge():
    graph = AgentGraph()
    manager = TopologyManager(
        graph, similarity_threshold=0.99, shortcut_probability=1.0, seed=1
    )
    agents = {
        "a": _agent("a", "alpha one"),
        "b": _agent("b", "beta two"),
        "c": _agent("c", "gamma three"),
    }
    for agent in agents.values():
        graph.add_node(agent.id)

    changes = manager.rewire(agents)

    shortcuts = [c for c in changes if c[0] == "shortcut"]
    assert len(shortcuts) == 1
    assert graph.edge_count() == 1


def _answered(agent_id: str, goal: str, answer: str | None = None) -> Agent:
    agent = _agent(agent_id, goal)
    if answer is not None:
        agent.history.append(Decision(kind=DecisionKind.ANSWER, content=answer))
    return agent


def test_uncertainty_shortcut_targets_most_uncertain_agent():
    agents = {
        "a": _agent("a", "goal a"),
        "b": _agent("b", "goal b"),
        "c": _agent("c", "goal c"),
    }
    agents["a"].state["uncertainty"] = 0.1
    agents["b"].state["uncertainty"] = 0.9
    agents["c"].state["uncertainty"] = 0.2
    ids = sorted(agents)
    for seed in range(10):
        pair = uncertainty_shortcut(ids, agents, random.Random(seed))
        assert pair is not None and "b" in pair


def test_uncertainty_shortcut_falls_back_without_signal():
    agents = {"a": _agent("a", "goal a"), "b": _agent("b", "goal b")}
    pair = uncertainty_shortcut(sorted(agents), agents, random.Random(0))
    assert pair is not None and set(pair) == {"a", "b"}


def test_novelty_shortcut_targets_rarest_answer():
    agents = {
        "a": _answered("a", "goal a", "42"),
        "b": _answered("b", "goal b", "42"),
        "c": _answered("c", "goal c", "37"),
    }
    ids = sorted(agents)
    for seed in range(10):
        pair = novelty_shortcut(ids, agents, random.Random(seed))
        assert pair is not None and "c" in pair


def test_novelty_shortcut_falls_back_without_answers():
    agents = {"a": _agent("a", "goal a"), "b": _agent("b", "goal b")}
    pair = novelty_shortcut(sorted(agents), agents, random.Random(0))
    assert pair is not None and set(pair) == {"a", "b"}


def test_manager_uses_pluggable_shortcut_source():
    graph = AgentGraph()
    manager = TopologyManager(
        graph,
        similarity_threshold=0.99,
        shortcut_probability=1.0,
        seed=1,
        shortcut="uncertainty",
    )
    agents = {
        "a": _agent("a", "alpha one"),
        "b": _agent("b", "beta two"),
        "c": _agent("c", "gamma three"),
    }
    agents["c"].state["uncertainty"] = 0.95
    for agent in agents.values():
        graph.add_node(agent.id)

    changes = manager.rewire(agents)

    shortcuts = [c for c in changes if c[0] == "shortcut"]
    assert len(shortcuts) == 1
    assert "c" in shortcuts[0]


def test_unknown_shortcut_name_rejected():
    with pytest.raises(ValueError, match="unknown shortcut source"):
        TopologyManager(AgentGraph(), shortcut="goal-driven")


def test_runtime_accepts_named_shortcut_source():
    engine = MockEngine(fixed_cost=1.0, seed=42)
    runtime = Runtime(
        engine,
        budget=10.0,
        rewire_every=1,
        shortcut_probability=1.0,
        shortcut="novelty",
    )
    outcome = runtime.run(make_task("What is 2 + 2?", budget=10.0), max_steps=5)
    assert outcome["task_state"] == "COMPLETED"


def test_diversity_measures_distinct_answers():
    graph = AgentGraph()
    manager = TopologyManager(graph)
    same = {
        "a": _agent("a", "g"),
        "b": _agent("b", "g"),
    }
    for agent in same.values():
        agent.history.append(parse_decision('{"action":"ANSWER","content":"42"}'))
    assert manager.diversity(same) == 0.0  # identical answers

    same["b"].history.append(parse_decision('{"action":"ANSWER","content":"43"}'))
    assert manager.diversity(same) == 1.0  # 2 distinct of 2 answers

    assert manager.diversity({}) == 0.0


def test_runtime_rewires_when_enabled():
    engine = MockEngine(fixed_cost=1.0)
    runtime = Runtime(
        engine,
        budget=20.0,
        rewire_every=1,
        similarity_threshold=0.3,
        shortcut_probability=0.0,
    )
    # A pre-registered helper with the same goal gains a similarity edge.
    helper = Agent(id="agent-1", goal="What is 2 + 2? Reply with just the number.", engine=engine)
    runtime.add_agent(helper)
    outcome = runtime.run(
        make_task("What is 2 + 2? Reply with just the number.", budget=20.0), max_steps=10
    )

    assert outcome["task_state"] == "COMPLETED"
    assert outcome["rewires"] >= 1
    assert "agent-1" in runtime.graph.neighbors("agent-0")
    events = [e["event"] for e in runtime.trace]
    assert "rewire_similarity" in events


def test_runtime_topology_disabled_by_default():
    engine = MockEngine(fixed_cost=1.0)
    runtime = Runtime(engine, budget=20.0)
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    assert outcome["rewires"] == 0
    assert runtime.topology is None


def test_rewire_is_incremental_for_unchanged_agents(monkeypatch):
    import ach.topology.manager as manager_module

    calls = {"n": 0}
    real = manager_module.similarity

    def counting(a, b):
        calls["n"] += 1
        return real(a, b)

    monkeypatch.setattr(manager_module, "similarity", counting)

    graph = AgentGraph()
    manager = TopologyManager(graph, similarity_threshold=0.3, shortcut_probability=0.0)
    agents = {
        "a": _agent("a", "alpha one"),
        "b": _agent("b", "beta two"),
        "c": _agent("c", "gamma three"),
    }
    for agent in agents.values():
        graph.add_node(agent.id)

    manager.rewire(agents)  # first pass evaluates all 3 pairs
    assert calls["n"] == 3
    manager.rewire(agents)  # nothing changed: no pair re-evaluated
    assert calls["n"] == 3

    # One agent changes: only its 2 pairs are re-evaluated.
    agents["a"].history.append(parse_decision('{"action":"ANSWER","content":"delta"}'))
    manager.rewire(agents)
    assert calls["n"] == 5


def test_rewire_reevaluates_pairs_when_agents_converge():
    graph = AgentGraph()
    manager = TopologyManager(graph, similarity_threshold=0.3, shortcut_probability=0.0)
    agents = {
        "a": _agent("a", "alpha one"),
        "b": _agent("b", "beta two"),
    }
    for agent in agents.values():
        graph.add_node(agent.id)
    assert manager.rewire(agents) == []

    # Both agents converge on the same answer: the pair is re-evaluated and
    # the similarity edge forms even though both agents are "old".
    for agent in agents.values():
        agent.history.append(parse_decision('{"action":"ANSWER","content":"the answer is 42"}'))
    changes = manager.rewire(agents)

    assert ("similarity", "a", "b") in changes
    assert graph.neighbors("a") == {"b"}


def test_rewire_prunes_edge_when_agent_leaves():
    graph = AgentGraph()
    manager = TopologyManager(graph, similarity_threshold=0.3, shortcut_probability=0.0)
    agents = {
        "a": _agent("a", "shared goal words"),
        "b": _agent("b", "shared goal words"),
    }
    for agent in agents.values():
        graph.add_node(agent.id)
    manager.rewire(agents)
    assert graph.neighbors("a") == {"b"}

    changes = manager.rewire({"a": agents["a"]})

    assert ("prune", "a", "b") in changes
    assert frozenset(("a", "b")) not in manager.similarity_edges
    assert graph.neighbors("a") == set()
