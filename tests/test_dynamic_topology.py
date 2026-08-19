"""Phase 3 tests: dynamic topology (similarity edges, shortcuts, diversity)."""

from __future__ import annotations

from ach.core.agent import Agent, parse_decision
from ach.core.runtime import Runtime
from ach.core.task import make_task
from ach.inference.mock import MockEngine
from ach.topology.graph import AgentGraph
from ach.topology.manager import TopologyManager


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
