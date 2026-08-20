"""Tests for the Section 39 graph-cellular-automaton framing."""

from __future__ import annotations

import pytest

from ach.core.agent import Agent
from ach.core.types import AgentStatus, Decision, DecisionKind
from ach.inference.mock import MockEngine
from ach.topology.cellular import (
    CellView,
    diffusion,
    snapshot,
    synchronous_step,
    transition,
)
from ach.topology.graph import AgentGraph
from ach.topology.manager import TopologyManager


def make_agent(agent_id: str, goal: str, **state) -> Agent:
    agent = Agent(id=agent_id, goal=goal, engine=MockEngine())
    agent.state.update(state)
    return agent


def line_graph():
    """a -- b -- c with activations 1.0, 0.0, 0.0."""
    graph = AgentGraph()
    agents = {
        "a": make_agent("a", "forecast tomorrow rainfall", activation=1.0),
        "b": make_agent("b", "bake sourdough bread", activation=0.0),
        "c": make_agent("c", "tune piano strings", activation=0.0),
    }
    graph.connect("a", "b")
    graph.connect("b", "c")
    return graph, agents


def test_snapshot_captures_extended_node():
    graph, agents = line_graph()
    views = snapshot(graph, agents, {frozenset(("a", "b"))})
    cell = views["a"]
    assert isinstance(cell, CellView)
    assert cell.agent_id == "a"
    assert cell.goal == "forecast tomorrow rainfall"
    assert cell.status == AgentStatus.ACTIVE.value
    assert cell.state["activation"] == 1.0
    assert cell.neighbors == ("b",)
    assert cell.similarity_links == ("b",)
    # b sees both neighbors; only the a-b link is a similarity link.
    assert views["b"].neighbors == ("a", "c")
    assert views["b"].similarity_links == ("a",)


def test_snapshot_is_frozen():
    graph, agents = line_graph()
    views = snapshot(graph, agents)
    agents["a"].state["activation"] = 99.0
    agents["a"].memory_view.append("late memory")
    graph.disconnect("a", "b")
    assert views["a"].state["activation"] == 1.0
    assert views["a"].memory == ()
    assert views["a"].neighbors == ("b",)


def test_synchronous_step_uses_frozen_neighborhood():
    """All cells update from the same snapshot: b sees a=1.0, not a's new value."""
    graph, agents = line_graph()

    def rule(cell: CellView, neighbors: list[CellView]):
        # a jumps to 100 first in sorted order; a synchronous update must not
        # leak that into b's computation within the same transition.
        if cell.agent_id == "a":
            return {"activation": 100.0}
        values = [n.state.get("activation", 0.0) for n in neighbors]
        return {"activation": sum(values) / len(values)} if values else {}

    updates = synchronous_step(graph, agents, rule)
    assert updates["a"] == {"activation": 100.0}
    # b averaged the frozen values of a (1.0) and c (0.0).
    assert updates["b"]["activation"] == pytest.approx(0.5)
    assert agents["b"].state["activation"] == pytest.approx(0.5)
    assert agents["a"].state["activation"] == 100.0


def test_synchronous_step_is_deterministic():
    def run():
        graph, agents = line_graph()
        synchronous_step(graph, agents, diffusion("activation"))
        return {aid: agent.state["activation"] for aid, agent in agents.items()}

    assert run() == run()


def test_diffusion_blends_with_neighborhood():
    graph, agents = line_graph()
    updates = synchronous_step(graph, agents, diffusion("activation", rate=0.5))
    # a: 1 + .5*(0 - 1) = .5 ; b: 0 + .5*((1+0)/2 - 0) = .25 ; c: 0.
    assert updates["a"]["activation"] == pytest.approx(0.5)
    assert updates["b"]["activation"] == pytest.approx(0.25)
    assert updates["c"]["activation"] == pytest.approx(0.0)


def test_diffusion_isolated_cell_keeps_value():
    graph = AgentGraph()
    agents = {"solo": make_agent("solo", "solo goal", activation=3.0)}
    graph.add_node("solo")
    updates = synchronous_step(graph, agents, diffusion("activation"))
    assert updates["solo"]["activation"] == 3.0


def test_transition_rewires_then_updates():
    """One adaptive CA transition: similarity edges form, then cells update."""
    graph = AgentGraph()
    # Two agents share four tokens (Jaccard 1.0 >= 0.3 threshold); the third
    # is fully disjoint. shortcut_probability=0 keeps the topology pure.
    agents = {
        "a": make_agent("a", "the answer is 42", activation=1.0),
        "b": make_agent("b", "the answer is 42", activation=0.0),
        "c": make_agent("c", "forecast tomorrow rainfall", activation=0.0),
    }
    for agent in agents.values():
        graph.add_node(agent.id)
    topology = TopologyManager(graph, seed=1, shortcut_probability=0.0)

    changes, updates = transition(graph, agents, topology, diffusion("activation"))

    assert ("similarity", "a", "b") in changes
    assert graph.neighbors("a") == {"b"}
    # a and b now form an isolated pair: both blend toward their mean.
    assert updates["a"]["activation"] == pytest.approx(0.5)
    assert updates["b"]["activation"] == pytest.approx(0.5)
    # c stayed isolated and kept its value.
    assert updates["c"]["activation"] == 0.0


def test_transition_is_deterministic_with_fixed_seed():
    def run():
        graph = AgentGraph()
        agents = {
            "a": make_agent("a", "the answer is 42", activation=1.0),
            "b": make_agent("b", "the answer is 42", activation=0.0),
            "c": make_agent("c", "forecast tomorrow rainfall", activation=0.0),
        }
        for agent in agents.values():
            graph.add_node(agent.id)
        topology = TopologyManager(graph, seed=7, shortcut_probability=1.0)
        changes, updates = transition(graph, agents, topology, diffusion("activation"))
        return changes, {aid: agent.state["activation"] for aid, agent in agents.items()}

    assert run() == run()


def test_rule_sees_lifecycle_and_memory():
    graph = AgentGraph()
    agent = make_agent("a", "goal", activation=1.0)
    agent.status = AgentStatus.TERMINATED
    agent.memory_view.append("remembered")
    graph.add_node("a")
    seen: dict[str, CellView] = {}

    def rule(cell: CellView, neighbors: list[CellView]):
        seen[cell.agent_id] = cell
        return {}

    synchronous_step(graph, {"a": agent}, rule)
    assert seen["a"].status == "TERMINATED"
    assert seen["a"].memory == ("remembered",)


def test_history_feeds_similarity_links():
    """Latest decisions are part of the cell description used for edges."""
    graph = AgentGraph()
    agents = {
        "a": make_agent("a", "alpha goal", activation=1.0),
        "b": make_agent("b", "beta objective", activation=0.0),
    }
    for agent in agents.values():
        graph.add_node(agent.id)
    topology = TopologyManager(graph, seed=0, shortcut_probability=0.0)

    # Disjoint goals and no history: no similarity edge.
    changes, _ = transition(graph, agents, topology, diffusion("activation"))
    assert all(event != "similarity" for event, _, _ in changes)

    # Both cells now emit the same latest decision; their descriptions
    # changed, so the adaptive rewire links them.
    for agent in agents.values():
        agent.history.append(
            Decision(kind=DecisionKind.ANSWER, content="the answer is 42")
        )
    changes, _ = transition(graph, agents, topology, diffusion("activation"))
    assert ("similarity", "a", "b") in changes
