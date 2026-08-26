"""Section 39: the runtime viewed as a graph cellular automaton.

A graph cellular automaton is a graph whose nodes ("cells") each carry a
state that updates synchronously: every cell's next state is computed from
its own current state and its current neighborhood, and all updates are
applied at once, so no cell ever observes a partially updated population.

The Harness loop maps onto this directly:

    CA concept            Harness realization
    -------------------   ---------------------------------------------
    cell                  Agent
    cell state            agent.state (+ memory, goal, budget)
    neighborhood          AgentGraph.neighbors(agent.id)
    similarity links      TopologyManager similarity edges (Section 9.2)
    transition rule       the local update an agent performs per step
    transition policy     the cognitive instruction set (Section 31)
    lifecycle             AgentStatus / LifecyclePolicy (Section 27)
    adaptive topology     TopologyManager.rewire changing neighborhoods

This module makes the mapping executable rather than prose:
:func:`synchronous_step` applies one CA transition over live agents, and
:func:`transition` composes one adaptive rewire with one synchronous step —
one full transition of what Section 39 calls a dynamic, memory-augmented,
resource-bounded graph computation. No new machinery is added; these are
thin views over existing pieces.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from ach.core.agent import Agent
from ach.topology.graph import AgentGraph
from ach.topology.manager import TopologyManager

#: A local update rule: given a cell's frozen view and the frozen views of
#: its neighbors, produce the state mutations to apply to that cell.
TransitionRule = Callable[["CellView", "list[CellView]"], Mapping[str, Any]]


@dataclass(frozen=True)
class CellView:
    """A read-only snapshot of one cell (agent) at transition time.

    Mirrors the extended node of Section 39: state, memory, goal, budget,
    neighbors, similarity links, and lifecycle status. All fields are
    copies, so mutating the live agent afterwards does not affect the view.
    """

    agent_id: str
    goal: str
    status: str
    budget: float
    state: Mapping[str, Any]
    memory: tuple[str, ...]
    neighbors: tuple[str, ...]
    similarity_links: tuple[str, ...]


def snapshot(
    graph: AgentGraph,
    agents: Mapping[str, Agent],
    similarity_edges: Iterable[frozenset[str]] | None = None,
) -> dict[str, CellView]:
    """Freeze every live agent into a :class:`CellView`."""
    similarity = set(similarity_edges or ())
    views: dict[str, CellView] = {}
    for agent_id, agent in agents.items():
        neighbors = tuple(sorted(n for n in graph.neighbors(agent_id) if n in agents))
        linked = tuple(
            n for n in neighbors if frozenset((agent_id, n)) in similarity
        )
        views[agent_id] = CellView(
            agent_id=agent_id,
            goal=agent.goal,
            status=agent.status.value,
            budget=agent.budget,
            state=dict(agent.state),
            memory=tuple(agent.memory_view),
            neighbors=neighbors,
            similarity_links=linked,
        )
    return views


def synchronous_step(
    graph: AgentGraph,
    agents: Mapping[str, Agent],
    rule: TransitionRule,
    similarity_edges: Iterable[frozenset[str]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Apply ``rule`` to every cell simultaneously.

    Every cell is evaluated against the same frozen snapshot; only after all
    cells have been evaluated are the mutations committed. No cell ever
    reads a partially updated population — the defining property of a
    synchronous CA transition. Returns the mutation applied per cell.
    """
    views = snapshot(graph, agents, similarity_edges)
    updates: dict[str, dict[str, Any]] = {}
    for agent_id in sorted(views):
        cell = views[agent_id]
        neighbor_views = [views[n] for n in cell.neighbors if n in views]
        mutation = rule(cell, neighbor_views)
        if mutation:
            updates[agent_id] = dict(mutation)
    for agent_id, mutation in updates.items():
        agents[agent_id].state.update(mutation)
    return updates


def transition(
    graph: AgentGraph,
    agents: Mapping[str, Agent],
    topology: TopologyManager,
    rule: TransitionRule,
) -> tuple[list[tuple[str, str, str]], dict[str, dict[str, Any]]]:
    """One full transition of the adaptive graph CA.

    First the neighborhood adapts (``topology.rewire``), then every cell
    updates synchronously against the new neighborhood. Returns the edge
    changes and the per-cell mutations.
    """
    changes = topology.rewire(dict(agents))
    updates = synchronous_step(graph, agents, rule, topology.similarity_edges)
    return changes, updates


def diffusion(field: str = "activation", rate: float = 0.5) -> TransitionRule:
    """A classic local CA update: blend own value with the neighborhood mean.

    ``new = own + rate * (mean(neighbors) - own)``. Isolated cells keep their
    value. Useful as a minimal, deterministic, neighborhood-dependent rule
    for exercising the framing.
    """

    def rule(cell: CellView, neighbors: list[CellView]) -> Mapping[str, Any]:
        own = float(cell.state.get(field, 0.0))
        if not neighbors:
            return {field: own}
        peer = sum(float(n.state.get(field, 0.0)) for n in neighbors) / len(neighbors)
        return {field: own + rate * (peer - own)}

    return rule
