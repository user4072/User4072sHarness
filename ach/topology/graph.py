"""Topology of agents: graph storage plus static helpers.

Phase 1 uses a single-node graph. This module provides the graph type and edge
management that later phases (local/similarity interaction, shortcuts) build on.
"""

from __future__ import annotations

from collections import defaultdict


class AgentGraph:
    """Undirected graph over agent ids."""

    def __init__(self) -> None:
        self._neighbors: dict[str, set[str]] = defaultdict(set)

    def add_node(self, agent_id: str) -> None:
        self._neighbors.setdefault(agent_id, set())

    def remove_node(self, agent_id: str) -> None:
        self._neighbors.pop(agent_id, None)
        for others in self._neighbors.values():
            others.discard(agent_id)

    def connect(self, a: str, b: str) -> None:
        if a == b:
            return
        self.add_node(a)
        self.add_node(b)
        self._neighbors[a].add(b)
        self._neighbors[b].add(a)

    def disconnect(self, a: str, b: str) -> None:
        self._neighbors.get(a, set()).discard(b)
        self._neighbors.get(b, set()).discard(a)

    def neighbors(self, agent_id: str) -> set[str]:
        return set(self._neighbors.get(agent_id, set()))

    def nodes(self) -> list[str]:
        return list(self._neighbors.keys())

    def edge_count(self) -> int:
        return sum(len(v) for v in self._neighbors.values()) // 2
