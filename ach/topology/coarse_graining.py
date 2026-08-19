"""Coarse-graining: clusters become higher-level agents (Sections 22-23).

Many local interactions are compressed into a higher-level representation.
Concretely: the connected components of the agent graph form clusters; each
cluster compresses to a summary (the majority of its members' latest answers)
and can be materialized as a single meta-agent that carries the cluster's
result in its state. This is the rung between "a population of agents" and
"a hierarchy of abstractions".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ach.core.agent import Agent
from ach.core.uncertainty import majority_vote, normalize_answer
from ach.topology.graph import AgentGraph

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ach.inference.base import InferenceEngine


@dataclass(slots=True)
class Cluster:
    """A coarse-grained unit: connected agents compressed to one summary."""

    cluster_id: str
    members: list[str]
    representative: str
    summary: str
    total_tokens: int = 0
    total_cost: float = 0.0


class CoarseGrainer:
    """Forms clusters from the graph and compresses them."""

    def __init__(self, graph: AgentGraph):
        self.graph = graph

    def clusters(self, agents: dict[str, Agent]) -> list[Cluster]:
        """Connected components over ``agents``, each compressed to a Cluster.

        Isolated agents are clusters of one.
        """
        ids = sorted(agents)
        seen: set[str] = set()
        result: list[Cluster] = []
        for start in ids:
            if start in seen:
                continue
            members: list[str] = []
            queue = [start]
            seen.add(start)
            while queue:
                node = queue.pop()
                members.append(node)
                for neighbor in sorted(self.graph.neighbors(node)):
                    if neighbor in agents and neighbor not in seen:
                        seen.add(neighbor)
                        queue.append(neighbor)
            members.sort()
            summary = self.compress(members, agents)
            result.append(
                Cluster(
                    cluster_id=f"cluster-{len(result)}",
                    members=members,
                    representative=self._pick_representative(members, agents, summary),
                    summary=summary,
                    total_tokens=sum(agents[m].stats.total_tokens for m in members),
                    total_cost=sum(agents[m].stats.cost for m in members),
                )
            )
        return result

    def compress(self, members: list[str], agents: dict[str, Agent]) -> str:
        """Compressed representation: majority of members' latest answers.

        Falls back to the first member's goal when nobody has answered yet.
        """
        latest: list[str] = []
        for member in members:
            history = agents[member].history
            if history and history[-1].content:
                latest.append(history[-1].content)
        summary = majority_vote(latest)
        if summary:
            return summary
        return agents[members[0]].goal if members else ""

    def compression(self, agents: dict[str, Agent]) -> float:
        """Agents per cluster: 1.0 means no structure to compress."""
        cluster_list = self.clusters(agents)
        if not cluster_list:
            return 0.0
        return len(agents) / len(cluster_list)

    def materialize(
        self, cluster: Cluster, agents: dict[str, Agent], engine: "InferenceEngine"
    ) -> Agent:
        """Create the higher-level agent representing ``cluster``.

        The meta-agent carries the cluster's compressed answer in its state
        and records the merge of every member, so the hierarchy is explicit.
        """
        meta = Agent(
            id=f"{cluster.cluster_id}.meta",
            goal=cluster.summary,
            engine=engine,
            role="cluster",
        )
        meta.state["members"] = list(cluster.members)
        meta.state["cluster_answer"] = cluster.summary
        for member_id in cluster.members:
            meta.merge(agents[member_id])
        return meta

    @staticmethod
    def _pick_representative(
        members: list[str], agents: dict[str, Agent], summary: str
    ) -> str:
        """The member whose latest answer matches the cluster summary."""
        target = normalize_answer(summary)
        for member in members:
            history = agents[member].history
            if history and normalize_answer(history[-1].content) == target:
                return member
        return members[0]
