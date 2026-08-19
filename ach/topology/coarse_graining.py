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
from ach.topology.similarity import similarity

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

    def __init__(self, graph: AgentGraph, similarity_threshold: float = 0.5):
        self.graph = graph
        # Used only by the higher levels of :meth:`hierarchy`, where clusters
        # (no longer graph-connected) are merged by summary similarity.
        self.similarity_threshold = similarity_threshold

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
        ``agents`` is the mapping that holds the cluster's members: the base
        agent registry for level-0 clusters, or the previous level's
        meta-agents for higher levels.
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
            if member_id in agents:
                meta.merge(agents[member_id])
        return meta

    # -- multi-level hierarchy (Sections 22-23) -------------------------

    def hierarchy(self, agents: dict[str, Agent], max_levels: int = 2) -> list[list[Cluster]]:
        """Build a multi-level coarse-graining hierarchy.

        Level 0 is the connected-component clustering of the base agents
        (:meth:`clusters`). Each higher level re-clusters the previous
        level's clusters by summary similarity, so related clusters merge
        into higher-level abstractions — the micro -> meso -> macro ladder
        of Sections 22-23. Higher-level cluster ``members`` reference the
        previous level's ``cluster_id`` values.

        Stops when a level fails to compress (no group of two or more
        clusters merges) or ``max_levels`` is reached. Always returns at
        least level 0.
        """
        if max_levels < 1:
            raise ValueError("max_levels must be at least 1")
        levels: list[list[Cluster]] = [self.clusters(agents)]
        prev = levels[0]
        for depth in range(1, max_levels):
            if len(prev) < 2:
                break
            nxt = self._cluster_by_similarity(prev, level=depth)
            # Useful compression only: stop if nothing actually merged.
            if not any(len(cluster.members) >= 2 for cluster in nxt):
                break
            levels.append(nxt)
            prev = nxt
        return levels

    def _cluster_by_similarity(self, clusters: list[Cluster], level: int) -> list[Cluster]:
        """Group clusters whose summaries are similar into higher-level clusters."""
        index = {cluster.cluster_id: cluster for cluster in clusters}
        ids = [cluster.cluster_id for cluster in clusters]
        adjacent: dict[str, set[str]] = {cid: set() for cid in ids}
        for i, first in enumerate(ids):
            for second in ids[i + 1 :]:
                if (
                    similarity(index[first].summary, index[second].summary)
                    >= self.similarity_threshold
                ):
                    adjacent[first].add(second)
                    adjacent[second].add(first)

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
                for neighbor in sorted(adjacent[node]):
                    if neighbor not in seen:
                        seen.add(neighbor)
                        queue.append(neighbor)
            members.sort()
            member_clusters = [index[m] for m in members]
            summary = self._compress_summaries(member_clusters)
            result.append(
                Cluster(
                    cluster_id=f"L{level}-cluster-{len(result)}",
                    members=members,
                    representative=self._pick_cluster_representative(
                        member_clusters, summary
                    ),
                    summary=summary,
                    total_tokens=sum(c.total_tokens for c in member_clusters),
                    total_cost=sum(c.total_cost for c in member_clusters),
                )
            )
        return result

    @staticmethod
    def _compress_summaries(member_clusters: list[Cluster]) -> str:
        """Compressed representation of a cluster-of-clusters: majority summary."""
        summary = majority_vote([c.summary for c in member_clusters])
        if summary:
            return summary
        return member_clusters[0].summary if member_clusters else ""

    @staticmethod
    def _pick_cluster_representative(
        member_clusters: list[Cluster], summary: str
    ) -> str:
        """The member cluster whose summary matches the merged summary."""
        target = normalize_answer(summary)
        for cluster in member_clusters:
            if normalize_answer(cluster.summary) == target:
                return cluster.cluster_id
        return member_clusters[0].cluster_id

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
