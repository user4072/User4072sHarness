"""Dynamic topology management (Sections 8-11).

The graph is a consequence of computation, not a fixed input. The manager
rewires the agent graph as the run progresses:

- **Similarity edges** (Section 9.2): agents whose goals/states are similar
  gain a direct edge, even if they were not neighbors. Edges are pruned when
  the agents drift apart.
- **Exploratory shortcuts** (Section 10): with small probability a non-local
  edge is added, preventing the population from collapsing into a single
  cluster. The shortcut source is pluggable: ``random`` (uniform pair),
  ``uncertainty`` (the most uncertain agent gains a channel to the rest of
  the population), or ``novelty`` (the agent with the rarest latest answer
  does). Any callable ``(ids, agents, rng) -> (a, b) | None`` works too.
- **Diversity** (Section 11): the fraction of distinct latest answers across
  agents, the exploitation/exploration balance signal.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ach.core.uncertainty import normalize_answer
from ach.topology.graph import AgentGraph
from ach.topology.similarity import similarity

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ach.core.agent import Agent

#: A shortcut source picks the pair of agents a shortcut should connect,
#: or returns None to skip this rewire. It may use the live agent states
#: (uncertainty, latest answers) and the manager's RNG.
ShortcutSource = Callable[
    [list[str], dict[str, "Agent"], random.Random], tuple[str, str] | None
]


def random_shortcut(
    ids: list[str], agents: dict[str, Agent], rng: random.Random
) -> tuple[str, str] | None:
    """Uniform random pair (Section 10's epsilon-exploration baseline)."""
    first, second = rng.sample(ids, 2)
    return first, second


def _pick(scores: dict[str, float], rng: random.Random) -> str | None:
    """Highest-scoring agent id, ties broken uniformly at random."""
    if not scores:
        return None
    best = max(scores.values())
    candidates = [agent_id for agent_id, score in scores.items() if score == best]
    return rng.choice(candidates)


def uncertainty_shortcut(
    ids: list[str], agents: dict[str, Agent], rng: random.Random
) -> tuple[str, str] | None:
    """Connect the most uncertain agent to a random peer.

    Uncertainty is read from ``agent.state["uncertainty"]`` (the runtime
    records it after every measurement). Exploration is aimed where the
    Harness has the least confidence; if nobody carries a positive
    uncertainty the source degrades to a uniform random pair.
    """
    scores: dict[str, float] = {}
    for agent_id in ids:
        state = getattr(agents[agent_id], "state", None)
        uncertainty = state.get("uncertainty", 0.0) if isinstance(state, dict) else 0.0
        if isinstance(uncertainty, (int, float)) and uncertainty > 0:
            scores[agent_id] = float(uncertainty)
    source = _pick(scores, rng)
    if source is None:
        return random_shortcut(ids, agents, rng)
    others = [agent_id for agent_id in ids if agent_id != source]
    return source, rng.choice(others)


def novelty_shortcut(
    ids: list[str], agents: dict[str, Agent], rng: random.Random
) -> tuple[str, str] | None:
    """Connect the agent with the rarest latest answer to a random peer.

    A rare answer is novel information: wiring it into the population keeps
    minority positions alive instead of letting the majority absorb them.
    Agents without an answer score 0; if nobody has answered the source
    degrades to a uniform random pair.
    """
    latest: dict[str, str] = {}
    for agent_id in ids:
        history = getattr(agents[agent_id], "history", None)
        if history:
            decision = history[-1]
            if decision.kind.value == "ANSWER" and decision.content:
                latest[agent_id] = normalize_answer(decision.content)
    if not latest:
        return random_shortcut(ids, agents, rng)
    counts = Counter(latest.values())
    scores = {agent_id: 1.0 / counts[answer] for agent_id, answer in latest.items()}
    source = _pick(scores, rng)
    if source is None:
        return random_shortcut(ids, agents, rng)
    others = [agent_id for agent_id in ids if agent_id != source]
    return source, rng.choice(others)


#: Named shortcut sources (Section 10 lists random, novelty-driven, and
#: uncertainty-driven as first-class options).
SHORTCUT_SOURCES: dict[str, ShortcutSource] = {
    "random": random_shortcut,
    "uncertainty": uncertainty_shortcut,
    "novelty": novelty_shortcut,
}


class TopologyManager:
    """Rewires an :class:`AgentGraph` from live agent state.

    Rewiring is incremental: a pair is re-evaluated only when at least one
    endpoint's description (goal plus latest decision) changed since the
    last rewire. A quiet population therefore costs O(n + E) per rewire
    instead of O(n^2); the full pairwise cost is paid only when many
    agents change at once (e.g. the first rewire).
    """

    def __init__(
        self,
        graph: AgentGraph,
        similarity_threshold: float = 0.3,
        shortcut_probability: float = 0.05,
        seed: int = 0,
        shortcut: ShortcutSource | str = "random",
    ):
        self.graph = graph
        self.similarity_threshold = similarity_threshold
        self.shortcut_probability = shortcut_probability
        if isinstance(shortcut, str):
            try:
                shortcut = SHORTCUT_SOURCES[shortcut]
            except KeyError:
                raise ValueError(
                    f"unknown shortcut source: {shortcut!r} "
                    f"(expected one of {sorted(SHORTCUT_SOURCES)})"
                ) from None
        self.shortcut: ShortcutSource = shortcut
        self._rng = random.Random(seed)
        # Edge provenance, so similarity edges can be pruned independently of
        # structural ones (e.g. solver->critic).
        self.similarity_edges: set[frozenset[str]] = set()
        self.shortcut_edges: set[frozenset[str]] = set()
        # Description of each agent at the last rewire; pairs whose endpoints
        # both match their cached descriptions keep their previous verdict.
        self._descriptions: dict[str, str] = {}

    @staticmethod
    def agent_description(agent: Agent) -> str:
        """The text used to compare agents: goal plus latest decision."""
        parts = [agent.goal]
        if agent.history:
            parts.append(agent.history[-1].content)
        return " ".join(parts)

    def rewire(self, agents: dict[str, Agent]) -> list[tuple[str, str, str]]:
        """Update similarity edges and maybe add one shortcut.

        Returns a list of ``(event, a, b)`` changes: ``similarity`` (edge
        added), ``prune`` (similarity edge removed), ``shortcut`` (random edge
        added).
        """
        changes: list[tuple[str, str, str]] = []
        ids = sorted(agents)
        descriptions = {
            agent_id: self.agent_description(agents[agent_id]) for agent_id in ids
        }
        changed = {
            agent_id
            for agent_id in ids
            if self._descriptions.get(agent_id) != descriptions[agent_id]
        }

        for i, first in enumerate(ids):
            for second in ids[i + 1 :]:
                # Incremental: a pair whose endpoints are both unchanged
                # keeps its previous verdict.
                if first not in changed and second not in changed:
                    continue
                pair = frozenset((first, second))
                score = similarity(descriptions[first], descriptions[second])
                connected = second in self.graph.neighbors(first)
                if score >= self.similarity_threshold:
                    if not connected and pair not in self.similarity_edges:
                        self.graph.connect(first, second)
                        self.similarity_edges.add(pair)
                        changes.append(("similarity", first, second))
                elif pair in self.similarity_edges:
                    # Agents drifted apart: drop the edge we created.
                    self.graph.disconnect(first, second)
                    self.similarity_edges.discard(pair)
                    changes.append(("prune", first, second))

        # Drop similarity edges whose endpoints left the population.
        for pair in list(self.similarity_edges):
            first, second = sorted(pair)
            if first not in agents or second not in agents:
                self.graph.disconnect(first, second)
                self.similarity_edges.discard(pair)
                changes.append(("prune", first, second))

        if len(ids) >= 2 and self._rng.random() < self.shortcut_probability:
            pair = self.shortcut(ids, agents, self._rng)
            if pair is not None:
                first, second = pair
                if first != second and second not in self.graph.neighbors(first):
                    self.graph.connect(first, second)
                    self.shortcut_edges.add(frozenset((first, second)))
                    changes.append(("shortcut", first, second))

        self._descriptions = descriptions
        return changes

    def diversity(self, agents: dict[str, Any]) -> float:
        """Normalized diversity of latest answers across agents (Section 11).

        0.0 when every agent gave the same answer (or fewer than two answers
        exist), 1.0 when all answers differ.
        """
        latest: list[str] = []
        for agent in agents.values():
            if agent.history and agent.history[-1].content:
                latest.append(normalize_answer(agent.history[-1].content))
        if len(latest) < 2:
            return 0.0
        return (len(set(latest)) - 1) / (len(latest) - 1)
