"""Proving topology states: the organization of a theorem run as a path.

Section 8 says the graph is a consequence of computation; Section 33 says the
plan may shift mid-execution; Section 20 says the weight of that organization
should be minimal and measurable. This module makes the *organization of one
proving run* an inspectable object, exactly as ``ach.topology.states`` does
for chat runs:

    skill           a cached kernel-verified proof answered without sampling   level 0
    solo            one prover, flat verification-gated sampling               level 1
    decomposition   auxiliary-lemma DAG under construction                     level 2
    compose         assembling a parent against proved premises                level 2
    resolve         terminal bookkeeping (proved / failed / guarded)

Every transition records why it happened and the signal that drove it, so a
run reports the walked path: easy theorems resolve at ``solo``, hard ones
walk ``solo -> decomposition -> compose -> resolve`` — depth tracks
difficulty, and the budget guard refuses structure the pool cannot fund
instead of starting it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ProofState(str, Enum):
    """Named cognitive topologies of one proving run."""

    SOLO = "solo"
    SKILL = "skill"
    DECOMPOSITION = "decomposition"
    COMPOSE = "compose"
    RESOLVE = "resolve"


#: Organizational weight of each state (Section 20 cognition tiers).
STATE_LEVEL: dict[ProofState, int] = {
    ProofState.SKILL: 0,
    ProofState.SOLO: 1,
    ProofState.DECOMPOSITION: 2,
    ProofState.COMPOSE: 2,
    ProofState.RESOLVE: 0,
}


@dataclass(slots=True)
class ProofTransition:
    """One adaptive shift of the proving organization, with its evidence."""

    source: ProofState
    target: ProofState
    reason: str
    signal: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "from": self.source.value,
            "to": self.target.value,
            "reason": self.reason,
            "signal": dict(self.signal),
        }


class ProofStateMachine:
    """Adaptive, incremental transitions over proving states.

    The machine never tears anything down: a transition either adds
    structure (lemma children, a composed assembly) or resolves the run.
    Guards (refused decompositions) are counted without changing the state,
    so the path stays a truthful account of what structure existed.
    """

    def __init__(self, max_transitions: int = 12):
        if max_transitions < 1:
            raise ValueError("max_transitions must be at least 1")
        self.state = ProofState.SOLO
        self.transitions: list[ProofTransition] = []
        self.resolved = False
        self.resolve_reason = ""
        self.guards: list[str] = []
        self.max_transitions = max_transitions

    # -- introspection ----------------------------------------------------

    def path(self) -> list[str]:
        """States visited, starting at ``solo``."""
        states = [ProofState.SOLO]
        for transition in self.transitions:
            states.append(transition.target)
        return [state.value for state in states]

    def level(self) -> int:
        """Heaviest organization this run drew (Section 20 tiers).

        Skill reuse is tier 0 regardless of the nominal start; anything that
        never left ``solo`` is tier 1; decomposition/compose are tier 2.
        """
        if self.resolved and self.resolve_reason == "skill_reused":
            return 0
        structural = [
            STATE_LEVEL[t.target]
            for t in self.transitions
            if t.target
            not in (ProofState.RESOLVE, ProofState.SKILL, ProofState.SOLO)
        ]
        return max([1] + structural)

    def report(self) -> dict[str, Any]:
        return {
            "path": self.path(),
            "final_state": self.state.value,
            "level": self.level(),
            "resolved": self.resolved,
            "resolve_reason": self.resolve_reason,
            "guards": list(self.guards),
            "transitions": [t.to_dict() for t in self.transitions],
        }

    # -- internals ----------------------------------------------------------

    def _move(self, target: ProofState, reason: str, **signal: Any) -> ProofTransition:
        transition = ProofTransition(
            source=self.state, target=target, reason=reason, signal=signal
        )
        self.transitions.append(transition)
        self.state = target
        if target is ProofState.RESOLVE:
            self.resolved = True
            self.resolve_reason = reason
        return transition

    def _blocked(self) -> bool:
        return self.resolved or len(self.transitions) >= self.max_transitions

    # -- observation points --------------------------------------------------

    def begin_skill(self, **signal: Any) -> ProofTransition | None:
        """A stored kernel-verified proof is being reused (no sampling)."""
        if self._blocked():
            return None
        return self._move(ProofState.SKILL, "library hit", **signal)

    def begin_decomposition(
        self, *, node_id: str, depth: int, width: int, merged: int, **signal: Any
    ) -> ProofTransition | None:
        """Auxiliary-lemma children were admitted under ``node_id``.

        A replan (Section 33) enters the same state with a different reason:
        the organization did not grow lighter between attempts, only more
        informed.
        """
        if self._blocked():
            return None
        return self._move(
            ProofState.DECOMPOSITION,
            "replan" if depth > 0 else "decompose",
            node_id=node_id,
            depth=depth,
            width=width,
            merged=merged,
            **signal,
        )

    def begin_compose(self, *, node_id: str, premises: int) -> ProofTransition | None:
        """A parent is assembled against proved premise blocks."""
        if self._blocked():
            return None
        return self._move(
            ProofState.COMPOSE, "assemble", node_id=node_id, premises=premises
        )

    def guard(self, tag: str, node_id: str = "") -> None:
        """Refused structure; counted, never started (Section 17)."""
        self.guards.append(f"{tag}:{node_id}" if node_id else tag)

    def resolve(self, reason: str, **signal: Any) -> ProofTransition | None:
        """Terminal bookkeeping; always available so a run can end honestly."""
        if self.resolved:
            return None
        return self._move(ProofState.RESOLVE, reason, **signal)
