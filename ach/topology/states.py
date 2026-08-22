"""Topology states: the organization as an explicit adaptive state machine.

Section 8 says the topology is a *consequence* of computation; this module
makes that consequence explicit. Instead of one implicit escalation decision,
the Harness's organization is a named **topology state** — which agents exist
and how they are wired — and a run is a **path** through these states.
Transitions are:

- **adaptive** — driven by measured signals (uncertainty, vote margin, the
  critic's own doubt), not fixed in advance;
- **incremental** — each transition only *adds* structure (a critic node,
  ensemble members, subtask agents). Nothing is torn down and rebuilt; one
  topology grows into the next.

The states form a ladder of organizational weight aligned with Section 20's
minimum-necessary-cognition tiers (solver=1, verification=2, ensemble=3,
decomposition=4):

    solo               one solver, no edges                    level 1
    probe              solver under self-consistency sampling  level 1
    critic             solver + independent verifier           level 2
    ensemble           solver + parallel solvers, majority     level 3
    ensemble_verified  ensemble + critic checking a thin vote  level 3
    decomposition      subtask agents + composer               level 4

The principle is testable: easy tasks should resolve low on the ladder, hard
tasks should climb it, and the depth of the path should track difficulty.

Two guards keep the ladder honest:

- **Budget guard** (Section 17): a transition that needs another full
  inference step is refused when the remaining budget cannot pay for it. The
  machine resolves with the best answer in hand instead of starting structure
  it cannot finish — the topology never grows beyond what the task can afford.
- **Critic-doubt climb** (optional): when the critic itself reports high
  uncertainty about its verdict, the machine shifts from the critic topology
  to an ensemble seeded with the best answer so far. This is one topology
  handing off to another *after* an answer exists, not only escalating on the
  solver's doubt (Section 33 dynamic replanning).

A hard cap on the number of transitions bounds reorganization, so a run can
never ping-pong between topologies indefinitely.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TopologyState(str, Enum):
    """Named cognitive topologies the Harness can occupy during a run."""

    SOLO = "solo"
    PROBE = "probe"
    CRITIC = "critic"
    ENSEMBLE = "ensemble"
    ENSEMBLE_VERIFIED = "ensemble_verified"
    DECOMPOSITION = "decomposition"


#: Organizational weight of each state, aligned with the Section 20 tiers.
STATE_LEVEL: dict[TopologyState, int] = {
    TopologyState.SOLO: 1,
    TopologyState.PROBE: 1,
    TopologyState.CRITIC: 2,
    TopologyState.ENSEMBLE: 3,
    TopologyState.ENSEMBLE_VERIFIED: 3,
    TopologyState.DECOMPOSITION: 4,
}

#: Transition target names that are not states. ``resolve`` ends the run with
#: the best answer in hand.
RESOLVE = "resolve"


@dataclass(slots=True)
class TopologyTransition:
    """One adaptive shift from one topology state toward the next.

    ``target`` is None when the transition resolves the run instead of
    climbing to another topology.
    """

    source: TopologyState
    target: TopologyState | None
    reason: str = ""
    signal: dict[str, Any] = field(default_factory=dict)

    @property
    def target_name(self) -> str:
        return self.target.value if self.target is not None else RESOLVE

    def to_dict(self) -> dict[str, Any]:
        return {
            "from": self.source.value,
            "to": self.target_name,
            "reason": self.reason,
            "signal": dict(self.signal),
        }


class TopologyStateMachine:
    """Adaptive, incremental transitions over topology states.

    The machine observes the same signals the runtime already measures —
    uncertainty, consensus agreement, ensemble margin, the critic's reported
    uncertainty — and decides which topology comes next. It never removes
    structure: a transition either climbs the ladder or resolves the run.

    ``path()`` is the sequence of states visited; ``transitions`` records
    every shift with its reason and signal, so the run's organization is an
    inspectable object rather than an emergent side effect.
    """

    def __init__(
        self,
        uncertainty_threshold: float = 0.5,
        ensemble_margin: float = 0.5,
        min_step_budget: float = 1.0,
        climb_on_critic_doubt: bool = False,
        max_transitions: int = 8,
    ):
        if not 0.0 <= uncertainty_threshold <= 1.0:
            raise ValueError("uncertainty_threshold must be in [0, 1]")
        if not 0.0 <= ensemble_margin <= 1.0:
            raise ValueError("ensemble_margin must be in [0, 1]")
        if min_step_budget <= 0:
            raise ValueError("min_step_budget must be positive")
        if max_transitions < 1:
            raise ValueError("max_transitions must be at least 1")
        self.uncertainty_threshold = uncertainty_threshold
        self.ensemble_margin = ensemble_margin
        self.min_step_budget = min_step_budget
        self.climb_on_critic_doubt = climb_on_critic_doubt
        self.max_transitions = max_transitions
        self.state = TopologyState.SOLO
        self.transitions: list[TopologyTransition] = []
        self.resolved = False
        self.budget_guarded = 0

    # -- introspection ----------------------------------------------

    def path(self) -> list[str]:
        """States visited so far, starting at ``solo``."""
        states = [TopologyState.SOLO]
        for transition in self.transitions:
            if transition.target is not None:
                states.append(transition.target)
        return [state.value for state in states]

    def level(self) -> int:
        """Organizational weight of the current state (Section 20 tiers)."""
        return STATE_LEVEL[self.state]

    def report(self) -> dict[str, Any]:
        """The full observable record of the run's organization."""
        return {
            "path": self.path(),
            "final_state": self.state.value,
            "level": self.level(),
            "resolved": self.resolved,
            "budget_guarded": self.budget_guarded,
            "transitions": [t.to_dict() for t in self.transitions],
        }

    # -- internals ---------------------------------------------------

    def _move(
        self, target: TopologyState | None, reason: str, **signal: Any
    ) -> TopologyTransition:
        transition = TopologyTransition(
            source=self.state, target=target, reason=reason, signal=signal
        )
        self.transitions.append(transition)
        if target is None:
            self.resolved = True
        else:
            self.state = target
        return transition

    def _blocked(self) -> bool:
        """True when no further transitions are allowed."""
        return self.resolved or len(self.transitions) >= self.max_transitions

    def _affordable(self, remaining_budget: float | None) -> bool:
        """Budget guard (Section 17): can another full step be paid for?"""
        if remaining_budget is None:
            return True
        return remaining_budget >= self.min_step_budget

    # -- observation points -------------------------------------------

    def begin_probe(self) -> TopologyTransition | None:
        """The solver is being resampled for self-consistency.

        Measurement adds no nodes — the state records that the Harness is
        spending on uncertainty estimation before committing to structure.
        """
        if self._blocked() or self.state is not TopologyState.SOLO:
            return None
        return self._move(TopologyState.PROBE, "self-consistency measurement")

    def begin_decomposition(self) -> TopologyTransition | None:
        """The task is compound: jump to the decomposition topology."""
        if self._blocked() or self.state is TopologyState.DECOMPOSITION:
            return None
        return self._move(TopologyState.DECOMPOSITION, "compound task decomposed")

    def observe_answer(
        self,
        *,
        uncertainty: float | None,
        agreement: float | None,
        escalate: bool,
        mechanism: str,
        remaining_budget: float | None = None,
    ) -> TopologyTransition:
        """The solver answered; decide which topology (if any) comes next.

        ``escalate`` is the policy's verdict on the measured signals;
        ``mechanism`` is its preferred escalation (``critic``/``ensemble``).
        The machine can still refuse the climb when the budget cannot pay
        for it, resolving with the answer (or consensus) in hand.
        """
        if self._blocked():
            return self._move(None, "halted")
        if not escalate:
            return self._move(
                None, "confidence", uncertainty=uncertainty, agreement=agreement
            )
        if not self._affordable(remaining_budget):
            self.budget_guarded += 1
            return self._move(
                None,
                "budget_guard",
                uncertainty=uncertainty,
                agreement=agreement,
                remaining=remaining_budget,
            )
        if mechanism == "ensemble":
            return self._move(
                TopologyState.ENSEMBLE,
                "high uncertainty",
                uncertainty=uncertainty,
            )
        return self._move(
            TopologyState.CRITIC, "high uncertainty", uncertainty=uncertainty
        )

    def observe_vote(
        self,
        *,
        margin: float,
        thin: bool,
        remaining_budget: float | None = None,
    ) -> TopologyTransition:
        """The ensemble voted; a thin vote summons a critic (Section 16).

        A strong majority resolves the run; a thin one climbs to
        ``ensemble_verified`` unless the budget guard refuses, in which case
        the plurality is adopted as the best available answer.
        """
        if self._blocked():
            return self._move(None, "halted")
        if not thin:
            return self._move(None, "majority vote", margin=margin)
        if not self._affordable(remaining_budget):
            self.budget_guarded += 1
            return self._move(
                None, "budget_guard", margin=margin, remaining=remaining_budget
            )
        return self._move(
            TopologyState.ENSEMBLE_VERIFIED, "thin vote", margin=margin
        )

    def observe_verdict(
        self, *, uncertainty: float | None = None
    ) -> TopologyTransition:
        """The critic ruled.

        Normally the verdict resolves the run. With
        ``climb_on_critic_doubt``, a critic that reports high uncertainty
        about its own verdict hands off to an ensemble instead: one topology
        shifting to another on second-order doubt.
        """
        if self._blocked():
            return self._move(None, "halted")
        if (
            self.climb_on_critic_doubt
            and uncertainty is not None
            and uncertainty >= self.uncertainty_threshold
            and self.state
            in (TopologyState.CRITIC, TopologyState.ENSEMBLE_VERIFIED)
        ):
            return self._move(
                TopologyState.ENSEMBLE, "critic doubt", critic_uncertainty=uncertainty
            )
        return self._move(None, "critic verdict", critic_uncertainty=uncertainty)

    def finish(self, reason: str = "run ended") -> TopologyTransition | None:
        """Resolve the run from any state (terminal bookkeeping).

        Topologies that run to completion without a single resolve signal —
        e.g. a decomposition whose composer answered — still end; this
        records the ending so the path is complete.
        """
        if self.resolved:
            return None
        return self._move(None, reason)
