"""Section 19 energy as a controller, not a report (Gap #2).

The runtime already computes ``E = alpha*C + beta*U + gamma*R + delta*S`` at
the end of every run (``ach.core.energy``). This module turns the same
objective into the *policy*: at each of the harness's structural decision
points the allocator computes the marginal energy of every available action
and takes the cheapest one. Doing nothing ("prune") has zero marginal
energy, so an action is taken only when its expected energy *decreases* the
total — cost now must be bought by expected uncertainty reduction.

Success is not assumed; it is estimated. A Beta prior over per-sample
verification success is updated from kernel verdicts. The run-level counts
(successes, failures) persist ACROSS theorems — the allocator's estimate
self-organizes over the task distribution (easy theorems raise p-hat, hard
ones lower it) without any gradient or stored weights. A node that failed
locally is penalized twice: once in the run counts and once in
``node_failures`` — intentional pessimism, because "this exact goal already
rejected k samples" is stronger evidence than one more global failure.

Marginal energies at the two decision points (greedy, one step):

    sample     one more prover call on a node
               dE = alpha*sample_cost - p_hat(node) * credit

    decompose  one planning call, then width child windows and one
               assembly window, each of samples_per_child samples that
               stop at the first kernel success. With
               q = min(1, child_boost * p_hat) as a child's per-sample
               success:
                 window success  per_child = 1 - (1 - q) ** spc
                 expected spend  E = per_child / q   (q -> 0 is spc,
                                  q -> 1 is 1: worst case to best case)
                 package success p_d = per_child ** width * assembly_p
               dE = alpha*plan_cost + gamma
                    + alpha*sample_cost * (width + per_child ** width) * E
                    + delta*width - p_d * credit
               The width child windows always run; the assembly window
               runs only when every child proved (probability
               per_child ** width), which is why it is weighted by that
               factor in both the spend and p_d.

    credit     beta * value / max(1, node_count): proving one node resolves
               1/node_count of the theorem's unresolved uncertainty, and a
               full resolution is worth ``value`` (default: the total budget
               — a solution is worth the whole pool).

Honest limitations, by design:

- The two decision points are separate; the allocator never compares
  "sample" against "decompose" head-to-head because the harness reaches
  them in a fixed order (structure only after the flat window failed).
- The package is priced at its *expected* spend: windows stop at their
  first kernel success and the assembly window runs only when every
  child proved. Merges (a proposal restating an existing node links
  without sampling) and skill hits (a subgoal answered from the library)
  spend less than the priced package, so decomposition is if anything
  *under*-valued. Affordability is the minimal live purchase (the plan
  call plus one child sample); the harness's own reserve may still
  refuse a layer it cannot start.
- The root's p-hat carries the direct phase's failures (observation only,
  never gating — the paired A/B/C stream must stay identical), so early
  hard theorems see a pessimistic root and structure is refused. That
  asymmetry — refuse structure when flat evidence says the goal is far —
  is the mechanism, not a bug.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Decision:
    """One gating verdict.

    ``action`` is what to do ("sample", "decompose", or "prune"); ``margins``
    holds the marginal energy of every action actually considered (affordable
    and offered), always including the null action ``"prune": 0.0`` — the
    decision is the argmin; ``reason`` records why.
    """

    action: str
    p_hat: float
    margins: dict[str, float]
    reason: str


class EnergyAllocator:
    """Beta-estimated, energy-gated controller for structural spending.

    Construct once per run (run counts persist across theorems) and hand it
    to :class:`ach.proving.harness.ProofHarness` via ``allocator=``. The
    harness calls :meth:`begin_theorem` at the start of each theorem,
    :meth:`decide` before every structural purchase, and :meth:`observe`
    after every kernel verdict in the structural stream (plus the direct
    phase, observation-only).
    """

    def __init__(
        self,
        *,
        sample_cost: float = 1.0,
        plan_cost: float = 1.0,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,
        delta: float = 0.0,
        value: float | None = None,
        prior_alpha: float = 2.0,
        prior_beta: float = 2.0,
        child_boost: float = 2.0,
        assembly_p: float = 0.7,
    ):
        for name, v in (
            ("sample_cost", sample_cost),
            ("plan_cost", plan_cost),
            ("alpha", alpha),
            ("beta", beta),
            ("gamma", gamma),
            ("delta", delta),
        ):
            if v < 0:
                raise ValueError(f"{name} must be non-negative")
        if prior_alpha <= 0 or prior_beta <= 0:
            raise ValueError("prior_alpha and prior_beta must be positive")
        if child_boost <= 0:
            raise ValueError("child_boost must be positive")
        if not 0.0 <= assembly_p <= 1.0:
            raise ValueError("assembly_p must be in [0, 1]")
        self.sample_cost = sample_cost
        self.plan_cost = plan_cost
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        # Budget-equivalent value of resolving the whole theorem. Defaults
        # to the harness's default total budget: a solution is worth the
        # entire pool. Pass ``value=<total_budget>`` when the harness runs
        # with a non-default budget.
        self.value = 24.0 if value is None else value
        if self.value < 0:
            raise ValueError("value must be non-negative")
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.child_boost = child_boost
        self.assembly_p = assembly_p
        # Run-level counts: persist across theorems (self-organization
        # over the task distribution).
        self.successes = 0
        self.failures = 0
        # Per-theorem state: cleared by begin_theorem.
        self.task_id = ""
        self.node_failures: dict[str, int] = {}
        self.decisions: list[dict[str, Any]] = []

    # -- estimation ----------------------------------------------------------

    def p_hat(self, node_id: str = "root") -> float:
        """Posterior mean success probability for one more attempt.

        Beta(prior_alpha + successes, prior_beta + failures + local). The
        local term double-weights this node's own failures: once in the run
        counts and once here — deliberate pessimism, documented above.
        """
        denominator = (
            self.prior_alpha
            + self.prior_beta
            + self.successes
            + self.failures
            + self.node_failures.get(node_id, 0)
        )
        return (self.prior_alpha + self.successes) / denominator

    def observe(self, node_id: str, verified: bool) -> None:
        """Fold one kernel verdict into the estimate."""
        if verified:
            self.successes += 1
        else:
            self.failures += 1
            self.node_failures[node_id] = self.node_failures.get(node_id, 0) + 1

    def begin_theorem(self, task_id: str = "") -> None:
        """Reset per-theorem state; run-level counts persist."""
        self.task_id = task_id
        self.node_failures = {}
        self.decisions = []

    # -- policy ---------------------------------------------------------------

    def decide(
        self,
        *,
        can_sample: bool = False,
        can_decompose: bool = False,
        node_id: str = "root",
        width: int = 2,
        samples_per_child: int = 1,
        node_count: int = 1,
        budget_left: float = math.inf,
        samples_spent: int = 0,
        max_samples: int = 0,
    ) -> Decision:
        """Pick the action with the most negative marginal energy.

        Only actions whose upfront purchase the pool can cover are
        considered: one sample for "sample", the planning call plus one
        child sample for "decompose" (the harness charges child samples
        incrementally behind their own decide gates, and re-checks that a
        layer can start before charging the plan — this is policy, not
        bookkeeping). ``samples_spent``/``max_samples`` are context for the
        log, not a window: the harness bounds each window itself, and a
        reopened node's accumulated ``node_failures`` already make repeat
        windows progressively harder to justify.
        """
        if node_count < 1:
            raise ValueError("node_count must be at least 1")
        if width < 1:
            raise ValueError("width must be at least 1")
        if samples_per_child < 0:
            raise ValueError("samples_per_child must be non-negative")
        if samples_spent < 0:
            raise ValueError("samples_spent must be non-negative")
        if budget_left < 0:
            budget_left = 0.0

        p = self.p_hat(node_id)
        credit = self.beta * self.value / max(1, node_count)
        margins: dict[str, float] = {"prune": 0.0}
        considered: list[tuple[str, float]] = []
        excluded: list[str] = []

        if can_sample:
            if budget_left + 1e-9 >= self.sample_cost:
                margin = self.alpha * self.sample_cost - p * credit
                margins["sample"] = margin
                considered.append(("sample", margin))
            else:
                excluded.append("sample")
        if can_decompose:
            # Affordability is the minimal live package — the plan call
            # plus one child sample. The harness charges the plan
            # immediately and then buys child samples one at a time, each
            # behind its own decide(can_sample=True) gate, so pricing the
            # whole layer up front here would silently refuse structure
            # the incremental mechanics can actually buy.
            upfront = self.plan_cost + self.sample_cost
            if budget_left + 1e-9 >= upfront:
                # Expected-value pricing: every window stops at its first
                # kernel success, so with q = min(1, child_boost * p) as
                # a child's per-sample success,
                #   per_child = 1 - (1 - q) ** spc   window success
                #   E         = per_child / q        expected samples
                # (q -> 0 is spc, q -> 1 is 1). The width child windows
                # always run; the assembly window runs only when every
                # child proved, so it is weighted by per_child ** width
                # in the spend and in p_d.
                q = min(1.0, self.child_boost * p)
                fail = (1.0 - q) ** samples_per_child
                per_child = 1.0 - fail
                expected_window = per_child / q
                package = (width + per_child ** width) * expected_window
                p_d = per_child ** width * self.assembly_p
                margin = (
                    self.alpha * self.plan_cost
                    + self.gamma
                    + self.alpha * self.sample_cost * package
                    + self.delta * width
                    - p_d * credit
                )
                margins["decompose"] = margin
                considered.append(("decompose", margin))
            else:
                excluded.append("decompose")

        if not considered:
            action = "prune"
            reason = "budget" if excluded else "no_action"
        else:
            best_action, best_margin = min(considered, key=lambda item: item[1])
            if best_margin < 0.0:
                action = best_action
                reason = "negative_margin"
            else:
                action = "prune"
                reason = "no_negative_margin"

        decision = Decision(action=action, p_hat=p, margins=margins, reason=reason)
        entry: dict[str, Any] = {
            "node_id": node_id,
            "action": action,
            "p_hat": round(p, 4),
            "margins": {name: round(v, 4) for name, v in margins.items()},
            "reason": reason,
            "excluded_budget": excluded,
            "node_count": node_count,
            "budget_left": round(budget_left, 3) if math.isfinite(budget_left) else None,
        }
        if can_sample:
            entry["samples_spent"] = samples_spent
            entry["max_samples"] = max_samples
        if can_decompose:
            entry["width"] = width
            entry["samples_per_child"] = samples_per_child
        self.decisions.append(entry)
        return decision

    # -- reporting -------------------------------------------------------------

    def report(self) -> dict[str, Any]:
        """Per-theorem decisions plus run-level estimate snapshot.

        ``p_hat`` is the run-level estimate (no node-local penalty — that
        is what ``node_p_hats`` carries, for nodes that failed locally).
        """
        run_p_hat = (self.prior_alpha + self.successes) / (
            self.prior_alpha + self.prior_beta + self.successes + self.failures
        )
        return {
            "task_id": self.task_id,
            "successes": self.successes,
            "failures": self.failures,
            "p_hat": round(run_p_hat, 4),
            "node_p_hats": {
                node_id: round(self.p_hat(node_id), 4)
                for node_id in sorted(self.node_failures)
            },
            "decisions": [dict(entry) for entry in self.decisions],
        }
