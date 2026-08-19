"""Energy / free-energy-like objective (Section 19).

A unified scalar the system attempts to minimize:

    E = alpha*C + beta*U + gamma*R + delta*S

where C = computational cost (budget spent), U = unresolved uncertainty at
the end of the run, R = communication cost (messages broadcast), and
S = structural complexity (agents materialized). "Energy" is not physical;
it is the resource-constrained optimization objective that balances solving
the task against the cost of the cognitive structure used.

Every runtime outcome exposes the four components (``budget_spent``,
``uncertainty``, ``broadcasts``, ``num_agents``), so energy can be
recomputed with any weights after the fact.
"""

from __future__ import annotations

from typing import Any


def energy(
    cost: float,
    uncertainty: float,
    communication: float,
    structure: float,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    delta: float = 1.0,
) -> float:
    """Weighted sum of the four resource terms (Section 19)."""
    for name, value in (
        ("cost", cost),
        ("uncertainty", uncertainty),
        ("communication", communication),
        ("structure", structure),
    ):
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    return (
        alpha * cost + beta * uncertainty + gamma * communication + delta * structure
    )


def energy_from_outcome(
    outcome: dict[str, Any],
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    delta: float = 1.0,
) -> float:
    """Energy of a runtime outcome dict.

    Maps the outcome fields onto the Section 19 terms:
    C = ``budget_spent``, U = ``uncertainty`` (unresolved at the end of the
    run), R = ``broadcasts`` (one communication unit per broadcast),
    S = ``num_agents``.
    """
    return energy(
        outcome.get("budget_spent", 0.0),
        outcome.get("uncertainty", 0.0),
        outcome.get("broadcasts", 0),
        outcome.get("num_agents", 0),
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        delta=delta,
    )
