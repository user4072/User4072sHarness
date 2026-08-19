"""Priority functions for budget-aware scheduling (Section 18).

The scheduler decides who runs first based on priority. The first concrete
signal is uncertainty: an agent the Harness has measured as uncertain is more
worth additional computation than one that is already confident.
"""

from __future__ import annotations


def uncertainty_priority(agent) -> float:
    """Higher measured uncertainty -> higher scheduling priority.

    Reads the uncertainty the runtime last recorded in the agent's state;
    agents that have not been measured yet get priority 0.
    """
    value = agent.state.get("uncertainty")
    if isinstance(value, (int, float)):
        return float(value)
    return 0.0
