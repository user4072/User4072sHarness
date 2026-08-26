"""Scheduling and resource allocation.

The scheduler selects which agents run and how much budget they receive.
Phase 4 (Section 18) adds priority-aware selection: when budget is scarce,
high-priority agents act first. The priority function is pluggable so later
phases can weigh uncertainty, task importance, or historical success.
"""

from __future__ import annotations

from collections.abc import Callable

from ach.core.types import AgentStatus


class Scheduler:
    """Selects agents to run and allocates their per-step budget."""

    def __init__(self, default_budget: float = 1.0, priority: Callable | None = None):
        self.default_budget = default_budget
        # Optional priority(agent) -> float. Higher-priority agents are
        # selected first, which matters when the shared pool runs dry
        # mid-step. None preserves insertion order (Phase 1 behavior).
        self.priority = priority

    def select_agents(self, agents: list) -> list:
        """Return agents eligible to run this step, highest priority first."""
        active = [a for a in agents if a.status is AgentStatus.ACTIVE]
        if self.priority is None:
            return active
        # sorted() is stable, so equal priorities keep insertion order.
        return sorted(active, key=self.priority, reverse=True)

    def allocate(self, agent) -> float:
        """Return the budget for the agent's next reasoning step.

        Honors per-agent requests (Section 18): a one-shot request made via
        ``Agent.request_resource`` wins and is consumed, then the agent's
        standing ``budget``; agents with neither fall back to
        ``default_budget``.
        """
        state = getattr(agent, "state", None)
        if isinstance(state, dict):
            requested = state.pop("requested_budget", None)
            if isinstance(requested, (int, float)) and requested > 0:
                return float(requested)
        budget = getattr(agent, "budget", None)
        if isinstance(budget, (int, float)) and budget > 0:
            return float(budget)
        return self.default_budget
