"""Scheduling and resource allocation.

Phase 1 has a single agent, so the scheduler is deliberately simple: it selects
all active agents and hands out budget. This gives a clean seam for later phases
(dynamic topology, spawn/merge, metacognition).
"""

from __future__ import annotations

from ach.core.types import AgentStatus


class Scheduler:
    """Selects agents to run and allocates their per-step budget."""

    def __init__(self, default_budget: float = 1.0):
        self.default_budget = default_budget

    def select_agents(self, agents: list) -> list:
        """Return agents eligible to run this step."""
        return [a for a in agents if a.status is AgentStatus.ACTIVE]

    def allocate(self, agent) -> float:
        """Return the budget for the agent's next reasoning step."""
        return self.default_budget
