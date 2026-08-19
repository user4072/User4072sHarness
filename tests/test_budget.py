"""Tests for budget and scheduler."""

from __future__ import annotations

import pytest

from ach.core.types import AgentStatus
from ach.scheduling.resource_manager import Budget
from ach.scheduling.scheduler import Scheduler


class _FakeAgent:
    def __init__(self, status, budget=None):
        self.status = status
        if budget is not None:
            self.budget = budget
        self.state: dict = {}


def test_budget_spend():
    b = Budget(total=10.0)
    spent = b.spend(3.0)
    assert spent == 3.0
    assert b.remaining == 7.0


def test_budget_cannot_overspend():
    b = Budget(total=5.0)
    spent = b.spend(10.0)
    assert spent == 5.0
    assert b.remaining == 0.0
    assert b.exhausted()


def test_budget_negative_total_raises():
    with pytest.raises(ValueError):
        Budget(total=-1.0)


def test_budget_can_afford():
    b = Budget(total=10.0)
    assert b.can_afford(5.0)
    assert not b.can_afford(11.0)


def test_scheduler_selects_active_only():
    scheduler = Scheduler()
    agents = [
        _FakeAgent(AgentStatus.ACTIVE),
        _FakeAgent(AgentStatus.SLEEPING),
        _FakeAgent(AgentStatus.TERMINATED),
        _FakeAgent(AgentStatus.ACTIVE),
    ]
    selected = scheduler.select_agents(agents)
    assert len(selected) == 2


def test_scheduler_allocate_default():
    scheduler = Scheduler(default_budget=2.5)
    assert scheduler.allocate(_FakeAgent(AgentStatus.ACTIVE)) == 2.5


def test_scheduler_allocate_honors_agent_budget():
    scheduler = Scheduler(default_budget=1.0)
    agent = _FakeAgent(AgentStatus.ACTIVE, budget=3.0)
    assert scheduler.allocate(agent) == 3.0


def test_scheduler_allocate_honors_one_shot_request():
    scheduler = Scheduler(default_budget=1.0)
    agent = _FakeAgent(AgentStatus.ACTIVE, budget=3.0)
    agent.state["requested_budget"] = 7.0
    # The request wins over the standing budget...
    assert scheduler.allocate(agent) == 7.0
    # ...and is consumed: the next allocation falls back.
    assert "requested_budget" not in agent.state
    assert scheduler.allocate(agent) == 3.0


def test_scheduler_allocate_ignores_non_positive_budget():
    scheduler = Scheduler(default_budget=2.0)
    assert scheduler.allocate(_FakeAgent(AgentStatus.ACTIVE, budget=0.0)) == 2.0
