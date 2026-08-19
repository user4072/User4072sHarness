"""Runtime loop (Section 46).

The runtime owns the agent population, memory store, scheduler, budget pool, and
topology, and steps agents until the task is complete or resources run out.
"""

from __future__ import annotations

from typing import Any

from ach.core.agent import Agent
from ach.core.types import AgentStatus, DecisionKind, TaskState
from ach.memory.memory import MemoryStore
from ach.scheduling.resource_manager import Budget
from ach.scheduling.scheduler import Scheduler
from ach.inference.base import InferenceEngine
from ach.topology.graph import AgentGraph


class Runtime:
    """Minimal static Harness: one virtual agent, one memory, one scheduler."""

    def __init__(self, engine: InferenceEngine, *, budget: float = 100.0):
        self.engine = engine
        self.budget_pool = Budget(total=budget)
        self.memory = MemoryStore()
        self.scheduler = Scheduler()
        self.graph = AgentGraph()
        self.agents: dict[str, Agent] = {}
        self.trace: list[dict[str, Any]] = []

    # -- setup ----------------------------------------------------

    def add_agent(self, agent: Agent) -> Agent:
        self.agents[agent.id] = agent
        self.graph.add_node(agent.id)
        agent.status = AgentStatus.ACTIVE
        return agent

    def run(self, task: TaskState, *, max_steps: int = 100) -> dict[str, Any]:
        """Run the loop until the task completes, a limit is hit, or budget is gone."""
        agent = self.add_agent(Agent(id="agent-0", goal=task.goal, engine=self.engine))
        self.trace.append({"event": "spawn", "agent": agent.id})

        steps = 0
        answer = None
        while not task.is_complete() and steps < max_steps and not self.budget_pool.exhausted():
            for current in self.scheduler.select_agents(list(self.agents.values())):
                allocation = self.scheduler.allocate(current)
                spent = self.budget_pool.spend(allocation)
                if spent <= 0:
                    continue

                current.observe(task, environment={})
                decision = current.reason(budget=spent)
                steps += 1
                self._apply(task, current, decision)
                self.trace.append(
                    {
                        "event": decision.kind.value,
                        "agent": current.id,
                        "content": decision.content[:200],
                    }
                )
                if decision.kind is DecisionKind.ANSWER:
                    answer = decision.content
                    task.mark_complete()
                    break

            movement = [a.id for a in self.agents.values() if a.status is AgentStatus.ACTIVE]
            if not movement:
                break

        final_answer = answer or self.agents["agent-0"].decide().content
        return {
            "task_state": task.state,
            "answer": final_answer,
            "steps": steps,
            "budget_spent": self.budget_pool.total - self.budget_pool.remaining,
            "total_tokens": sum(a.stats.total_tokens for a in self.agents.values()),
            "num_agents": len(self.agents),
        }

    def _apply(self, task: TaskState, agent: Agent, decision) -> None:
        if decision.kind is DecisionKind.STORE_MEMORY and decision.memory:
            for kind, content in decision.memory:
                self.memory.add(content, kind=kind)
        elif decision.kind is DecisionKind.SPAWN and decision.spawn_spec:
            child = agent.spawn(decision.spawn_spec)
            self.add_agent(child)
        elif decision.kind is DecisionKind.TERMINATE:
            agent.terminate()
