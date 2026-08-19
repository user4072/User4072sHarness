"""Runtime loop (Section 46).

The runtime owns the agent population, memory store, scheduler, budget pool, and
topology, and steps agents until the task is complete or resources run out.
"""

from __future__ import annotations

from typing import Any

from ach.core.agent import Agent
from ach.core.types import AgentStatus, Decision, DecisionKind, TaskState
from ach.memory.memory import MemoryStore
from ach.scheduling.resource_manager import Budget
from ach.scheduling.scheduler import Scheduler
from ach.inference.base import InferenceEngine
from ach.topology.graph import AgentGraph


class AdaptivePolicy:
    """The first adaptive mechanism (Section 59).

    Rule: if a solver's reported uncertainty is high, spawn an independent
    critic agent to verify the claim. The critic's verdict can override the
    solver's answer.
    """

    def __init__(self, uncertainty_threshold: float = 0.5, enabled: bool = True):
        self.uncertainty_threshold = uncertainty_threshold
        self.enabled = enabled

    def should_spawn_critic(self, decision: Decision) -> bool:
        if not self.enabled:
            return False
        if decision.kind is not DecisionKind.ANSWER:
            return False
        uncertainty = decision.uncertainty
        if uncertainty is None:
            return False
        return uncertainty >= self.uncertainty_threshold

    def critic_spec(self, agent: Agent, decision: Decision) -> dict[str, Any]:
        return {
            "goal": f"Verify claim: {decision.content[:200]}",
            "role": "critic",
            "suffix": "critic",
            "claim": decision.content,
        }


class Runtime:
    """Minimal Harness: virtual agents, one memory, one scheduler.

    With ``policy=None`` this is the Phase 1 static harness (one agent, no
    adaptation). With an :class:`AdaptivePolicy` it becomes the Section 59
    experiment: spawn a critic when uncertainty is high.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        *,
        budget: float = 100.0,
        policy: AdaptivePolicy | None = None,
    ):
        self.engine = engine
        self.budget_pool = Budget(total=budget)
        self.memory = MemoryStore()
        self.scheduler = Scheduler()
        self.graph = AgentGraph()
        self.agents: dict[str, Agent] = {}
        self.trace: list[dict[str, Any]] = []
        self.policy = policy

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
        critics_spawned = 0
        critic_overrides = 0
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
                    if current.role == "critic":
                        final, overridden = self._apply_critic_verdict(current, decision)
                        if final is not None:
                            answer = final
                        if overridden:
                            critic_overrides += 1
                        task.mark_complete()
                        break

                    if self.policy is not None and self.policy.should_spawn_critic(decision):
                        critic = self._spawn_critic(current, decision)
                        critics_spawned += 1
                        self.trace.append(
                            {
                                "event": "spawn_critic",
                                "agent": critic.id,
                                "content": decision.content[:200],
                            }
                        )
                        # Solver parks until the critic rules.
                        current.status = AgentStatus.WAITING
                        continue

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
            "critics_spawned": critics_spawned,
            "critic_overrides": critic_overrides,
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

    def _spawn_critic(self, solver: Agent, decision: Decision) -> Agent:
        spec = self.policy.critic_spec(solver, decision)
        critic = Agent(
            id=f"{solver.id}.critic",
            goal=spec["goal"],
            engine=self.engine,
            role="critic",
        )
        critic.state["claim"] = spec["claim"]
        critic.state["solver"] = solver.id
        self.add_agent(critic)
        self.graph.connect(solver.id, critic.id)
        return critic

    def _apply_critic_verdict(self, critic: Agent, decision: Decision) -> tuple[str | None, bool]:
        """Return ``(final_answer, was_overridden)`` given a critic decision.

        ``was_overridden`` is True only when the critic's correction replaces the
        solver's answer (verdict INCORRECT). A CORRECT verdict lets the solver's
        original answer stand and is not counted as an override.
        """
        solver_id = critic.state.get("solver")
        solver = self.agents.get(solver_id) if solver_id else None
        verdict = (decision.verdict or "").upper()
        self.trace.append(
            {
                "event": "critic_verdict",
                "agent": critic.id,
                "content": verdict or "UNKNOWN",
            }
        )
        if verdict == "INCORRECT" and decision.correction:
            return decision.correction, True
        if solver is not None:
            return solver.decide().content, False
        return None, False
