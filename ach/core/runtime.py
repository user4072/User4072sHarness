"""Runtime loop (Section 46).

The runtime owns the agent population, memory store, scheduler, budget pool, and
topology, and steps agents until the task is complete or resources run out.
"""

from __future__ import annotations

from typing import Any

from ach.core.agent import Agent
from ach.core.types import AgentStatus, Decision, DecisionKind, Message, TaskState
from ach.core.uncertainty import majority_vote
from ach.memory.memory import MemoryStore
from ach.scheduling.resource_manager import Budget
from ach.scheduling.scheduler import Scheduler
from ach.inference.base import InferenceEngine
from ach.topology.coarse_graining import CoarseGrainer
from ach.topology.graph import AgentGraph
from ach.topology.manager import TopologyManager
from ach.topology.routing import Router


class AdaptivePolicy:
    """The first adaptive mechanism (Section 59).

    Rule: if a solver's uncertainty is high, escalate verification. The
    escalation mechanism is chosen by ``escalation``:

    - ``"critic"``: spawn an independent critic agent to verify the claim; the
      critic's verdict can override the solver's answer.
    - ``"ensemble"``: spawn ``ensemble_size - 1`` additional solver agents with
      the same goal and adopt the majority vote (Phase 2 multi-agent).

    Uncertainty comes from the model's self-report when available, otherwise it
    is measured by the Harness itself via an optional estimator (e.g.
    self-consistency). This keeps the mechanism working with models that ignore
    the structured-output protocol.

    Set ``always_spawn=True`` to escalate every answer regardless of uncertainty
    (the fixed-pipeline / fixed-ensemble baseline).
    """

    def __init__(
        self,
        uncertainty_threshold: float = 0.5,
        enabled: bool = True,
        estimator=None,
        always_spawn: bool = False,
        escalation: str = "critic",
        ensemble_size: int = 3,
    ):
        if escalation not in ("critic", "ensemble"):
            raise ValueError(f"unknown escalation mechanism: {escalation}")
        if ensemble_size < 2:
            raise ValueError("ensemble escalation needs at least 2 solvers")
        self.uncertainty_threshold = uncertainty_threshold
        self.enabled = enabled
        self.estimator = estimator
        self.always_spawn = always_spawn
        self.escalation = escalation
        self.ensemble_size = ensemble_size

    def measure_uncertainty(
        self, agent: Agent, decision: Decision, allocate=None
    ) -> tuple[float | None, str | None]:
        """Return ``(uncertainty, consensus)``.

        ``consensus`` is the majority-vote answer when an estimator was used,
        otherwise None. Either value may be None when unknown.
        """
        if decision.uncertainty is not None:
            return float(decision.uncertainty), None
        if self.estimator is not None:
            result = self.estimator.estimate(agent, decision, allocate=allocate)
            return result.uncertainty, result.consensus
        return None, None

    def should_escalate(self, uncertainty: float | None) -> bool:
        """Decide whether the answer needs additional verification."""
        if not self.enabled:
            return False
        if self.always_spawn:
            return True
        if uncertainty is None:
            return False
        return uncertainty >= self.uncertainty_threshold

    # Backwards-compatible alias (escalation used to always mean "spawn critic").
    should_spawn_critic = should_escalate

    def critic_spec(self, agent: Agent, decision: Decision, task_goal: str = "") -> dict[str, Any]:
        return {
            "goal": f"Verify claim: {decision.content[:200]}",
            "role": "critic",
            "suffix": "critic",
            "claim": decision.content,
            # The critic needs the original problem to verify independently.
            "task_goal": task_goal or agent.goal,
        }


class Runtime:
    """Minimal Harness: virtual agents, one memory, one scheduler.

    With ``policy=None`` this is the Phase 1 static harness (one agent, no
    adaptation). With an :class:`AdaptivePolicy` it becomes the Section 59
    experiment: escalate (critic or ensemble) when uncertainty is high.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        *,
        budget: float = 100.0,
        policy: AdaptivePolicy | None = None,
        priority=None,
        decomposer=None,
        consolidator=None,
        skill_cost: float = 0.1,
        coarse_grain: bool = False,
        rewire_every: int = 0,
        similarity_threshold: float = 0.3,
        shortcut_probability: float = 0.05,
        topology_seed: int = 0,
    ):
        self.engine = engine
        self.budget_pool = Budget(total=budget)
        self.memory = MemoryStore()
        self.scheduler = Scheduler(priority=priority)
        self.graph = AgentGraph()
        self.agents: dict[str, Agent] = {}
        # The router sees the live agent registry so spawned agents are
        # reachable immediately.
        self.router = Router(self.graph, self.agents)
        self.trace: list[dict[str, Any]] = []
        self.policy = policy
        # Phase 5: optional task decomposition (Section 21).
        self.decomposer = decomposer
        self._decomposition = None
        self._subtask_answers: dict[str, str] = {}
        # Phase 7: optional skill consolidation (Sections 14-16). A cached
        # skill answers without inference, at ``skill_cost`` budget.
        self.consolidator = consolidator
        self.skill_cost = skill_cost
        # Phase 8: optional coarse-graining of the final agent population
        # into higher-level agents (Sections 22-23).
        self.coarse_grain = coarse_grain
        self._clusters: list = []
        self._compression = 0.0
        self._primary_id = "agent-0"
        # Phase 3: dynamic topology. rewire_every > 0 enables periodic
        # similarity/shortcut rewiring of the agent graph.
        self.rewire_every = rewire_every
        self.topology: TopologyManager | None = None
        if rewire_every > 0:
            self.topology = TopologyManager(
                self.graph,
                similarity_threshold=similarity_threshold,
                shortcut_probability=shortcut_probability,
                seed=topology_seed,
            )
        self._rewire_counter = 0
        self._rewires = 0
        self._broadcasts = 0
        # Phase 6: metacognition observes these. Each entry records the
        # uncertainty that triggered an escalation and whether it changed the
        # final answer ("overridden").
        self._escalation_log: list[dict[str, Any]] = []
        self._pending_ensemble_record: dict[str, Any] | None = None
        self._ensemble_votes: list[str] = []
        self._ensemble_expected = 0

    # -- setup ----------------------------------------------------

    def add_agent(self, agent: Agent) -> Agent:
        self.agents[agent.id] = agent
        self.graph.add_node(agent.id)
        agent.status = AgentStatus.ACTIVE
        return agent

    def run(self, task: TaskState, *, max_steps: int = 100) -> dict[str, Any]:
        """Run the loop until the task completes, a limit is hit, or budget is gone."""
        self._ensemble_votes = []
        self._ensemble_expected = 0
        self._decomposition = (
            self.decomposer.decompose(task.goal) if self.decomposer is not None else None
        )
        self._subtask_answers = {}

        # Cost-aware inference hierarchy (Section 16): a consolidated skill
        # answers cheaper than any engine call.
        if self.consolidator is not None:
            skill = self.consolidator.lookup(task.goal)
            if skill is not None:
                self.budget_pool.spend(self.skill_cost)
                task.mark_complete()
                self.trace.append(
                    {"event": "skill_hit", "agent": "harness", "content": skill.id}
                )
                return self._outcome(
                    task,
                    str(skill.spec.get("cached_answer", "")),
                    steps=0,
                    critics_spawned=0,
                    critic_overrides=0,
                    ensemble_spawned=0,
                    skill_used=skill.id,
                )

        agent = self.add_agent(Agent(id=self._primary_id, goal=task.goal, engine=self.engine))
        # The primary solver steps before any pre-registered agents. Reinsert
        # in place so the router's reference to this dict stays valid.
        for key in list(self.agents):
            if key != agent.id:
                self.agents[key] = self.agents.pop(key)
        self.trace.append({"event": "spawn", "agent": agent.id})

        if self._decomposition is not None:
            # The orchestrator oversees; subtask agents solve the pieces.
            agent.status = AgentStatus.WAITING
            for index, subgoal in enumerate(self._decomposition.subgoals, start=1):
                subtask = Agent(
                    id=f"{self._primary_id}.s{index}",
                    goal=subgoal,
                    engine=self.engine,
                    role="subtask",
                )
                self.add_agent(subtask)
                self.graph.connect(agent.id, subtask.id)
            self.trace.append(
                {
                    "event": "decompose",
                    "agent": agent.id,
                    "content": f"{len(self._decomposition.subgoals)} subtasks",
                }
            )

        steps = 0
        answer = None
        critics_spawned = 0
        critic_overrides = 0
        ensemble_spawned = 0
        self._rewire_counter = 0
        self._rewires = 0
        self._broadcasts = 0
        self._escalation_log = []
        self._pending_ensemble_record = None
        self._clusters = []
        self._compression = 0.0
        self._primary_id = "agent-0"
        while not task.is_complete() and steps < max_steps and not self.budget_pool.exhausted():
            if self.topology is not None and self._rewire_counter % self.rewire_every == 0:
                for event, source, target in self.topology.rewire(self.agents):
                    self.trace.append(
                        {"event": f"rewire_{event}", "agent": source, "content": target}
                    )
                self._rewires += 1
            self._rewire_counter += 1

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

                    if current.role == "subtask":
                        self._subtask_answers[current.id] = decision.content
                        self.trace.append(
                            {
                                "event": "subtask_result",
                                "agent": current.id,
                                "content": decision.content[:200],
                            }
                        )
                        if len(self._subtask_answers) >= len(self._decomposition.subgoals):
                            composer = self._spawn_composer()
                            self.trace.append(
                                {
                                    "event": "compose",
                                    "agent": composer.id,
                                    "content": composer.goal[:200],
                                }
                            )
                        continue

                    if current.role == "composer":
                        answer = decision.content
                        task.mark_complete()
                        break

                    if current.role == "ensemble":
                        done = self._collect_ensemble_vote(current, decision)
                        if done:
                            answer = majority_vote(self._ensemble_votes)
                            if self._pending_ensemble_record is not None:
                                self._pending_ensemble_record["overridden"] = (
                                    answer != self._ensemble_votes[0]
                                )
                                self._pending_ensemble_record = None
                            self.trace.append(
                                {
                                    "event": "ensemble_result",
                                    "agent": current.id,
                                    "content": answer[:200],
                                }
                            )
                            task.mark_complete()
                            break
                        continue

                    if self.policy is not None:
                        uncertainty, consensus = self.policy.measure_uncertainty(
                            current,
                            decision,
                            allocate=lambda: self.budget_pool.spend(
                                self.scheduler.allocate(current)
                            ),
                        )
                        self.trace.append(
                            {
                                "event": "uncertainty",
                                "agent": current.id,
                                "content": str(uncertainty),
                            }
                        )
                        # Record the measurement so priority-aware scheduling
                        # can favor uncertain agents when budget is scarce.
                        current.state["uncertainty"] = uncertainty
                        if self.policy.should_escalate(uncertainty):
                            if self.policy.escalation == "ensemble":
                                members = self._spawn_ensemble(current, decision)
                                ensemble_spawned += len(members)
                                self.trace.append(
                                    {
                                        "event": "spawn_ensemble",
                                        "agent": current.id,
                                        "content": decision.content[:200],
                                    }
                                )
                                self._escalation_log.append(
                                    {
                                        "mechanism": "ensemble",
                                        "agent": current.id,
                                        "uncertainty": uncertainty,
                                        "overridden": False,
                                    }
                                )
                                self._pending_ensemble_record = self._escalation_log[-1]
                            else:
                                critic = self._spawn_critic(current, decision, task.goal)
                                critics_spawned += 1
                                self.trace.append(
                                    {
                                        "event": "spawn_critic",
                                        "agent": critic.id,
                                        "content": decision.content[:200],
                                    }
                                )
                                self._escalation_log.append(
                                    {
                                        "mechanism": "critic",
                                        "agent": critic.id,
                                        "uncertainty": uncertainty,
                                        "overridden": False,
                                    }
                                )
                            # Solver parks until the escalation resolves.
                            current.status = AgentStatus.WAITING
                            continue

                        # No escalation: adopt the majority vote when one exists.
                        if consensus:
                            decision = Decision(
                                kind=DecisionKind.ANSWER,
                                content=consensus,
                                uncertainty=uncertainty,
                            )

                    answer = decision.content
                    task.mark_complete()
                    break

            movement = [a.id for a in self.agents.values() if a.status is AgentStatus.ACTIVE]
            if not movement:
                break

        final_answer = answer or self.agents[self._primary_id].decide().content
        # Consolidate completed answers so repeated tasks become cheap skills.
        if (
            self.consolidator is not None
            and answer is not None
            and task.state == "COMPLETED"
        ):
            self.consolidator.record(task.goal, answer)
        if self.coarse_grain:
            self._coarse_grain()
        return self._outcome(
            task,
            final_answer,
            steps=steps,
            critics_spawned=critics_spawned,
            critic_overrides=critic_overrides,
            ensemble_spawned=ensemble_spawned,
        )

    def _coarse_grain(self) -> None:
        """Compress the final population into higher-level agents (Section 22).

        Each connected component with two or more agents becomes a cluster;
        the cluster's majority answer is materialized as a meta-agent that
        records the merge of its members.
        """
        grainer = CoarseGrainer(self.graph)
        self._compression = grainer.compression(self.agents)
        self._clusters = grainer.clusters(self.agents)
        for cluster in self._clusters:
            if len(cluster.members) < 2:
                continue  # nothing to compress
            meta = grainer.materialize(cluster, self.agents, self.engine)
            self.add_agent(meta)
            self.graph.connect(cluster.representative, meta.id)
            self.trace.append(
                {
                    "event": "coarse_grain",
                    "agent": meta.id,
                    "content": cluster.summary[:200],
                }
            )

    def _outcome(
        self,
        task: TaskState,
        answer: str,
        *,
        steps: int,
        critics_spawned: int,
        critic_overrides: int,
        ensemble_spawned: int,
        skill_used: str | None = None,
    ) -> dict[str, Any]:
        return {
            "task_state": task.state,
            "answer": answer,
            "steps": steps,
            "budget_spent": self.budget_pool.total - self.budget_pool.remaining,
            "budget_exhausted": self.budget_pool.exhausted(),
            "total_tokens": sum(a.stats.total_tokens for a in self.agents.values()),
            "num_agents": len(self.agents),
            "critics_spawned": critics_spawned,
            "critic_overrides": critic_overrides,
            "ensemble_spawned": ensemble_spawned,
            "decomposed": self._decomposition is not None,
            "subtasks": len(self._subtask_answers),
            "resamples": sum(len(a.samples) for a in self.agents.values()),
            "rewires": self._rewires,
            "broadcasts": self._broadcasts,
            "escalations": list(self._escalation_log),
            "edges": self.graph.edge_count(),
            "diversity": self.topology.diversity(self.agents) if self.topology else 0.0,
            "skill_used": skill_used,
            "clusters": [
                {
                    "id": cluster.cluster_id,
                    "members": list(cluster.members),
                    "representative": cluster.representative,
                    "summary": cluster.summary,
                }
                for cluster in self._clusters
            ],
            "compression": self._compression,
        }

    def _apply(self, task: TaskState, agent: Agent, decision) -> None:
        if decision.kind is DecisionKind.STORE_MEMORY and decision.memory:
            for kind, content in decision.memory:
                self.memory.add(content, kind=kind)
        elif decision.kind is DecisionKind.SPAWN and decision.spawn_spec:
            child = agent.spawn(decision.spawn_spec)
            self.add_agent(child)
        elif decision.kind is DecisionKind.MESSAGE:
            for message in decision.messages:
                if not message.sender:
                    message.sender = agent.id
                self.router.route(message)
        elif decision.kind is DecisionKind.TERMINATE:
            agent.terminate()

    def _spawn_critic(self, solver: Agent, decision: Decision, task_goal: str = "") -> Agent:
        spec = self.policy.critic_spec(solver, decision, task_goal)
        critic = Agent(
            id=f"{solver.id}.critic",
            goal=spec["goal"],
            engine=self.engine,
            role="critic",
        )
        critic.state["claim"] = spec["claim"]
        critic.state["task_goal"] = spec["task_goal"]
        critic.state["solver"] = solver.id
        self.add_agent(critic)
        self.graph.connect(solver.id, critic.id)
        return critic

    def _spawn_ensemble(self, solver: Agent, decision: Decision) -> list[Agent]:
        """Spawn additional solvers for a majority-vote verification.

        The original solver's answer is the first vote; each spawned member
        contributes one more. Members re-solve the original goal independently.
        """
        self._ensemble_votes = [decision.content]
        self._ensemble_expected = self.policy.ensemble_size
        members: list[Agent] = []
        for index in range(2, self.policy.ensemble_size + 1):
            member = Agent(
                id=f"{solver.id}.e{index}",
                goal=solver.goal,
                engine=self.engine,
                role="ensemble",
            )
            self.add_agent(member)
            self.graph.connect(solver.id, member.id)
            members.append(member)
        return members

    def _spawn_composer(self) -> Agent:
        """Compose subtask results into one higher-level agent (Section 21).

        The composer's goal embeds the partial answers; its state records the
        merge (``merged_from``), so the hierarchy is visible in the trace.
        """
        count = len(self._decomposition.subgoals)
        results = [
            self._subtask_answers[f"{self._primary_id}.s{index}"]
            for index in range(1, count + 1)
        ]
        composer = Agent(
            id=f"{self._primary_id}.composer",
            goal=self._decomposition.combine.format(*results),
            engine=self.engine,
            role="composer",
        )
        self.add_agent(composer)
        for index in range(1, count + 1):
            composer.merge(self.agents[f"{self._primary_id}.s{index}"])
        self.graph.connect(self._primary_id, composer.id)
        return composer

    def _collect_ensemble_vote(self, member: Agent, decision: Decision) -> bool:
        """Record an ensemble member's answer; return True when voting is done."""
        self._ensemble_votes.append(decision.content)
        self.trace.append(
            {
                "event": "ensemble_vote",
                "agent": member.id,
                "content": decision.content[:200],
            }
        )
        return len(self._ensemble_votes) >= self._ensemble_expected

    def _apply_critic_verdict(self, critic: Agent, decision: Decision) -> tuple[str | None, bool]:
        """Return ``(final_answer, was_overridden)`` given a critic decision.

        ``was_overridden`` is True only when the critic's correction replaces the
        solver's answer (verdict INCORRECT). A CORRECT verdict lets the solver's
        original answer stand and is not counted as an override.
        """
        solver_id = critic.state.get("solver")
        solver = self.agents.get(solver_id) if solver_id else None
        verdict = (decision.verdict or "").upper()
        overridden = verdict == "INCORRECT" and bool(decision.correction)
        for entry in self._escalation_log:
            if entry["agent"] == critic.id:
                entry["overridden"] = overridden
        self.trace.append(
            {
                "event": "critic_verdict",
                "agent": critic.id,
                "content": verdict or "UNKNOWN",
            }
        )
        if overridden:
            # Local interaction (Section 9.1): tell the critic's neighbors the
            # claim was wrong and what the corrected answer is.
            self._broadcast(critic, f"Correction: {decision.correction}")
            return decision.correction, True
        if solver is not None:
            return solver.decide().content, False
        return None, False

    def _broadcast(self, agent: Agent, claim: str) -> None:
        """Send a message to all graph neighbors of ``agent``."""
        message = Message(sender=agent.id, receiver=None, claim=claim)
        self.router.route(message)
        self._broadcasts += 1
        self.trace.append(
            {"event": "broadcast", "agent": agent.id, "content": claim[:200]}
        )
