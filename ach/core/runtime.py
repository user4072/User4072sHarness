"""Runtime loop (Section 46).

The runtime owns the agent population, memory store, scheduler, budget pool, and
topology, and steps agents until the task is complete or resources run out.
"""

from __future__ import annotations

from typing import Any

from ach.core.agent import Agent
from ach.core.cognition import cognition_from_outcome
from ach.core.energy import energy_from_outcome
from ach.core.information_value import information_value
from ach.core.lifecycle import LifecyclePolicy, reap
from ach.core.types import AgentStatus, Decision, DecisionKind, Message, TaskState
from ach.core.uncertainty import majority_vote, trace_disagreement, vote_margin
from ach.inference.base import InferenceEngine
from ach.memory.memory import MemoryStore
from ach.scheduling.resource_manager import Budget
from ach.scheduling.scheduler import Scheduler
from ach.topology.coarse_graining import CoarseGrainer
from ach.topology.graph import AgentGraph
from ach.topology.manager import ShortcutSource, TopologyManager
from ach.topology.routing import Router
from ach.topology.states import TopologyState, TopologyStateMachine


class AdaptivePolicy:
    """The first adaptive mechanism (Section 59).

    Rule: if a solver's uncertainty is high, escalate verification. The
    escalation mechanism is chosen by ``escalation``:

    - ``"critic"``: spawn an independent critic agent to verify the claim; the
      critic's verdict can override the solver's answer.
    - ``"ensemble"``: spawn ``ensemble_size - 1`` additional solver agents with
      the same goal and adopt the majority vote (Phase 2 multi-agent). A vote
      with no real majority (margin below ``ensemble_margin``) is not adopted
      on its own: an independent critic verifies the plurality answer, because
      a thin vote can be a majority of wrong samples (Section 16 hierarchy —
      cheap vote first, expensive verification only when the vote is weak).

    Uncertainty comes from the model's self-report when available, otherwise it
    is measured by the Harness itself via an optional estimator (e.g.
    self-consistency). This keeps the mechanism working with models that ignore
    the structured-output protocol.

    Measuring uncertainty is itself a computation with a cost (Section 17).
    Each self-consistency probe spends ``probe_cost`` budget — deliberately far
    below a full reasoning step, since a probe only needs an answer, not
    reasoning (Section 20: minimum necessary cognition). Backends honor the
    small budget as a generation-length hint, so the saving is real.

    A measured consensus is only as strong as its agreement. Self-consistency
    can tell a split answer from a unanimous one, but it cannot tell a
    confident right answer from a confident wrong one — so a consensus below
    ``consensus_margin`` agreement is verified by a critic instead of being
    adopted. The default (1.0) trusts only unanimous consensus; 0.0 adopts any
    consensus without verification.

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
        probe_cost: float = 0.1,
        ensemble_margin: float = 0.5,
        consensus_margin: float = 1.0,
        reasoning_uncertainty: bool = False,
    ):
        if escalation not in ("critic", "ensemble"):
            raise ValueError(f"unknown escalation mechanism: {escalation}")
        if ensemble_size < 2:
            raise ValueError("ensemble escalation needs at least 2 solvers")
        if probe_cost <= 0:
            raise ValueError("probe_cost must be positive")
        if not 0.0 <= ensemble_margin <= 1.0:
            raise ValueError("ensemble_margin must be in [0, 1]")
        if not 0.0 <= consensus_margin <= 1.0:
            raise ValueError("consensus_margin must be in [0, 1]")
        self.uncertainty_threshold = uncertainty_threshold
        self.enabled = enabled
        self.estimator = estimator
        self.always_spawn = always_spawn
        self.escalation = escalation
        self.ensemble_size = ensemble_size
        # Budget per self-consistency sample: a cheap measurement, not a full
        # reasoning step (Sections 17, 20, 29).
        self.probe_cost = probe_cost
        # Minimum majority fraction to adopt an ensemble vote without critic
        # verification. 0.5 accepts a simple majority; 1.0 requires unanimity.
        self.ensemble_margin = ensemble_margin
        # Minimum self-consistency agreement to adopt a consensus without
        # critic verification. 1.0 trusts only a unanimous consensus.
        self.consensus_margin = consensus_margin
        # When the backend exposes the model's own reasoning trace, also treat
        # disagreement *across traces* (not just final answers) as an
        # uncertainty signal: the maximum of answer- and trace-disagreement.
        self.reasoning_uncertainty = reasoning_uncertainty

    def measure_uncertainty(
        self, agent: Agent, decision: Decision, allocate=None
    ) -> tuple[float | None, str | None, float | None]:
        """Return ``(uncertainty, consensus, agreement)``.

        ``consensus`` is the majority-vote answer when an estimator was used,
        otherwise None. ``agreement`` is the fraction of samples that matched
        the consensus (1.0 = unanimous), used to decide whether a vote is
        strong enough to trust without critic verification. Any value may be
        None when unknown.
        """
        if decision.uncertainty is not None:
            return float(decision.uncertainty), None, None
        if self.estimator is not None:
            result = self.estimator.estimate(agent, decision, allocate=allocate)
            agreement = result.agreement if result.n_samples else None
            uncertainty = result.uncertainty
            if self.reasoning_uncertainty:
                # Same model, same prompt, different traces: when the model's
                # own reasoning paths diverge, the answer is less trustworthy
                # even if the final answers happen to agree.
                trace_uncertainty = trace_disagreement(
                    [decision.reasoning] + [s.reasoning for s in agent.samples]
                )
                if trace_uncertainty is not None:
                    uncertainty = max(uncertainty, trace_uncertainty)
            return uncertainty, result.consensus, agreement
        return None, None, None

    def should_escalate(self, uncertainty: float | None) -> bool:
        """Decide whether the answer needs additional verification."""
        if not self.enabled:
            return False
        if self.always_spawn:
            return True
        if uncertainty is None:
            return False
        return uncertainty >= self.uncertainty_threshold

    def thin_consensus(self, consensus: str | None, agreement: float | None) -> bool:
        """True when a measured consensus is too weak to adopt unverified.

        Self-consistency measures agreement, not correctness: a split vote can
        be wrong, and even an agreeing vote can be jointly wrong. Only a
        consensus meeting ``consensus_margin`` is adopted without independent
        verification.
        """
        if not self.enabled:
            return False
        if consensus is None or agreement is None:
            return False
        return agreement < self.consensus_margin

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
            # The solver's own reasoning trace, when the backend exposed one:
            # the critic checks it for mistakes as well as the claim itself.
            "solver_reasoning": decision.reasoning,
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
        communication_cost: float = 0.0,
        coarse_grain: int = 0,
        coarse_grain_similarity: float = 0.5,
        rewire_every: int = 0,
        similarity_threshold: float = 0.3,
        shortcut_probability: float = 0.05,
        topology_seed: int = 0,
        shortcut: ShortcutSource | str = "random",
        lifecycle: LifecyclePolicy | None = None,
        topology_states: bool = False,
        topology_climb: bool = False,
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
        # Section 29: communication is not free. Each broadcast spends
        # ``communication_cost`` budget and accrues information value equal
        # to the uncertainty it resolves minus that cost.
        self.communication_cost = communication_cost
        self._communication_spent = 0.0
        self._message_value = 0.0
        # Phase 8: optional coarse-graining of the final agent population
        # into higher-level agents (Sections 22-23). The value is the number
        # of hierarchy levels: 1 reproduces the single-level clustering,
        # 2+ re-clusters similar clusters into higher-level abstractions.
        # Truthy booleans keep working (True == 1 level).
        if int(coarse_grain) < 0:
            raise ValueError("coarse_grain must be non-negative")
        self.coarse_grain = int(coarse_grain)
        self.coarse_grain_similarity = coarse_grain_similarity
        self._clusters: list = []
        self._levels: list = []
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
                shortcut=shortcut,
            )
        self._rewire_counter = 0
        self._rewires = 0
        self._broadcasts = 0
        # Section 27: optional agent death. With a lifecycle policy the
        # population is reaped against the termination criteria after every
        # step (and once more when the run ends); deaths are logged.
        self.lifecycle = lifecycle
        self._deaths: list[tuple[str, str]] = []
        # Topology states (Section 8): with ``topology_states`` the run's
        # organization is an explicit adaptive state machine — every
        # escalation is a recorded transition between named topologies,
        # guarded by the remaining budget. ``topology_climb`` additionally
        # lets a doubtful critic hand off to an ensemble instead of
        # resolving (Section 33 dynamic replanning).
        self.topology_states = topology_states
        self.topology_climb = topology_climb
        self._fsm: TopologyStateMachine | None = None
        # Phase 6: metacognition observes these. Each entry records the
        # uncertainty that triggered an escalation and whether it changed the
        # final answer ("overridden").
        self._escalation_log: list[dict[str, Any]] = []
        self._pending_ensemble_record: dict[str, Any] | None = None
        self._ensemble_votes: list[str] = []
        self._ensemble_expected = 0
        # Section 19: the last measured uncertainty, exposed in the outcome
        # as the unresolved-uncertainty term of the energy objective.
        self._last_uncertainty: float | None = None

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
        self._decomposition = None
        self._subtask_answers = {}
        self._fsm = None
        if self.topology_states and self.policy is not None:
            self._fsm = TopologyStateMachine(
                uncertainty_threshold=self.policy.uncertainty_threshold,
                ensemble_margin=self.policy.ensemble_margin,
                climb_on_critic_doubt=self.topology_climb,
            )

        # Cost-aware inference hierarchy (Section 16): a consolidated skill
        # answers cheaper than any engine call, so it is consulted before
        # spending anything on planning or decomposition.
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

        if self.decomposer is not None:
            self._decomposition = self.decomposer.decompose(task.goal)
            # Model-driven decomposers pay for their planning call
            # (Section 20: cognitive structure costs resources).
            decompose_cost = getattr(self.decomposer, "last_cost", 0.0) or 0.0
            if decompose_cost > 0:
                self.budget_pool.spend(decompose_cost)
                self.trace.append(
                    {
                        "event": "decompose_cost",
                        "agent": "harness",
                        "content": f"{decompose_cost:.2f}",
                    }
                )

        if self._decomposition is not None and self._fsm is not None:
            decomposition_transition = self._fsm.begin_decomposition()
            if decomposition_transition is not None:
                self.trace.append(
                    {
                        "event": "topology",
                        "agent": "harness",
                        "content": (
                            f"{decomposition_transition.source.value} -> "
                            f"{decomposition_transition.target_name} "
                            f"({decomposition_transition.reason})"
                        ),
                    }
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
        self._communication_spent = 0.0
        self._message_value = 0.0
        self._escalation_log = []
        self._pending_ensemble_record = None
        self._deaths = []
        self._last_uncertainty = None
        self._clusters = []
        self._levels = []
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
                if current.status is not AgentStatus.ACTIVE:
                    continue  # terminated mid-round by a lifecycle reap
                allocation = self.scheduler.allocate(current)
                spent = self.budget_pool.spend(allocation)
                if spent <= 0:
                    continue
                # Per-agent spend is lifecycle-visible: Section 27's budget
                # criterion compares it against an opted-in lifetime cap.
                current.state["budget_spent"] = (
                    current.state.get("budget_spent", 0.0) + spent
                )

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
                if self.lifecycle is not None:
                    # The acting agent is exempt until the next pass so its
                    # decision is fully processed first.
                    self._reap(task, acting=current.id)

                if decision.kind is DecisionKind.ANSWER:
                    if current.role == "critic":
                        if self._fsm is not None:
                            verdict_transition = self._fsm.observe_verdict(
                                uncertainty=decision.uncertainty
                            )
                            self.trace.append(
                                {
                                    "event": "topology",
                                    "agent": current.id,
                                    "content": (
                                        f"{verdict_transition.source.value} -> "
                                        f"{verdict_transition.target_name} "
                                        f"({verdict_transition.reason})"
                                    ),
                                }
                            )
                            if verdict_transition.target is TopologyState.ENSEMBLE:
                                # Critic doubt (Section 33): the verdict is
                                # not trusted. One topology hands off to the
                                # next — an ensemble seeded with the best
                                # answer so far decides whether it survives.
                                seed = decision.correction or decision.content
                                members = self._climb_to_ensemble(seed)
                                ensemble_spawned += len(members)
                                self._escalation_log.append(
                                    {
                                        "mechanism": "ensemble",
                                        "agent": current.id,
                                        "uncertainty": decision.uncertainty,
                                        "overridden": False,
                                    }
                                )
                                self._pending_ensemble_record = (
                                    self._escalation_log[-1]
                                )
                                continue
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
                            margin = vote_margin(self._ensemble_votes)
                            thin = (
                                self.policy is not None
                                and margin < self.policy.ensemble_margin
                            )
                            if self._fsm is not None:
                                vote_transition = self._fsm.observe_vote(
                                    margin=margin,
                                    thin=thin,
                                    remaining_budget=self.budget_pool.remaining,
                                )
                                self.trace.append(
                                    {
                                        "event": "topology",
                                        "agent": current.id,
                                        "content": (
                                            f"{vote_transition.source.value} -> "
                                            f"{vote_transition.target_name} "
                                            f"({vote_transition.reason})"
                                        ),
                                    }
                                )
                                # The budget guard can refuse the verification
                                # critic: the plurality is adopted as the best
                                # available answer.
                                thin = (
                                    vote_transition.target
                                    is TopologyState.ENSEMBLE_VERIFIED
                                )
                            if thin:
                                # No real majority: the plurality may be a
                                # coincidence of wrong samples. An independent
                                # critic verifies it before adoption.
                                critic = self._spawn_critic(
                                    self.agents[self._primary_id],
                                    Decision(kind=DecisionKind.ANSWER, content=answer),
                                    task.goal,
                                )
                                critic.state["ensemble_claim"] = answer
                                critics_spawned += 1
                                self.trace.append(
                                    {
                                        "event": "verify_vote",
                                        "agent": critic.id,
                                        "content": f"margin={margin:.2f} claim={answer[:120]}",
                                    }
                                )
                                self._escalation_log.append(
                                    {
                                        "mechanism": "critic",
                                        "agent": critic.id,
                                        "uncertainty": 1.0 - margin,
                                        "overridden": False,
                                    }
                                )
                                continue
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
                        uncertainty, consensus, agreement = self.policy.measure_uncertainty(
                            current,
                            decision,
                            # Probes are measurements, not reasoning steps:
                            # they spend the policy's cheap probe_cost, not a
                            # full allocation (Sections 17, 20, 29).
                            allocate=lambda: self.budget_pool.spend(
                                self.policy.probe_cost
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
                        self._last_uncertainty = uncertainty
                        escalate = self.policy.should_escalate(uncertainty)
                        # A split consensus is weak evidence: self-consistency
                        # cannot tell confident-right from confident-wrong, so
                        # only a consensus meeting the margin is adopted
                        # without independent verification.
                        if not escalate and self.policy.thin_consensus(consensus, agreement):
                            escalate = True
                            self.trace.append(
                                {
                                    "event": "thin_vote",
                                    "agent": current.id,
                                    "content": f"agreement={agreement:.2f}",
                                }
                            )
                        mechanism = self.policy.escalation
                        if self._fsm is not None:
                            if consensus is not None:
                                probe = self._fsm.begin_probe()
                                if probe is not None:
                                    self.trace.append(
                                        {
                                            "event": "topology",
                                            "agent": current.id,
                                            "content": (
                                                f"{probe.source.value} -> "
                                                f"{probe.target_name} ({probe.reason})"
                                            ),
                                        }
                                    )
                            answer_transition = self._fsm.observe_answer(
                                uncertainty=uncertainty,
                                agreement=agreement,
                                escalate=escalate,
                                mechanism=mechanism,
                                remaining_budget=self.budget_pool.remaining,
                            )
                            self.trace.append(
                                {
                                    "event": "topology",
                                    "agent": current.id,
                                    "content": (
                                        f"{answer_transition.source.value} -> "
                                        f"{answer_transition.target_name} "
                                        f"({answer_transition.reason})"
                                    ),
                                }
                            )
                            # The budget guard can refuse the climb: resolve
                            # with the best answer in hand instead of starting
                            # structure the task cannot afford (Section 17).
                            escalate = answer_transition.target is not None
                            if escalate:
                                mechanism = answer_transition.target.value
                        if escalate:
                            if mechanism == "ensemble":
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
        if self.coarse_grain > 0:
            self._coarse_grain()
        if self.lifecycle is not None:
            # Final pass (Section 27): on completion everyone's task is done;
            # otherwise this catches agents that only just crossed a threshold.
            # remove=False keeps the registry intact so the outcome's agent
            # and token accounting still describes the whole run;
            # include_terminated=True also records agents that already
            # terminated themselves (e.g. the solver that produced the answer).
            self._reap(task, acting=None, remove=False, include_terminated=True)
        if self._fsm is not None:
            self._fsm.finish()
        return self._outcome(
            task,
            final_answer,
            steps=steps,
            critics_spawned=critics_spawned,
            critic_overrides=critic_overrides,
            ensemble_spawned=ensemble_spawned,
        )

    def _coarse_grain(self) -> None:
        """Compress the final population into a hierarchy of meta-agents.

        Level 0: each connected component with two or more agents becomes a
        cluster whose majority answer is materialized as a meta-agent that
        records the merge of its members. Higher levels (Sections 22-23):
        clusters with similar summaries merge into meta-meta-agents, up to
        ``self.coarse_grain`` levels — the micro -> meso -> macro ladder.
        Singleton clusters pass through unmaterialized so higher levels can
        still merge them.
        """
        grainer = CoarseGrainer(
            self.graph, similarity_threshold=self.coarse_grain_similarity
        )
        self._compression = grainer.compression(self.agents)
        levels = grainer.hierarchy(self.agents, max_levels=self.coarse_grain)
        self._clusters = levels[0]
        self._levels = [
            [
                {
                    "id": cluster.cluster_id,
                    "members": list(cluster.members),
                    "representative": cluster.representative,
                    "summary": cluster.summary,
                }
                for cluster in level
            ]
            for level in levels
        ]
        entities: dict[str, Agent] = {}
        for depth, level in enumerate(levels):
            source = self.agents if depth == 0 else entities
            next_entities: dict[str, Agent] = {}
            for cluster in level:
                if len(cluster.members) < 2:
                    member = cluster.members[0]
                    next_entities[cluster.cluster_id] = source[member]
                    continue  # nothing to compress yet
                meta = grainer.materialize(cluster, source, self.engine)
                self.add_agent(meta)
                self.graph.connect(source[cluster.representative].id, meta.id)
                next_entities[cluster.cluster_id] = meta
                self.trace.append(
                    {
                        "event": "coarse_grain",
                        "agent": meta.id,
                        "content": cluster.summary[:200],
                    }
                )
            entities = next_entities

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
        outcome = {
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
            "communication_spent": self._communication_spent,
            "message_value": self._message_value,
            "escalations": list(self._escalation_log),
            "topology": self._fsm.report() if self._fsm is not None else None,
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
            "levels": self._levels,
            "uncertainty": self._last_uncertainty
            if self._last_uncertainty is not None
            else 0.0,
            "deaths": len(self._deaths),
            "death_log": list(self._deaths),
        }
        # Section 19: unified energy objective over the run's resource terms.
        outcome["energy"] = energy_from_outcome(outcome)
        # Section 20: the cognitive structure this run actually used, so the
        # minimum-necessary-cognition principle is measurable per task.
        outcome["cognition"] = cognition_from_outcome(outcome)
        return outcome

    def _reap(
        self,
        task: TaskState,
        *,
        acting: str | None,
        remove: bool = True,
        include_terminated: bool = False,
    ) -> None:
        """Apply the Section 27 termination criteria to the population."""
        acting_set = frozenset((acting,)) if acting else frozenset()
        for agent_id, reason in reap(
            self.agents,
            self.graph,
            policy=self.lifecycle,
            task_complete=task.is_complete(),
            consolidator=self.consolidator,
            protected=frozenset((self._primary_id,)),
            acting=acting_set,
            remove=remove,
            include_terminated=include_terminated,
        ):
            self._deaths.append((agent_id, reason))
            self.trace.append({"event": "death", "agent": agent_id, "content": reason})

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
        if spec.get("solver_reasoning"):
            critic.state["solver_reasoning"] = spec["solver_reasoning"]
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

    def _climb_to_ensemble(self, seed_answer: str) -> list[Agent]:
        """Spawn an ensemble seeded with ``seed_answer`` as the first vote.

        Used by the topology state machine when a critic's verdict is not
        trusted (Section 33): the best answer so far enters the vote and
        fresh solvers decide whether it survives.
        """
        solver = self.agents[self._primary_id]
        members = self._spawn_ensemble(
            solver, Decision(kind=DecisionKind.ANSWER, content=seed_answer)
        )
        self.trace.append(
            {
                "event": "topology_climb",
                "agent": solver.id,
                "content": seed_answer[:200],
            }
        )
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
            self._settle_ensemble_record(decision.correction)
            return decision.correction, True
        ensemble_claim = critic.state.get("ensemble_claim")
        if ensemble_claim is not None:
            # The critic verified a thin ensemble vote: the majority stands.
            self._settle_ensemble_record(ensemble_claim)
            return ensemble_claim, False
        if solver is not None:
            return solver.decide().content, False
        return None, False

    def _settle_ensemble_record(self, final_answer: str) -> None:
        """Close the pending ensemble escalation after critic verification.

        Records whether the final answer differs from the original solver's
        first vote, i.e. whether the escalation changed the outcome.
        """
        if self._pending_ensemble_record is None:
            return
        first_vote = self._ensemble_votes[0] if self._ensemble_votes else ""
        self._pending_ensemble_record["overridden"] = final_answer != first_vote
        self._pending_ensemble_record = None

    def _broadcast(self, agent: Agent, claim: str, expected_improvement: float = 1.0) -> None:
        """Send a message to all graph neighbors of ``agent``.

        The message pays for itself only when its information value (Section
        29) is positive: the uncertainty it resolves (``expected_improvement``,
        1.0 for a decision-flipping correction) minus the communication cost.
        """
        message = Message(sender=agent.id, receiver=None, claim=claim)
        self.router.route(message)
        self._broadcasts += 1
        if self.communication_cost > 0:
            self.budget_pool.spend(self.communication_cost)
            self._communication_spent += self.communication_cost
        self._message_value += information_value(
            expected_improvement, self.communication_cost
        )
        self.trace.append(
            {"event": "broadcast", "agent": agent.id, "content": claim[:200]}
        )
