"""Agent lifecycle: spawn, merge, and death (Sections 24-27).

Spawn and merge live on the agent itself (``Agent.spawn`` / ``Agent.merge``);
this module supplies the missing half, Section 27: an agent can terminate when

- its task is complete,
- its expected utility is low (it keeps stalling without progress),
- its budget is exhausted (a lifetime cap the agent opted into),
- it duplicates another live agent (same goal, same latest answer),
- its information has been consolidated elsewhere (a cached skill already
  carries its answer).

Termination is a feature, not a failure: dead agents stop consuming budget,
and the population stays small enough to stay legible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ach.core.types import AgentStatus
from ach.core.uncertainty import normalize_answer

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ach.core.agent import Agent
    from ach.topology.graph import AgentGraph


@dataclass(slots=True)
class LifecyclePolicy:
    """Termination criteria for Section 27 agent death.

    ``max_stall`` bounds low-utility computation: an agent that issues more
    than ``max_stall`` consecutive non-answer decisions is terminated.
    ``lifetime_budget`` is a default cap applied to agents that opted into
    one via ``state["lifetime_budget"]``; agents with neither are uncapped.
    """

    max_stall: int = 3
    lifetime_budget: float | None = None


def _latest_answer(agent: "Agent") -> str | None:
    if not agent.history:
        return None
    last = agent.history[-1]
    if last.kind.value != "ANSWER" or not last.content:
        return None
    return normalize_answer(last.content)


def _stall_run(agent: "Agent") -> int:
    """Number of consecutive trailing decisions that are not answers."""
    run = 0
    for decision in reversed(agent.history):
        if decision.kind.value == "ANSWER":
            break
        run += 1
    return run


def _spend(agent: "Agent") -> float:
    state = getattr(agent, "state", None)
    if isinstance(state, dict):
        spent = state.get("budget_spent")
        if isinstance(spent, (int, float)):
            return float(spent)
    return 0.0


def _cap(agent: "Agent", policy: LifecyclePolicy) -> float | None:
    state = getattr(agent, "state", None)
    if isinstance(state, dict):
        own = state.get("lifetime_budget")
        if isinstance(own, (int, float)) and own > 0:
            return float(own)
    if policy.lifetime_budget is not None and policy.lifetime_budget > 0:
        return float(policy.lifetime_budget)
    return None


def reap(
    agents: dict[str, "Agent"],
    graph: "AgentGraph | None" = None,
    *,
    policy: LifecyclePolicy | None = None,
    task_complete: bool = False,
    consolidator: Any = None,
    protected: frozenset[str] = frozenset(),
    acting: frozenset[str] = frozenset(),
    remove: bool = True,
    include_terminated: bool = False,
) -> list[tuple[str, str]]:
    """Terminate agents that meet a Section 27 criterion; return ``(id, reason)``.

    Reasons: ``complete``, ``consolidated``, ``duplicate``, ``budget``,
    ``low_utility``. Terminated agents are marked ``TERMINATED`` and, with
    ``remove=True``, dropped from ``agents`` and the graph (they stop
    consuming budget and disappear from the topology). With ``remove=False``
    they stay registered for accounting — the runtime's final pass uses that
    so ``num_agents`` and token totals still describe the whole run.
    Agents in ``protected`` are only
    ever reaped for ``complete``/``consolidated``/``duplicate`` — never for
    stalling or spend — so the runtime keeps a fallback answer source.
    Agents in ``acting`` (the agent that just stepped) are exempt from every
    criterion except task completion until the next pass, so the runtime can
    finish processing their decision first.

    On ``task_complete`` every remaining agent dies ``complete``; with
    ``include_terminated=True`` that also records agents that already
    terminated themselves (an agent that produced the final answer), so the
    death log describes the whole population.

    The other criteria are checked in value order: an agent whose answer is
    already consolidated elsewhere dies ``consolidated`` even if it also
    stalled.
    """
    policy = policy or LifecyclePolicy()
    deaths: list[tuple[str, str]] = []

    def kill(agent_id: str, reason: str) -> None:
        agent = agents.get(agent_id)
        if agent is None:
            return
        agent.terminate()
        if remove:
            agents.pop(agent_id, None)
            if graph is not None:
                graph.remove_node(agent_id)
        deaths.append((agent_id, reason))

    if task_complete:
        for agent_id in sorted(agents):
            agent = agents[agent_id]
            if agent.status is AgentStatus.TERMINATED and not include_terminated:
                continue
            kill(agent_id, "complete")
        return deaths

    live = {
        agent_id: agent
        for agent_id, agent in agents.items()
        if agent.status is not AgentStatus.TERMINATED
    }

    for agent_id in sorted(live):
        agent = live.get(agent_id)
        if agent is None or agent.status is AgentStatus.TERMINATED:
            continue  # already reaped this pass

        if agent_id in acting:
            continue

        answer = _latest_answer(agent)

        # 1. Consolidated: a cached skill already carries this agent's answer.
        if (
            answer is not None
            and consolidator is not None
            and getattr(consolidator, "lookup", None) is not None
            and consolidator.lookup(agent.goal) is not None
        ):
            kill(agent_id, "consolidated")
            live.pop(agent_id, None)
            continue

        # 2. Duplicate: an earlier live agent has the same goal and the same
        # latest answer. The earlier id keeps working; the later one dies.
        if answer is not None:
            duplicate_of = any(
                other_id < agent_id
                and other_id in live
                and live[other_id].status is not AgentStatus.TERMINATED
                and live[other_id].goal == agent.goal
                and _latest_answer(live[other_id]) == answer
                for other_id in live
                if other_id != agent_id
            )
            if duplicate_of:
                kill(agent_id, "duplicate")
                live.pop(agent_id, None)
                continue

        if agent_id in protected:
            continue

        # 3. Budget exhausted: the agent's opted-in lifetime cap is spent.
        cap = _cap(agent, policy)
        if cap is not None and _spend(agent) >= cap:
            kill(agent_id, "budget")
            live.pop(agent_id, None)
            continue

        # 4. Low expected utility: a long stall run predicts no progress.
        if policy.max_stall >= 0 and _stall_run(agent) > policy.max_stall:
            kill(agent_id, "low_utility")
            live.pop(agent_id, None)

    return deaths
