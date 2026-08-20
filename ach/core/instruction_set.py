"""Cognitive Instruction Set (Section 31).

The Harness exposes a small, fixed set of cognitive operations — a kind of
instruction set for a cognitive virtual machine:

    SPAWN MERGE QUERY RETRIEVE STORE SUMMARIZE COMPRESS REFLECT
    BROADCAST MESSAGE SLEEP WAKE CALL_MODEL CALL_TOOL
    CREATE_SKILL EXECUTE_SKILL TERMINATE

Each instruction maps to a concrete Harness capability: agent lifecycle
(SPAWN/MERGE/SLEEP/WAKE/TERMINATE), memory (QUERY/RETRIEVE/STORE/SUMMARIZE),
structure (COMPRESS), self-observation (REFLECT), communication
(BROADCAST/MESSAGE), the engine (CALL_MODEL), and skills
(CREATE_SKILL/EXECUTE_SKILL). CALL_TOOL is declared but unsupported until a
tool subsystem exists.

The agent-facing decision kinds (:class:`ach.core.types.DecisionKind`) are
the model's view of the same surface: SPAWN, MESSAGE, RETRIEVE,
STORE_MEMORY, REFLECT, and TERMINATE decisions are the instructions a model
can request; the runtime dispatches them in its loop. This module makes the
full set explicit and directly executable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ach.core.metacognition import MetaMonitor
from ach.core.types import AgentStatus, Message
from ach.memory.consolidation import summarize_kinds
from ach.memory.retrieval import LexicalRetriever
from ach.topology.coarse_graining import CoarseGrainer

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ach.core.agent import Agent
    from ach.core.runtime import Runtime

#: The canonical Section 31 instruction names, in spec order.
INSTRUCTIONS: tuple[str, ...] = (
    "SPAWN",
    "MERGE",
    "QUERY",
    "RETRIEVE",
    "STORE",
    "SUMMARIZE",
    "COMPRESS",
    "REFLECT",
    "BROADCAST",
    "MESSAGE",
    "SLEEP",
    "WAKE",
    "CALL_MODEL",
    "CALL_TOOL",
    "CREATE_SKILL",
    "EXECUTE_SKILL",
    "TERMINATE",
)


class CognitiveInstructionSet:
    """Executes Section 31 instructions against a live runtime.

    ``execute(name, agent=None, **operands)`` dispatches one instruction.
    Unknown names raise ``ValueError``; declared-but-unimplemented
    instructions (``CALL_TOOL``) raise ``NotImplementedError``.
    """

    def __init__(self, runtime: "Runtime"):
        self.runtime = runtime
        self._handlers: dict[str, Any] = {
            "SPAWN": self._spawn,
            "MERGE": self._merge,
            "QUERY": self._query,
            "RETRIEVE": self._retrieve,
            "STORE": self._store,
            "SUMMARIZE": self._summarize,
            "COMPRESS": self._compress,
            "REFLECT": self._reflect,
            "BROADCAST": self._broadcast,
            "MESSAGE": self._message,
            "SLEEP": self._sleep,
            "WAKE": self._wake,
            "CALL_MODEL": self._call_model,
            "CALL_TOOL": None,  # declared by Section 31; no tool subsystem yet
            "CREATE_SKILL": self._create_skill,
            "EXECUTE_SKILL": self._execute_skill,
            "TERMINATE": self._terminate,
        }

    # -- dispatch ---------------------------------------------------

    @property
    def supported(self) -> list[str]:
        return [name for name in INSTRUCTIONS if self._handlers.get(name)]

    @property
    def unsupported(self) -> list[str]:
        return [name for name in INSTRUCTIONS if not self._handlers.get(name)]

    def execute(self, name: str, agent: "Agent | None" = None, **operands: Any) -> Any:
        name = name.upper()
        if name not in self._handlers:
            raise ValueError(
                f"unknown instruction: {name!r} (expected one of {list(INSTRUCTIONS)})"
            )
        handler = self._handlers[name]
        if handler is None:
            raise NotImplementedError(f"{name} is declared but not implemented yet")
        return handler(agent=agent, **operands)

    # -- agent lifecycle ---------------------------------------------

    def _spawn(self, agent: "Agent | None", spec: dict[str, Any]) -> "Agent":
        if agent is None:
            raise ValueError("SPAWN requires an agent")
        child = agent.spawn(spec)
        self.runtime.add_agent(child)
        return child

    def _merge(self, agent: "Agent | None", other: "Agent") -> "Agent":
        if agent is None:
            raise ValueError("MERGE requires an agent")
        agent.merge(other)
        return agent

    def _sleep(self, agent: "Agent | None") -> "Agent":
        if agent is None:
            raise ValueError("SLEEP requires an agent")
        agent.status = AgentStatus.SLEEPING
        return agent

    def _wake(self, agent: "Agent | None") -> "Agent":
        if agent is None:
            raise ValueError("WAKE requires an agent")
        agent.status = AgentStatus.ACTIVE
        return agent

    def _terminate(self, agent: "Agent | None") -> "Agent":
        if agent is None:
            raise ValueError("TERMINATE requires an agent")
        agent.terminate()
        return agent

    # -- memory -------------------------------------------------------

    def _query(
        self,
        agent: "Agent | None",
        query: str,
        k: int = 5,
        kind: str | None = None,
    ) -> list[Any]:
        return LexicalRetriever(self.runtime.memory).top_k(query, k=k, kind=kind)

    def _retrieve(self, agent: "Agent | None", query: str) -> list[str]:
        if agent is None:
            raise ValueError("RETRIEVE requires an agent")
        agent.retrieve(query)
        return agent.memory_view

    def _store(
        self,
        agent: "Agent | None",
        content: Any,
        kind: str = "episodic",
        importance: float = 1.0,
        tags: tuple[str, ...] = (),
    ) -> Any:
        return self.runtime.memory.add(content, kind=kind, importance=importance, tags=tags)

    def _summarize(self, agent: "Agent | None") -> dict[str, int]:
        return summarize_kinds(self.runtime.memory)

    # -- structure ----------------------------------------------------

    def _compress(self, agent: "Agent | None", max_levels: int = 1) -> list[list[Any]]:
        grainer = CoarseGrainer(self.runtime.graph)
        return grainer.hierarchy(self.runtime.agents, max_levels=max_levels)

    # -- self-observation ----------------------------------------------

    def _reflect(
        self,
        agent: "Agent | None",
        outcome: dict[str, Any],
        quality: float | None = None,
        monitor: MetaMonitor | None = None,
    ) -> Any:
        monitor = monitor or MetaMonitor()
        monitor.record_run(outcome, quality)
        return monitor.report()

    # -- communication ---------------------------------------------------

    def _broadcast(self, agent: "Agent | None", claim: str) -> None:
        if agent is None:
            raise ValueError("BROADCAST requires an agent")
        self.runtime._broadcast(agent, claim)

    def _message(
        self,
        agent: "Agent | None",
        to: str | None = None,
        claim: str = "",
        goal: str = "",
    ) -> Message:
        if agent is None:
            raise ValueError("MESSAGE requires an agent")
        message = Message(sender=agent.id, receiver=to, goal=goal, claim=claim)
        self.runtime.router.route(message)
        return message

    # -- engine ----------------------------------------------------------

    def _call_model(
        self, agent: "Agent | None", prompt: str, budget: float | None = None
    ) -> Any:
        result = self.runtime.engine.infer(prompt, budget=budget)
        # Section 17: every model call spends its cost from the shared pool.
        self.runtime.budget_pool.spend(result.stats.cost)
        return result

    # -- skills ------------------------------------------------------------

    def _create_skill(self, agent: "Agent | None", goal: str, answer: str) -> Any:
        if self.runtime.consolidator is None:
            raise ValueError("CREATE_SKILL requires a consolidator")
        return self.runtime.consolidator.record(goal, answer)

    def _execute_skill(self, agent: "Agent | None", goal: str) -> Any:
        if self.runtime.consolidator is None:
            raise ValueError("EXECUTE_SKILL requires a consolidator")
        skill = self.runtime.consolidator.lookup(goal)
        if skill is not None:
            self.runtime.budget_pool.spend(self.runtime.skill_cost)
        return skill
