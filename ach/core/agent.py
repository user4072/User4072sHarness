"""Virtual agent (Section 6).

An agent is defined by state, not by a prompt. Multiple agents share one
inference engine; what distinguishes them is goal, state, memory view, budget,
and lifecycle stage.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ach.core.types import (
    AgentStatus,
    Decision,
    DecisionKind,
    Message,
    StepStats,
)
from ach.inference.base import InferenceEngine


def _message_from_dict(data: dict[str, Any]) -> Message:
    """Build a Message from a lenient dict shape.

    Accepts ``to``/``receiver`` for the recipient and ``claim``/``content`` for
    the payload text. The sender is left empty; the runtime stamps it.
    """
    receiver = data.get("to") or data.get("receiver")
    if receiver is not None:
        receiver = str(receiver)
    claim = data.get("claim", data.get("content", ""))
    if not isinstance(claim, str):
        claim = json.dumps(claim, ensure_ascii=False)
    confidence = data.get("confidence")
    uncertainty = data.get("uncertainty")
    return Message(
        sender="",
        receiver=receiver,
        goal=str(data.get("goal", "")),
        claim=claim,
        confidence=float(confidence) if isinstance(confidence, (int, float)) else 1.0,
        uncertainty=float(uncertainty) if isinstance(uncertainty, (int, float)) else 0.0,
        requested_action=str(data.get("requested_action", "")),
        payload=data.get("payload") if isinstance(data.get("payload"), dict) else {},
    )


def _repair_json(text: str) -> dict[str, Any] | None:
    """Best-effort recovery of a JSON object from truncated model output.

    Models with a small token cap frequently emit JSON that stops mid-string
    (``{"action": "ANSWER", "content": "18"``). Rather than lose the answer,
    try closing the string and the braces. Returns None when nothing works.
    """
    for suffix in ('"}', "}", '"}}', "}}"):
        try:
            data = json.loads(text + suffix)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None


def parse_decision(raw: str, reasoning: str = "") -> Decision:
    """Parse model output into a structured Decision.

    Accepts either a JSON object or plain text (treated as a final ANSWER).
    Never raises: malformed output degrades gracefully to CONTINUE with the raw
    text in the reasoning trace.

    JSON handling is tolerant of the shapes small models actually produce:

    - ``{"action": "ANSWER", "content": ...}``  (the requested protocol)
    - ``{"answer": ...}`` or ``{"content": ...}``  (missing ``action``)
    - ``{"final": ...}`` / ``{"final_answer": ...}``  (common variants)
    - ``{"verdict": ..., "correction": ...}``      (critic responses)
    - ``{"action": "MESSAGE", "to": ..., "content": ...}`` or a ``messages``
      list of such dicts                             (inter-agent messages)

    Truncated JSON (a token cap hit mid-object) is repaired best-effort by
    :func:`_repair_json` so the answer inside it is not lost.

    ``reasoning`` is the model's own reasoning trace for this step (when the
    backend exposes one); it is carried on the Decision for the Harness to use.
    """
    text = raw.strip()
    if text.startswith("{") and text.endswith("}"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return Decision(kind=DecisionKind.CONTINUE, reasoning_trace=[text], reasoning=reasoning)
        if not isinstance(data, dict):
            return Decision(kind=DecisionKind.CONTINUE, reasoning_trace=[text], reasoning=reasoning)

        action = str(data.get("action", "ANSWER")).upper()
        try:
            kind = DecisionKind(action)
        except ValueError:
            kind = DecisionKind.CONTINUE

        content = data.get(
            "content",
            data.get("answer", data.get("final_answer", data.get("final", ""))),
        )
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)

        messages: list[Message] = []
        spawn_spec: dict[str, Any] = {}
        if kind is DecisionKind.MESSAGE:
            raw_messages = data.get("messages")
            if isinstance(raw_messages, list):
                for item in raw_messages:
                    if isinstance(item, dict):
                        messages.append(_message_from_dict(item))
            elif content or data.get("to") or data.get("receiver"):
                messages.append(_message_from_dict(data))
        elif kind is DecisionKind.SPAWN:
            spec = data.get("spec") or data.get("spawn_spec") or {}
            if isinstance(spec, dict):
                spawn_spec = spec

        return Decision(
            kind=kind,
            content=content,
            messages=messages,
            spawn_spec=spawn_spec,
            confidence=data.get("confidence"),
            uncertainty=data.get("uncertainty"),
            verdict=data.get("verdict"),
            correction=data.get("correction"),
            reasoning=reasoning,
        )

    if text.startswith("{"):
        # Truncated JSON: recover what we can instead of looping on CONTINUE.
        data = _repair_json(text)
        if data is not None:
            content = data.get(
                "content",
                data.get("answer", data.get("final_answer", data.get("final", ""))),
            )
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            if content:
                return Decision(
                    kind=DecisionKind.ANSWER,
                    content=content,
                    verdict=data.get("verdict"),
                    correction=data.get("correction"),
                    reasoning=reasoning,
                )
        return Decision(kind=DecisionKind.CONTINUE, reasoning_trace=[text], reasoning=reasoning)

    if text:
        return Decision(kind=DecisionKind.ANSWER, content=text, reasoning=reasoning)
    return Decision(kind=DecisionKind.CONTINUE, reasoning=reasoning)


@dataclass(slots=True)
class Agent:
    id: str
    goal: str
    engine: InferenceEngine
    role: str = "solver"
    status: AgentStatus = AgentStatus.ACTIVE
    budget: float = 1.0
    state: dict[str, Any] = field(default_factory=dict)
    memory_view: list[str] = field(default_factory=list)
    stats: StepStats = field(default_factory=StepStats)
    history: list[Decision] = field(default_factory=list)
    # Extra samples taken for uncertainty measurement (self-consistency).
    samples: list[Decision] = field(default_factory=list)
    # Messages received from other agents (Phase 2 local interaction).
    inbox: list[Message] = field(default_factory=list)

    # -- Section 45 lifecycle surface ------------------------------

    def observe(self, task, environment):
        self.state["task_id"] = task.id
        self.state["goal"] = task.goal
        self.state["environment"] = environment

    def retrieve(self, query):
        self.memory_view.append(str(query))

    def reason(self, budget: float | None = None) -> Decision:
        prompt = self._build_prompt()
        # response_format is left to the engine default: the prompt itself
        # specifies the JSON protocol, and small local models degenerate
        # (empty objects) when Ollama's format constraint fights the prompt.
        result = self.engine.infer(prompt, budget=budget)
        self.stats = _merge_stats(self.stats, result.stats)
        decision = parse_decision(result.text, reasoning=result.reasoning)
        self.history.append(decision)
        if decision.kind is DecisionKind.ANSWER and self.status is AgentStatus.ACTIVE:
            self.status = AgentStatus.TERMINATED
        return decision

    def decide(self) -> Decision:
        return self.history[-1] if self.history else Decision(kind=DecisionKind.NONE)

    def resample(self, budget: float | None = None) -> Decision:
        """Re-run inference on the same prompt for uncertainty measurement.

        Unlike :meth:`reason`, this does not change lifecycle status and records
        the decision in ``samples`` rather than ``history``. Cost is still
        accumulated in ``stats`` so budget accounting stays honest.
        """
        prompt = self._build_prompt()
        result = self.engine.infer(prompt, budget=budget)
        self.stats = _merge_stats(self.stats, result.stats)
        decision = parse_decision(result.text, reasoning=result.reasoning)
        self.samples.append(decision)
        return decision

    def communicate(self, message: Message) -> None:
        """Receive a message from another agent.

        Messages accumulate in ``inbox`` and are surfaced in the agent's prompt
        context, so agents sharing one model can still influence each other.
        """
        self.inbox.append(message)
        self.state["last_message"] = message.to_dict()

    def request_resource(self, amount: float) -> None:
        self.state["requested_budget"] = amount

    def spawn(self, specification) -> "Agent":
        child_goal = specification.get("goal", self.goal)
        child = Agent(
            id=f"{self.id}.{specification.get('suffix', 'c')}",
            goal=child_goal,
            engine=self.engine,
            role=specification.get("role", "solver"),
        )
        self.state.setdefault("children", []).append(child.id)
        return child

    def merge(self, other: "Agent"):
        self.state.setdefault("merged_from", []).append(other.id)

    def consolidate(self):
        self.state["consolidated"] = True

    def terminate(self) -> None:
        self.status = AgentStatus.TERMINATED

    # -- internals -------------------------------------------------

    def _build_prompt(self) -> str:
        if self.role == "critic":
            return self._build_critic_prompt()
        prompt = (
            f"You are agent {self.id}.\n"
            f"Goal: {self.goal}\n"
            f"Context: {json.dumps(self.state, ensure_ascii=False)}\n"
            f"Memory view: {json.dumps(self.memory_view, ensure_ascii=False)}\n"
            f"Messages: {json.dumps([m.to_dict() for m in self.inbox], ensure_ascii=False)}\n"
            "Respond with a JSON object: {\"action\": \"ANSWER\", \"content\": \"...\"}.\n"
            "Allowed actions: ANSWER, CONTINUE, SPAWN, MESSAGE, REQUEST_HELP, "
            "REFLECT, TERMINATE, STORE_MEMORY, RETRIEVE."
        )
        return prompt

    def _build_critic_prompt(self) -> str:
        claim = self.state.get("claim", "")
        task_goal = self.state.get("task_goal", "")
        reasoning = str(self.state.get("solver_reasoning", "") or "")
        prompt = (
            f"You are critic agent {self.id}. Independently verify this claim.\n"
            f"Original problem: {task_goal}\n"
            f"Claim: {claim}\n"
        )
        if reasoning:
            prompt += (
                "Solver's reasoning trace (check it for mistakes, but verify "
                f"independently): {reasoning[:1500]}\n"
            )
        prompt += (
            "Solve the original problem yourself, then compare with the claim.\n"
            "Respond with a JSON object: {\"action\": \"ANSWER\", "
            "\"verdict\": \"CORRECT\" or \"INCORRECT\", "
            "\"correction\": \"the correct answer if INCORRECT, else empty\", "
            "\"confidence\": 0.0-1.0}."
        )
        return prompt


def _merge_stats(a: StepStats, b: StepStats) -> StepStats:
    return StepStats(
        prompt_tokens=a.prompt_tokens + b.prompt_tokens,
        completion_tokens=a.completion_tokens + b.completion_tokens,
        total_tokens=a.total_tokens + b.total_tokens,
        latency_ms=a.latency_ms + b.latency_ms,
        cost=a.cost + b.cost,
    )
