"""Core data models for the Adaptive Cognitive Harness.

This module defines the shared state objects exchanged between agents, memory,
scheduler, and inference engine. These remain backend-agnostic: nothing here
depends on a particular model implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AgentStatus(str, Enum):
    """Lifecycle states from Section 6 of the ACH specification."""

    ACTIVE = "ACTIVE"
    WAITING = "WAITING"
    REQUESTING_HELP = "REQUESTING_HELP"
    SPAWNING = "SPAWNING"
    MERGING = "MERGING"
    REFLECTING = "REFLECTING"
    SLEEPING = "SLEEPING"
    TERMINATED = "TERMINATED"


class DecisionKind(str, Enum):
    """The kinds of actions an agent can decide to take in a single step."""

    NONE = "NONE"
    CONTINUE = "CONTINUE"
    ANSWER = "ANSWER"
    SPAWN = "SPAWN"
    MESSAGE = "MESSAGE"
    RETRIEVE = "RETRIEVE"
    STORE_MEMORY = "STORE_MEMORY"
    REQUEST_HELP = "REQUEST_HELP"
    REFLECT = "REFLECT"
    TERMINATE = "TERMINATE"


@dataclass(slots=True)
class StepStats:
    """Cost accounting for a single inference step."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    # Approximate normalized cost; concrete mapping is backend-specific.
    cost: float = 0.0


@dataclass(slots=True)
class Message:
    """Structured message from the ACH communication protocol (Section 30)."""

    sender: str
    receiver: str | None = None
    goal: str = ""
    claim: str = ""
    confidence: float = 1.0
    uncertainty: float = 0.0
    estimated_cost: float = 0.0
    memory_refs: list[str] = field(default_factory=list)
    requested_action: str = ""
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sender": self.sender,
            "receiver": self.receiver,
            "goal": self.goal,
            "claim": self.claim,
            "confidence": self.confidence,
            "uncertainty": self.uncertainty,
            "estimated_cost": self.estimated_cost,
            "memory_refs": self.memory_refs,
            "requested_action": self.requested_action,
            "payload": self.payload,
        }


@dataclass(slots=True)
class Decision:
    """The result of one agent reasoning step.

    Exactly one action dominates; the remaining fields support that action.
    """

    kind: DecisionKind = DecisionKind.CONTINUE
    content: str = ""
    messages: list[Message] = field(default_factory=list)
    reasoning_trace: list[str] = field(default_factory=list)
    spawn_spec: dict[str, Any] = field(default_factory=dict)
    memory: list[tuple[str, Any]] = field(default_factory=list)
    confidence: float | None = None
    uncertainty: float | None = None
    # Critic-only fields: verdict on a claim and a corrected answer.
    verdict: str | None = None
    correction: str | None = None
    # The model's own reasoning trace for this step, when the backend exposes
    # one (e.g. ``reasoning_content`` on reasoning models). Harness-level
    # signal: critics read it, and self-consistency can compare traces.
    reasoning: str = ""


@dataclass(slots=True)
class TaskState:
    """Task as an active entity (Section 7)."""

    id: str
    goal: str
    state: str = "PENDING"
    subtask_ids: list[str] = field(default_factory=list)
    dependencies: list[tuple[str, str]] = field(default_factory=list)
    progress: float = 0.0
    uncertainty: float = 1.0
    budget: float = 0.0
    completion_criteria: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_complete(self) -> bool:
        return self.state in {"COMPLETED", "FAILED"}

    def mark_complete(self) -> None:
        self.state = "COMPLETED"
        self.progress = 1.0
        self.uncertainty = 0.0

    def mark_failed(self) -> None:
        self.state = "FAILED"


@dataclass(slots=True)
class MemoryEntry:
    """A single item in the memory store."""

    id: str
    content: Any
    kind: str = "episodic"
    importance: float = 1.0
    created_at: float = 0.0  # epoch seconds, set by the store
    access_count: int = 0
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "kind": self.kind,
            "importance": self.importance,
            "created_at": self.created_at,
            "access_count": self.access_count,
            "tags": self.tags,
        }


@dataclass(slots=True)
class Skill:
    """A reusable compressed computation (Sections 14 and 15)."""

    id: str
    name: str
    description: str = ""
    spec: dict[str, Any] = field(default_factory=dict)
    uses: int = 0
    success_rate: float = 0.0
