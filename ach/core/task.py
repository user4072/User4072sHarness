"""Task helpers.

Phase 1 keeps a flat task object. The runtime loop advances it toward completion
based on agent decisions.
"""

from __future__ import annotations

import uuid
from typing import Any

from ach.core.types import TaskState


def make_task(
    goal: str,
    *,
    budget: float = 0.0,
    completion_criteria: list[str] | None = None,
    task_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> TaskState:
    """Create a TaskState for the given goal string."""
    return TaskState(
        id=task_id or f"task-{uuid.uuid4().hex[:8]}",
        goal=goal,
        budget=budget,
        completion_criteria=completion_criteria or [],
        metadata=metadata or {},
    )
