"""Skill execution placeholder.

Phase 1 routes skill execution to a no-op that always returns None. Later phases
will resolve skills to rules, tiny models, programs, or sub-models.
"""

from __future__ import annotations

from typing import Any


def execute_skill(spec: dict[str, Any], context: Any = None) -> Any:
    engine = spec.get("engine")
    if engine is not None:
        return engine(context)
    # No executable body; nothing to run yet.
    return None
