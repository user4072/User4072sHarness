"""Tool placeholder for non-LLM inference backends.

Tools are part of the inference layer in the recommended architecture: they allow
the Harness to route work to deterministic computations such as calculators or
code execution instead of a language model.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class ToolRegistry:
    """Registers named callables that agents can invoke as skills/executors."""

    def __init__(self) -> None:
        self._tools: dict[str, Callable[..., Any]] = {}

    def register(self, name: str, fn: Callable[..., Any]) -> None:
        self._tools[name] = fn

    def has(self, name: str) -> bool:
        return name in self._tools

    def call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        fn = self._tools[name]
        return fn(*args, **kwargs)

    def names(self) -> list[str]:
        return list(self._tools.keys())
