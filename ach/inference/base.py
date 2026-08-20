"""Inference engine abstractions and implementations.

The Harness treats a language model (or any other computation) as an
interchangeable backend. New backends implement :class:`InferenceEngine`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ach.core.types import StepStats


@dataclass(slots=True)
class InferenceResult:
    """The output of an inference call."""

    text: str = ""
    stats: StepStats = field(default_factory=StepStats)
    meta: dict[str, Any] = field(default_factory=dict)
    # The model's own reasoning trace, when the backend exposes one (e.g.
    # ``reasoning_content`` on reasoning models). Empty otherwise.
    reasoning: str = ""


class InferenceEngine(ABC):
    """Minimal interface a backend must implement."""

    name: str = "base"

    @abstractmethod
    def infer(
        self,
        prompt: str,
        budget: float | None = None,
        response_format: str | None = None,
    ) -> InferenceResult:
        """Run inference on ``prompt``.

        ``budget`` is a hint for how much computation the caller is willing to
        spend. Concrete backends may ignore it or use it to cap output length.

        ``response_format`` optionally constrains the output shape (e.g. "json"
        on Ollama). Backends that cannot honor it should ignore it.
        """
        raise NotImplementedError
