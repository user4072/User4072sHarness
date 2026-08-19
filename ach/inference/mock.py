"""A deterministic in-process inference engine for tests and offline runs.

The mock never touches the network and always produces a well-formed answer from
the prompt itself, so the rest of the Harness can be exercised without a model.
"""

from __future__ import annotations

import hashlib
import json
import time

from ach.core.types import StepStats
from ach.inference.base import InferenceEngine, InferenceResult


class MockEngine(InferenceEngine):
    """Deterministic stub backend.

    It interprets a trailing JSON-looking block as an explicit decision request
    and echoes an ANSWER decision; otherwise it returns an echo of the prompt.
    """

    name = "mock"

    def __init__(self, token_cost: float = 0.0, fixed_cost: float = 1.0):
        self.token_cost = token_cost
        self.fixed_cost = fixed_cost

    def infer(self, prompt: str, budget: float | None = None) -> InferenceResult:
        started = time.perf_counter()
        answer = self._respond(prompt)
        latency_ms = (time.perf_counter() - started) * 1000.0
        prompt_tokens = max(1, len(prompt.split()))
        completion_tokens = max(1, len(answer.split()))
        stats = StepStats(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            cost=self.fixed_cost + self.token_cost * completion_tokens,
        )
        return InferenceResult(text=answer, stats=stats)

    @staticmethod
    def _respond(prompt: str) -> str:
        # If the prompt ends with a JSON command block, mirror it back as a
        # structured decision so parsing code paths are exercised.
        stripped = prompt.rstrip()
        if stripped.endswith("}"):
            start = stripped.rfind("{")
            if start != -1:
                candidate = stripped[start:]
                try:
                    data = json.loads(candidate)
                    return json.dumps(
                        {"action": "ANSWER", "content": json.dumps(data)},
                        ensure_ascii=False,
                    )
                except json.JSONDecodeError:
                    pass

        digest = hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:8]
        return json.dumps(
            {
                "action": "ANSWER",
                "content": f"mock answer for prompt digest {digest} "
                f"(prompt tokens ~{len(prompt.split())})",
            },
            ensure_ascii=False,
        )
