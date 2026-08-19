"""A deterministic in-process inference engine for tests and offline runs.

The mock never touches the network and always produces a well-formed answer from
the prompt itself, so the rest of the Harness can be exercised without a model.

It can simulate the adaptive-verification experiment deterministically:

- ``solver_uncertainty`` controls the uncertainty reported by solver responses,
  which drives the "spawn a critic when uncertain" policy.
- ``critic_verdict`` / ``critic_correction`` control what critic responses say.
- Simple binary arithmetic in the prompt is actually solved, giving the offline
  benchmark a real quality signal.
"""

from __future__ import annotations

import hashlib
import json
import re
import time

from ach.core.types import StepStats
from ach.inference.base import InferenceEngine, InferenceResult

_CRITIC_MARKER = "You are critic agent"
_ARITH_RE = re.compile(r"(\d+)\s*([+\-*/])\s*(\d+)")


class MockEngine(InferenceEngine):
    """Deterministic stub backend."""

    name = "mock"

    def __init__(
        self,
        token_cost: float = 0.0,
        fixed_cost: float = 1.0,
        *,
        solver_uncertainty: float = 0.0,
        critic_verdict: str = "CORRECT",
        critic_correction: str = "",
    ):
        self.token_cost = token_cost
        self.fixed_cost = fixed_cost
        self.solver_uncertainty = solver_uncertainty
        self.critic_verdict = critic_verdict
        self.critic_correction = critic_correction

    def infer(
        self,
        prompt: str,
        budget: float | None = None,
        response_format: str | None = None,
    ) -> InferenceResult:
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

    def _respond(self, prompt: str) -> str:
        if _CRITIC_MARKER in prompt:
            return json.dumps(
                {
                    "action": "ANSWER",
                    "verdict": self.critic_verdict,
                    "correction": self.critic_correction,
                    "confidence": 0.9,
                },
                ensure_ascii=False,
            )

        arithmetic = self._try_arithmetic(prompt)
        if arithmetic is not None:
            return json.dumps(
                {
                    "action": "ANSWER",
                    "content": arithmetic,
                    "uncertainty": self.solver_uncertainty,
                },
                ensure_ascii=False,
            )

        digest = hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:8]
        return json.dumps(
            {
                "action": "ANSWER",
                "content": f"mock answer for prompt digest {digest} "
                f"(prompt tokens ~{len(prompt.split())})",
                "uncertainty": self.solver_uncertainty,
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _try_arithmetic(prompt: str) -> str | None:
        """Solve the first simple binary arithmetic expression in the prompt.

        Only +, -, *, / between two integers are handled; anything else falls
        back to the generic echo.
        """
        match = _ARITH_RE.search(prompt)
        if match is None:
            return None
        a, op, b = match.group(1), match.group(2), match.group(3)
        x, y = int(a), int(b)
        if op == "+":
            result: int | float = x + y
        elif op == "-":
            result = x - y
        elif op == "*":
            result = x * y
        elif op == "/":
            if y == 0:
                return None
            result = x / y
        else:
            return None
        if isinstance(result, float) and result.is_integer():
            return str(int(result))
        return str(result)
