"""A deterministic in-process inference engine for tests and offline runs.

The mock never touches the network and always produces a well-formed answer from
the prompt itself, so the rest of the Harness can be exercised without a model.

It simulates a fallible model with three uncertainty regimes:

- ``solver_error_rate`` makes the solver occasionally return wrong arithmetic
  answers. Each wrong answer is drawn from a small set of plausible mistakes,
  and the draw can be exposed to the model as its own calibrated uncertainty:
  ``uncertainty = 1 - P(chosen answer)``. A confident (high-probability)
  mistake reports low uncertainty; a near coin-flip reports high uncertainty.
  This is the regime where adaptive verification pays off: the model knows
  when it is guessing, so the Harness only pays for a critic when needed.
- ``calibrated=True`` reports that drawn uncertainty. With ``calibrated=False``
  (default) the ``solver_uncertainty`` attribute controls the report: a number
  overrides it (simulating a miscalibrated model), and None omits the field
  entirely (simulating a model that ignores the structured-output protocol,
  forcing the Harness to measure uncertainty itself).
- ``critic_verdict`` / ``critic_correction`` force critic responses; when left
  as None the critic auto-computes the arithmetic and compares it to the claim.

Simple binary arithmetic in the prompt is actually solved, giving the offline
benchmark a real quality signal.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time

from ach.core.types import StepStats
from ach.inference.base import InferenceEngine, InferenceResult

_CRITIC_MARKER = "You are critic agent"
_ARITH_RE = re.compile(r"(\d+)\s*([+\-*/])\s*(\d+)")

# Plausible arithmetic mistakes: (offset, probability). The probabilities sum
# to 1 and define the model's calibrated self-uncertainty for each draw.
_MISTAKES: tuple[tuple[int, float], ...] = (
    (-1, 0.30),
    (1, 0.30),
    (10, 0.20),
    (-10, 0.20),
)


class MockEngine(InferenceEngine):
    """Deterministic stub backend."""

    name = "mock"

    def __init__(
        self,
        token_cost: float = 0.0,
        fixed_cost: float = 1.0,
        *,
        solver_uncertainty: float | None = 0.0,
        solver_error_rate: float = 0.0,
        calibrated: bool = False,
        critic_verdict: str | None = None,
        critic_correction: str | None = None,
        seed: int = 0,
    ):
        self.token_cost = token_cost
        self.fixed_cost = fixed_cost
        self.solver_uncertainty = solver_uncertainty
        self.solver_error_rate = solver_error_rate
        self.calibrated = calibrated
        self._rng = random.Random(seed)
        # None means "auto-compute": the critic solves the arithmetic in the
        # prompt and compares it with the claim. Explicit values force a verdict.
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
            verdict, correction = self._critic_response(prompt)
            return json.dumps(
                {
                    "action": "ANSWER",
                    "verdict": verdict,
                    "correction": correction,
                    "confidence": 0.9,
                },
                ensure_ascii=False,
            )

        arithmetic = self._try_arithmetic(prompt)
        if arithmetic is not None:
            arithmetic, drawn_uncertainty = self._maybe_corrupt(arithmetic)
            return json.dumps(
                self._with_uncertainty(
                    {"action": "ANSWER", "content": arithmetic},
                    drawn_uncertainty,
                ),
                ensure_ascii=False,
            )

        digest = hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:8]
        return json.dumps(
            self._with_uncertainty(
                {
                    "action": "ANSWER",
                    "content": f"mock answer for prompt digest {digest} "
                    f"(prompt tokens ~{len(prompt.split())})",
                },
                0.0,
            ),
            ensure_ascii=False,
        )

    def _with_uncertainty(self, payload: dict, drawn: float) -> dict:
        """Attach the uncertainty the model reports.

        With ``calibrated=True`` the value drawn alongside the answer is
        reported. Otherwise ``solver_uncertainty`` applies: a number overrides
        the report (miscalibrated model), and None omits the field entirely
        (protocol-ignoring model).
        """
        if self.calibrated:
            payload["uncertainty"] = drawn
        elif self.solver_uncertainty is not None:
            payload["uncertainty"] = self.solver_uncertainty
        return payload

    def _maybe_corrupt(self, answer: str) -> tuple[str, float]:
        """Possibly return a wrong answer, plus the calibrated uncertainty.

        With probability ``solver_error_rate`` a plausible mistake is drawn from
        ``_MISTAKES``; the model's self-uncertainty for that draw is
        ``1 - P(drawn mistake)``. Correct answers report uncertainty 0.0. This
        makes errors *detectable* by an uncertainty-driven policy while keeping
        the cost of detection at zero for confident answers.
        """
        if self.solver_error_rate <= 0.0 or self._rng.random() >= self.solver_error_rate:
            return answer, 0.0
        try:
            value = float(answer)
        except ValueError:
            return answer, 0.0
        offset, prob = self._draw_mistake()
        wrong = value + offset
        text = str(int(wrong)) if wrong.is_integer() else str(wrong)
        return text, 1.0 - prob

    def _draw_mistake(self) -> tuple[int, float]:
        """Draw a mistake offset according to ``_MISTAKES`` probabilities."""
        roll = self._rng.random()
        cumulative = 0.0
        for offset, prob in _MISTAKES:
            cumulative += prob
            if roll < cumulative:
                return offset, prob
        offset, prob = _MISTAKES[-1]
        return offset, prob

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

    def _critic_response(self, prompt: str) -> tuple[str, str]:
        """Return (verdict, correction) for a critic prompt.

        If an explicit verdict was configured, use it. Otherwise solve the
        arithmetic in the prompt and compare with the claim.
        """
        if self.critic_verdict is not None:
            return self.critic_verdict, (self.critic_correction or "")

        truth = self._try_arithmetic(prompt)
        claim = self._extract_claim(prompt)
        if truth is None or claim is None:
            # Cannot verify; default to accepting the claim.
            return "CORRECT", ""
        if self._answers_match(truth, claim):
            return "CORRECT", ""
        return "INCORRECT", truth

    @staticmethod
    def _extract_claim(prompt: str) -> str | None:
        for line in prompt.splitlines():
            if line.startswith("Claim:"):
                return line[len("Claim:"):].strip()
        return None

    @staticmethod
    def _answers_match(truth: str, claim: str) -> bool:
        """Compare a computed answer with a claimed answer numerically."""

        def _num(s: str):
            tokens = re.findall(r"-?\d+(?:\.\d+)?", s)
            if not tokens:
                return None
            try:
                return float(tokens[-1])
            except ValueError:
                return None

        t = _num(truth)
        c = _num(claim)
        if t is None or c is None:
            return truth.strip() == claim.strip()
        return abs(t - c) < 1e-9
