"""Ollama-backed inference engine.

Talks to a local Ollama server over HTTP (http://localhost:11434 by default)
using only Python's standard library, so there are no third-party dependencies.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from ach.core.types import StepStats
from ach.inference.base import InferenceEngine, InferenceResult
from ach.inference.connection_retry import open_with_refusal_retry


class OllamaEngine(InferenceEngine):
    """Adapter for the Ollama /api/generate endpoint."""

    name = "ollama"

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        *,
        timeout: float = 120.0,
        num_predict: int = 1024,
        token_cost: float = 0.0,
        fixed_cost: float = 1.0,
        response_format: str | None = None,
        extra_payload: dict[str, Any] | None = None,
        connection_retries: int = 0,
        on_connection_retry=None,
        **options: Any,
    ):
        if type(connection_retries) is not int or connection_retries < 0:
            raise ValueError("connection_retries must be a non-negative integer")
        self.connection_retries = connection_retries
        self.on_connection_retry = on_connection_retry
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.num_predict = num_predict
        self.token_cost = token_cost
        self.fixed_cost = fixed_cost
        # "json" forces valid JSON output on Ollama; None leaves the model free.
        self.response_format = response_format
        # Extra top-level request fields, e.g. {"template": "{{ .Prompt }}"}
        # to force raw completion mode on chat-templated GGUFs, or
        # {"keep_alive": "60m"} to hold the model in VRAM across calls.
        self.extra_payload = dict(extra_payload or {})
        self.extra_options = options

    def infer(
        self,
        prompt: str,
        budget: float | None = None,
        response_format: str | None = None,
    ) -> InferenceResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": self._resolve_num_predict(budget),
                **self.extra_options,
            },
            **self.extra_payload,
        }
        fmt = response_format if response_format is not None else self.response_format
        if fmt is not None:
            payload["format"] = fmt
        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        started = time.perf_counter()
        try:
            with open_with_refusal_retry(
                urllib.request.urlopen, request, timeout=self.timeout,
                retries=self.connection_retries, on_retry=self.on_connection_retry,
            ) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Ollama request failed for model {self.model!r}: {exc}"
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000.0

        data = json.loads(body)
        text = data.get("response", "")
        prompt_tokens = int(data.get("prompt_eval_count", 0))
        completion_tokens = int(data.get("eval_count", 0))
        stats = StepStats(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            cost=self.fixed_cost + self.token_cost * completion_tokens,
        )
        return InferenceResult(text=text, stats=stats, meta=data)

    def _resolve_num_predict(self, budget: float | None) -> int:
        if budget is None or budget >= 1.0:
            return self.num_predict
        # Sub-1.0 budgets are measurement probes: they only need an answer,
        # not full reasoning, so shorten the completion. The 256 floor keeps
        # the JSON protocol object from being truncated mid-string.
        return max(256, int(self.num_predict * min(1.0, max(0.2, budget))))
