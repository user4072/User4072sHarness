"""OpenAI-compatible inference engine (external models).

Talks to any ``/chat/completions`` endpoint using only Python's standard
library: OpenAI itself, OpenRouter, Groq, Together, Mistral, vLLM, LM
Studio, llama.cpp server — anything that speaks the OpenAI chat protocol.

The API key is read from the environment (``OPENAI_API_KEY`` by default);
it is never hardcoded. Example specs through the registry:

    openai:gpt-4o-mini                                  (api.openai.com)
    openai:openai/gpt-4o-mini --base-url https://openrouter.ai/api/v1
    openai:llama-3.1-8b --base-url http://localhost:8000/v1   (vLLM)
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from ach.core.types import StepStats
from ach.inference.base import InferenceEngine, InferenceResult


class OpenAICompatEngine(InferenceEngine):
    """Adapter for any OpenAI-compatible /chat/completions endpoint."""

    name = "openai"

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        *,
        api_key: str | None = None,
        env_var: str = "OPENAI_API_KEY",
        timeout: float = 120.0,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        token_cost: float = 0.0,
        fixed_cost: float = 1.0,
        response_format: str | None = None,
        **body: Any,
    ):
        key = api_key if api_key is not None else os.environ.get(env_var, "")
        if not key:
            raise ValueError(
                f"no API key: set the {env_var} environment variable "
                f"(or pass api_key=...) for model {model!r}"
            )
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = key
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.token_cost = token_cost
        self.fixed_cost = fixed_cost
        # "json" requests strict JSON output on providers that support it.
        self.response_format = response_format
        self.extra_body = body

    def infer(
        self,
        prompt: str,
        budget: float | None = None,
        response_format: str | None = None,
    ) -> InferenceResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self._resolve_max_tokens(budget),
            "temperature": self.temperature,
            "stream": False,
            **self.extra_body,
        }
        fmt = response_format if response_format is not None else self.response_format
        if fmt == "json":
            payload["response_format"] = {"type": "json_object"}
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(
                f"OpenAI-compatible request failed for model {self.model!r}: "
                f"HTTP {exc.code}: {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"OpenAI-compatible request failed for model {self.model!r}: {exc}"
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000.0

        data = json.loads(body)
        choices = data.get("choices") or [{}]
        text = (choices[0].get("message") or {}).get("content", "") or ""
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        stats = StepStats(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=int(usage.get("total_tokens", prompt_tokens + completion_tokens)),
            latency_ms=latency_ms,
            cost=self.fixed_cost + self.token_cost * completion_tokens,
        )
        return InferenceResult(text=text, stats=stats, meta=data)

    def _resolve_max_tokens(self, budget: float | None) -> int:
        if budget is None:
            return self.max_tokens
        # Same convention as OllamaEngine: a small budget shortens the cap.
        return max(64, int(self.max_tokens * min(1.0, max(0.2, budget / 10))))
