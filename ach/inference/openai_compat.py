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

import http.client
import json
import os
import random
import time
import urllib.error
import urllib.request
from typing import Any

from ach.core.types import StepStats
from ach.inference.base import InferenceEngine, InferenceResult

#: HTTP status codes that are worth retrying (rate limits, transient faults).
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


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
        max_retries: int = 5,
        retry_base_delay: float = 2.0,
        min_interval: float = 0.0,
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
        # Rate-limit handling: retry 429/5xx with exponential backoff, and
        # optionally pace requests (min seconds between them) so a known
        # request-per-minute quota is never exceeded in the first place.
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.min_interval = min_interval
        self._last_request_at = 0.0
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
        body = ""
        data: dict[str, Any] = {}
        for attempt in range(self.max_retries + 1):
            self._pace()
            started = time.perf_counter()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    body = resp.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                if exc.code in RETRYABLE_STATUS and attempt < self.max_retries:
                    time.sleep(self._retry_delay(exc.headers, attempt))
                    continue
                raise RuntimeError(
                    f"OpenAI-compatible request failed for model {self.model!r}: "
                    f"HTTP {exc.code}: {detail}"
                ) from exc
            except (OSError, http.client.HTTPException) as exc:
                # URLError (connection failures), TimeoutError (a read timeout
                # mid-response is NOT a URLError subclass), resets, truncated
                # bodies: all transient, all worth retrying.
                if attempt < self.max_retries:
                    time.sleep(self._retry_delay(None, attempt))
                    continue
                raise RuntimeError(
                    f"OpenAI-compatible request failed for model {self.model!r}: {exc}"
                ) from exc
            try:
                data = json.loads(body)
            except ValueError:
                # A truncated or non-JSON body (gateway hiccup): retry it.
                if attempt < self.max_retries:
                    time.sleep(self._retry_delay(None, attempt))
                    continue
                raise RuntimeError(
                    f"OpenAI-compatible request failed for model {self.model!r}: "
                    f"invalid JSON response body"
                ) from None
            # Some gateways answer HTTP 200 with an error object in the body
            # ("The server had an error while..."). Treat that like a 5xx:
            # retry it instead of scoring an error message as an answer.
            if self._looks_like_error(data) and attempt < self.max_retries:
                time.sleep(self._retry_delay(None, attempt))
                continue
            break
        latency_ms = (time.perf_counter() - started) * 1000.0

        choices = data.get("choices") or [{}]
        message = choices[0].get("message") or {}
        text = message.get("content", "") or ""
        # Reasoning models expose their chain of thought separately; surface
        # it so the Harness can feed it to critics and compare across samples.
        reasoning = message.get("reasoning_content", "") or ""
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
        return InferenceResult(text=text, stats=stats, meta=data, reasoning=reasoning)

    @staticmethod
    def _looks_like_error(data: dict[str, Any]) -> bool:
        """True when a 200 response body is actually an error payload."""
        error = data.get("error")
        if error and not data.get("choices"):
            # Top-level "error" as a dict OR a string ("The model was
            # interrupted...") with no usable choices is an error payload.
            return True
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            content = str((choices[0].get("message") or {}).get("content") or "")
            stripped = content.strip()
            if stripped.startswith("{"):
                try:
                    inner = json.loads(stripped)
                except ValueError:
                    inner = None
                if isinstance(inner, dict) and inner.get("error"):
                    return True
            lowered = content.lower()
            return '"error"' in lowered and (
                "the server had an error" in lowered
                or "internal server error" in lowered
            )
        return False

    def _resolve_max_tokens(self, budget: float | None) -> int:
        if budget is None or budget >= 1.0:
            return self.max_tokens
        # Sub-1.0 budgets are measurement probes (Sections 17, 20): they only
        # need an answer, not full reasoning, so shorten the cap. The 256
        # floor keeps the JSON protocol object from being truncated
        # mid-string; reasoning models spend many tokens on their chain of
        # thought before the answer, so full steps always get the full cap.
        return max(256, int(self.max_tokens * min(1.0, max(0.2, budget))))

    def _pace(self) -> None:
        """Enforce ``min_interval`` seconds between consecutive requests."""
        if self.min_interval <= 0:
            return
        now = time.monotonic()
        wait = self._last_request_at + self.min_interval - now
        if wait > 0:
            time.sleep(wait)
        self._last_request_at = time.monotonic()

    def _retry_delay(self, headers: Any, attempt: int) -> float:
        """Honor Retry-After when present, else exponential backoff + jitter."""
        if headers is not None:
            retry_after = headers.get("Retry-After")
            if retry_after:
                try:
                    return max(0.1, float(retry_after))
                except ValueError:
                    pass
        base = self.retry_base_delay * (2 ** attempt)
        return base + random.uniform(0.0, base * 0.25)
