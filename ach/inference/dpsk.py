"""Chat-mode dpskcot prover engine (Goedel-Prover-V2 official protocol).

Goedel-Prover-V2 is a chat model (Qwen3-8B base): the official
miniF2F pipeline sends one *user* message per sample —

    Complete the following Lean 4 code:

    ```lean4
    <formal statement ending in ':= by sorry'>
    ```

    Before producing the Lean 4 code to formally prove the given
    theorem, provide a detailed proof plan outlining the main proof
    steps and strategies.
    The plan should highlight key ideas, intermediate lemmas, and proof
    structures that will guide the construction of the final formal proof.

— samples it at temperature 1.0 / top-p 0.95, extracts the last
```` ```lean4 ```` block, and has the kernel check it (src/utils.py,
``DeepSeekCoTHandler``; arXiv:2508.03613 §4).

This engine adapts that protocol to the Harness's raw-completion
interface (:class:`InferenceEngine`) so the whole proof-DAG machinery
runs unchanged: it receives the harness prompt
``PROMPT_PREFIX + context + statement``, translates it into the official
chat message, and returns the model's proof body *spliced against the
original statement* — so ``statement + completion`` is exactly the file
the kernel must accept, and a reply that drifted from the original
statement is rejected instead of silently re-verified.

Prompts that are not completion requests (the lemma-decomposition
planner) are sent verbatim as the user message; the chat model answers
in prose/code fences and the planner's existing parsers cope.

Splice rule (v18): the completion is everything after the *original*
declaration header inside the model's last code block. The official
handler instead compiles the whole block with the import head prepended,
which also accepts replies that add helper declarations or alter the
statement; the engine counts both cases (``header_found`` /
``multi_decl`` / drift) so the protocol gap is measured, not assumed.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request

from ach.core.types import StepStats
from ach.inference.base import InferenceEngine, InferenceResult
from ach.inference.connection_retry import open_with_refusal_retry

#: Marks the harness's completion-request prompts (vs planner prompts).
_COMPLETION_MARK = "Complete the following Lean 4 code:"

#: The official dpskcot user message (Goedel-Prover-V2 src/utils.py).
_DPSK_PROMPT = (
    "Complete the following Lean 4 code:\n\n"
    "```lean4\n{statement}```\n\n"
    "Before producing the Lean 4 code to formally prove the given "
    "theorem, provide a detailed proof plan outlining the main proof "
    "steps and strategies.\n"
    "The plan should highlight key ideas, intermediate lemmas, and "
    "proof structures that will guide the construction of the final "
    "formal proof."
)

#: The opening fence the harness prompt ends with.
_PROMPT_FENCE = "```lean4\n"

_LEAN4_BLOCK_RES = (
    re.compile(r"```lean4\n(.*?)\n```", re.DOTALL),
    re.compile(r"```lean4\n(.*?)\n?```", re.DOTALL),
    re.compile(r"```lean\n(.*?)\n?```", re.DOTALL),
)

#: A top-level declaration start, used to count blocks before the header.
_DECL_START_RE = re.compile(
    r"^[ \t]*(?:theorem|lemma)\s+[A-Za-z_]", re.MULTILINE
)


def extract_code_block(reply: str) -> str | None:
    """The last ```lean4 (fallback: ```lean) block in a chat reply."""
    for pattern in _LEAN4_BLOCK_RES:
        matches = pattern.findall(reply)
        if matches:
            return matches[-1]
    return None


def last_declaration(formal_statement: str) -> str:
    """The final ``theorem ... := by`` header inside a formal statement.

    The harness asks for a completion at the *end* of the statement
    (root: the only declaration; DAG nodes: after any proved premises),
    so the header to reproduce is the last declaration start through
    the trailing ``:= by``.
    """
    index = formal_statement.rfind("\ntheorem ")
    if index == -1:
        index = formal_statement.rfind("\nlemma ")
    if index == -1 and formal_statement.lstrip().startswith(("theorem ", "lemma ")):
        index = 0
    if index == -1:
        return formal_statement
    return formal_statement[index + 1 if index else 0 :]


def _flexible_match(block: str, header: str) -> re.Match | None:
    """Locate ``header`` in ``block`` ignoring whitespace differences.

    Models occasionally re-wrap long theorem signatures; the splice
    must still find its anchor. Whitespace runs collapse to ``\\s+``.
    """
    pattern = re.compile(
        r"\s+".join(re.escape(part) for part in header.split())
    )
    return pattern.search(block)


def splice_proof_body(block: str, declaration: str) -> tuple[str, bool, bool]:
    """Reduce a model code block to the body continuing ``declaration``.

    Returns ``(body, header_found, multi_decl)``:

    * ``body`` — everything after the original header inside the block
      (empty string when the header was not reproduced; the caller then
      treats the sample as failed, never splices guesswork)
    * ``header_found`` — the block reproduced the original declaration
      header (exact or whitespace-flexible match)
    * ``multi_decl`` — the block declared something before the header
      (auxiliary lemmas the official protocol would compile; the splice
      protocol drops them, so this counts the protocol gap)
    """
    start = block.rfind(declaration)
    if start != -1:
        end = start + len(declaration)
    else:
        match = _flexible_match(block, declaration)
        if match is None:
            return "", False, False
        start, end = match.start(), match.end()
    extras = bool(_DECL_START_RE.search(block[:start]))
    return block[end:], True, extras


class DpskProverEngine(InferenceEngine):
    """Ollama /api/chat backend speaking the official dpskcot protocol.

    Sampling matches the Goedel-Prover-V2 inference server:
    temperature 1.0, top-p 0.95, no seed; ``num_predict`` is the output
    cap (the paper's first-round cap is 30k — most proofs are far
    shorter) and ``num_ctx`` must cover prompt + plan + proof.
    """

    name = "ollama-dpskcot"

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        *,
        timeout: float = 600.0,
        num_predict: int = 4096,
        num_ctx: int = 8192,
        temperature: float = 1.0,
        top_p: float = 0.95,
        keep_alive: str = "60m",
        connection_retries: int = 0,
        on_connection_retry=None,
    ):
        if type(connection_retries) is not int or connection_retries < 0:
            raise ValueError("connection_retries must be a non-negative integer")
        self.connection_retries = connection_retries
        self.on_connection_retry = on_connection_retry
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.num_predict = num_predict
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.top_p = top_p
        self.keep_alive = keep_alive
        # Protocol-gap telemetry (reported by v18): how many completion
        # requests produced a parseable block, reproduced the original
        # statement header, or carried extra declarations.
        self.counters = {
            "prove_calls": 0,
            "block_found": 0,
            "header_found": 0,
            "multi_decl": 0,
            "planner_calls": 0,
        }

    # -- interface ---------------------------------------------------------

    def infer(
        self,
        prompt: str,
        budget: float | None = None,
        response_format: str | None = None,
    ) -> InferenceResult:
        if _COMPLETION_MARK in prompt:
            return self._prove(prompt)
        return self._plan(prompt)

    # -- protocol paths ----------------------------------------------------

    def _prove(self, prompt: str) -> InferenceResult:
        """One official dpskcot sample, spliced against the statement."""
        self.counters["prove_calls"] += 1
        tail = prompt.split(_COMPLETION_MARK, 1)[1]
        fence_index = tail.find(_PROMPT_FENCE)
        formal_statement = (
            tail[fence_index + len(_PROMPT_FENCE) :] if fence_index != -1
            else tail
        )
        # The harness statement ends in ':= by'; the official prompt
        # form ends in ':= by sorry'.
        declaration = last_declaration(formal_statement)
        message = _DPSK_PROMPT.format(
            statement=formal_statement.rstrip() + " sorry"
        )
        result = self._chat(message)
        result.meta["protocol"] = "dpskcot"
        block = extract_code_block(result.text)
        result.meta.update(block_found=block is not None, header_found=False, multi_decl=False)
        if block is None:
            result.text = ""
            return result
        self.counters["block_found"] += 1
        body, header_found, multi_decl = splice_proof_body(block, declaration)
        if header_found:
            self.counters["header_found"] += 1
        if multi_decl:
            self.counters["multi_decl"] += 1
        result.text = body
        result.meta.update(
            {
                "header_found": header_found,
                "multi_decl": multi_decl,
                "declaration": " ".join(declaration.split())[:120],
            }
        )
        return result

    def _plan(self, prompt: str) -> InferenceResult:
        """Planner prompts go through as one plain chat message."""
        self.counters["planner_calls"] += 1
        result = self._chat(prompt)
        result.meta["protocol"] = "planner"
        return result

    # -- transport ---------------------------------------------------------

    def _chat(self, content: str) -> InferenceResult:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "num_predict": self.num_predict,
                "num_ctx": self.num_ctx,
            },
            "keep_alive": self.keep_alive,
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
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
                f"Ollama chat request failed for model {self.model!r}: {exc}"
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        data = json.loads(body)
        message = data.get("message", {}) or {}
        prompt_tokens = int(data.get("prompt_eval_count", 0))
        completion_tokens = int(data.get("eval_count", 0))
        return InferenceResult(
            text=str(message.get("content", "")),
            reasoning=str(message.get("reasoning_content", "")),
            stats=StepStats(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency_ms=latency_ms,
                cost=completion_tokens,
            ),
            meta=data,
        )


def reset_counters(engine: DpskProverEngine) -> dict[str, int]:
    """Read out and clear the protocol-gap counters."""
    counters = dict(engine.counters)
    for key in engine.counters:
        engine.counters[key] = 0
    return counters
