"""Model-driven lemma decomposition (Sections 21, 25, 32).

When flat sampling fails on a theorem, the harness asks the prover itself to
split the problem: propose auxiliary lemmas that are individually provable and
jointly make the main theorem reachable. Each accepted proposal becomes a DAG
node that must survive the kernel on its own before the parent may reference
it — the decomposer only ever creates *candidate* structure; soundness is
never its job (Section 41: structure without verification would be
decoration).

The proposer reuses the same frozen engine as the sampler, so a decomposition
gain is attributable to organization over one model, not to extra knowledge.
"""

from __future__ import annotations

import json
import re

from ach.inference.base import InferenceEngine
from ach.proving.syntax import (
    declaration_name,
    is_complete_declaration,
    rename_declaration,
    sanitize_name,
    signature_key,
    strip_code_fences,
)

_DECOMPOSE_PROMPT = """You are a Lean 4 theorem-proving planner.

Main theorem (proof unknown or failed):

```lean
{declaration}
```

Propose {min_width} to {max_width} auxiliary lemmas that would make this
theorem easier: smaller facts, special cases, standard intermediate steps —
each individually provable, together sufficient to guide the main proof.

Rules:
- Full Mathlib is imported; use it.
- Each lemma must be a COMPLETE Lean 4 declaration with its own real proof
  (no `sorry`, no placeholders), for example:
  theorem aux_1 : forall n : Nat, n + 0 = n := by exact Nat.add_zero
- Reply with ONLY one JSON object and nothing else:
{{"lemmas": ["theorem aux_1 : ... := by\\n  ...", "theorem aux_2 : ... := by\\n  ..."]}}"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_lemma_reply(
    text: str,
    *,
    base_name: str,
    max_width: int,
) -> list[str]:
    """Parse and validate a planner reply into renamed lemma declarations.

    Tolerates code fences and surrounding prose. A proposal is admitted only
    if it looks like a complete ``:= by`` declaration with a non-empty,
    sorry-free body; everything else is dropped. Accepted declarations are
    renamed to ``<base>_aux<n>`` so they cannot collide with each other or
    with the root theorem, deduplicated by proposition signature, and capped
    at ``max_width``.
    """
    if not text:
        return []
    match = _JSON_RE.search(text)
    if match is None:
        return []
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    raw = payload.get("lemmas") if isinstance(payload, dict) else None
    if not isinstance(raw, list):
        return []

    base = sanitize_name(base_name)
    out: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, str) or len(out) >= max_width:
            continue
        candidate = strip_code_fences(item)
        if not is_complete_declaration(candidate):
            continue
        key = signature_key(candidate)
        if key is None or key in seen:
            continue
        renamed = rename_declaration(candidate, f"{base}_aux{len(out) + 1}")
        if renamed is None:
            continue
        seen.add(key)
        out.append(renamed)
    return out


class LemmaProposer:
    """Asks the shared engine for auxiliary lemmas; one call per proposal."""

    def __init__(
        self,
        engine: InferenceEngine,
        *,
        max_width: int = 4,
        min_width: int = 2,
        budget: float | None = None,
    ):
        if max_width < 2:
            raise ValueError("max_width must be at least 2")
        if not 1 <= min_width <= max_width:
            raise ValueError("min_width must be in [1, max_width]")
        self.engine = engine
        self.max_width = max_width
        self.min_width = min_width
        self.budget = budget
        self.last_tokens = 0

    def propose(self, root_statement: str, theorem_name: str = "") -> list[str]:
        """Return validated, renamed auxiliary declarations (possibly none)."""
        base = sanitize_name(
            theorem_name or declaration_name(root_statement) or "thm"
        )
        prompt = _DECOMPOSE_PROMPT.replace("{declaration}", root_statement.strip())
        prompt = prompt.replace("{max_width}", str(self.max_width))
        prompt = prompt.replace("{min_width}", str(min(self.min_width, self.max_width)))
        # response_format is left to the engine default: the prompt itself
        # specifies the JSON protocol, and the local prover degenerates when
        # Ollama's format constraint fights a completion-tuned model
        # (same reasoning as commit 477210c for chat agents).
        result = self.engine.infer(prompt, budget=self.budget)
        self.last_tokens = result.stats.total_tokens
        return parse_lemma_reply(result.text, base_name=base, max_width=self.max_width)
