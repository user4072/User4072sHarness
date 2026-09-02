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

Protocol note: the prover is a raw code-completion model (identity chat
template), so the planning prompt is framed as the beginning of a Lean file
and ends with the head of the first auxiliary lemma. The model answers in its
native modality — by continuing the file with declarations — instead of being
asked to emit JSON, which a completion-tuned model rarely manages. A JSON
reply is still understood if one arrives anyway.
"""

from __future__ import annotations

import json
import re

from ach.inference.base import InferenceEngine
from ach.proving.syntax import (
    clean_completion,
    declaration_name,
    is_complete_declaration,
    rename_declaration,
    sanitize_name,
    signature_key,
    strip_code_fences,
)

_DECOMPOSE_PROMPT = """import Mathlib

-- Goal (proof unknown):
{goal_lines}
--
-- Plan: first prove {min_width} to {max_width} small auxiliary lemmas, each
-- with a complete real proof (no sorry), so that the goal follows from them.
-- Write the auxiliary lemmas now, one after another.

{first_head}"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

#: A line that begins a top-level declaration — the split points used to slice
#: a planner continuation into candidate lemma blocks.
_DECL_START_RE = re.compile(
    r"^[ \t]*(?:theorem|lemma)\s+[A-Za-z_][A-Za-z0-9_.']*", re.MULTILINE
)


def parse_lemma_reply(
    text: str,
    *,
    base_name: str,
    max_width: int,
) -> list[str]:
    """Parse and validate a JSON planner reply into renamed lemma declarations.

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
    for item in raw:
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


def _split_declarations(text: str) -> list[str]:
    """Slice text into candidate blocks, one per declaration keyword."""
    starts = [match.start() for match in _DECL_START_RE.finditer(text)]
    return [
        text[start : starts[i + 1] if i + 1 < len(starts) else len(text)].strip()
        for i, start in enumerate(starts)
    ]


def _trim_trailing_prose(candidate: str) -> str:
    """Cut commentary that follows an indented tactic body.

    Tactic bodies continue on lines indented under the ``:= by`` header, so
    the first unindented line after the body starts is prose (or the next
    top-level command, already handled by the split), not proof.
    """
    index = candidate.find(":= by")
    if index == -1:
        return candidate
    body_start = candidate.find("\n", index)
    if body_start == -1:
        return candidate
    kept = [candidate[:body_start]]
    for line in candidate[body_start + 1 :].split("\n"):
        if line and not line[0].isspace():
            break
        kept.append(line)
    return "\n".join(kept).rstrip()


def parse_lemma_plan(text: str, *, base_name: str, max_width: int) -> list[str]:
    """Extract auxiliary lemmas from a Lean-native planner completion.

    The planning prompt ends with the head of the first lemma, so the reply is
    a raw file continuation: zero or more complete ``theorem``/``lemma``
    declarations, possibly interleaved with comments or prose. Blocks sliced
    at declaration keywords are admitted only if they pass the same
    completeness/sorry/signature checks as the JSON path, then renamed,
    deduplicated by proposition, and capped at ``max_width``. The kernel
    remains the real judge of whatever survives.
    """
    if not text:
        return []
    base = sanitize_name(base_name)
    out: list[str] = []
    seen: set[str] = set()
    for candidate in _split_declarations(strip_code_fences(text)):
        if len(out) >= max_width:
            break
        candidate = _trim_trailing_prose(clean_completion(candidate))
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
    """Asks the shared engine for auxiliary lemmas; one call per proposal.

    A proposal is ``tries`` model draws at the engine's own sampling: a
    single draw of a completion model can degenerate into sorry-regurgitation
    (measured on the Goedel-Prover-V2 GGUF: whole replies of pretraining-prior
    ``theorem lean_workbook_plus_* ... := by sorry`` statements), so the
    proposer re-draws until one parse succeeds or the tries run out. Every
    draw is charged — ``last_tokens`` sums all draws, ``last_draws`` counts
    them — so callers can account the retry cost exactly.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        *,
        max_width: int = 4,
        min_width: int = 2,
        budget: float | None = None,
        tries: int = 1,
    ):
        if max_width < 2:
            raise ValueError("max_width must be at least 2")
        if not 1 <= min_width <= max_width:
            raise ValueError("min_width must be in [1, max_width]")
        if tries < 1:
            raise ValueError("tries must be at least 1")
        self.engine = engine
        self.max_width = max_width
        self.min_width = min_width
        self.budget = budget
        self.tries = tries
        self.last_tokens = 0
        self.last_draws = 0

    def propose(self, root_statement: str, theorem_name: str = "") -> list[str]:
        """Return validated, renamed auxiliary declarations (possibly none).

        The prompt is a Lean file ending with the head of the first auxiliary
        lemma, so the frozen prover answers by continuing the file. A JSON
        reply is still understood if the model produces one anyway. Up to
        ``tries`` draws are made, stopping at the first that parses to at
        least one lemma; ``last_tokens``/``last_draws`` account every draw.
        """
        base = sanitize_name(
            theorem_name or declaration_name(root_statement) or "thm"
        )
        goal_lines = "\n".join(
            "--   " + line for line in root_statement.strip().splitlines()
        )
        first_head = f"theorem {base}_aux1 :"
        prompt = _DECOMPOSE_PROMPT.replace("{goal_lines}", goal_lines)
        prompt = prompt.replace(
            "{min_width}", str(min(self.min_width, self.max_width))
        )
        prompt = prompt.replace("{max_width}", str(self.max_width))
        prompt = prompt.replace("{first_head}", first_head)
        self.last_tokens = 0
        self.last_draws = 0
        lemmas: list[str] = []
        for _ in range(self.tries):
            result = self.engine.infer(prompt, budget=self.budget)
            self.last_tokens += result.stats.total_tokens
            self.last_draws += 1
            lemmas = parse_lemma_reply(
                result.text, base_name=base, max_width=self.max_width
            )
            if not lemmas:
                lemmas = parse_lemma_plan(
                    first_head + result.text, base_name=base,
                    max_width=self.max_width,
                )
            if lemmas:
                break
        return lemmas
