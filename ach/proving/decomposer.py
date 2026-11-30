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
from collections.abc import Callable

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
{context_lines}-- Plan: first prove {min_width} to {max_width} small auxiliary lemmas, each
-- strictly simpler than the goal above, each
-- with a complete real proof (no sorry), so that the goal follows from them.
-- Write the auxiliary lemmas now, one after another.

{first_head}"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

#: A line that begins a top-level declaration — the split points used to slice
#: a planner continuation into candidate lemma blocks.
_DECL_START_RE = re.compile(
    r"^[ \t]*(?:theorem|lemma)\s+[A-Za-z_][A-Za-z0-9_.']*", re.MULTILINE
)

# Degenerate propositions (H6 anti-degeneration guard). Measured on the
# v19 run: the planner sometimes emits ``False → goal`` lemmas (provable by
# ``intro h; simp_all``, useless as premises — the parent can never produce
# False), ``True`` restatements, or ``(h : False)`` hypotheses. These pass
# a completeness check and even the kernel, so they are rejected on
# proposition shape. Matched against the α-normalized key, so binder names
# cannot hide them. ``False ∨ Q``-style lemmas stay admissible: only the
# useless-from-False arrow is refused.
_DEGENERATE_RES = (
    re.compile(r"^theorem : True$"),
    re.compile(r"^theorem : False (?:→|->)"),
    re.compile(r"\(v\d+ : False\)"),
)


def is_degenerate_key(key: str) -> bool:
    """True for propositions that are useless as premises however provable."""
    return any(pattern.search(key) for pattern in _DEGENERATE_RES)


def _admitted(
    key: str,
    seen: set[str],
    *,
    parent_key: str | None,
    strict: bool,
) -> bool:
    """Admission rule for one proposed lemma's α-key.

    Drops degenerate propositions, restatements of the parent (the root path
    already drops a lemma restating the goal), duplicates, and — when
    ``strict`` (depth ≥ 2) — any lemma not strictly smaller than its parent
    by head word count: a deep split that does not shrink the goal is a
    degenerate split, not progress (H6).
    """
    if key is None or key in seen:
        return False
    if is_degenerate_key(key):
        return False
    if parent_key is not None:
        if key == parent_key:
            return False
        if strict and len(key.split()) >= len(parent_key.split()):
            return False
    return True


def _extract_json_lemmas(text: str) -> list | None:
    """The ``lemmas`` list if ``text`` carries a parseable JSON payload.

    Distinguishes "the model answered in JSON" (a list, possibly empty) from
    "no JSON here" (None), so the proposer can route to the Lean-native
    parser only for genuine file continuations — a JSON reply whose lemmas
    were all refused must not be re-parsed as Lean prose.
    """
    if not text:
        return None
    match = _JSON_RE.search(text)
    if match is None:
        return None
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    raw = payload.get("lemmas") if isinstance(payload, dict) else None
    return raw if isinstance(raw, list) else None


def parse_lemma_reply(
    text: str,
    *,
    base_name: str,
    max_width: int,
    parent_key: str | None = None,
    strict: bool = False,
) -> list[str]:
    """Parse and validate a JSON planner reply into renamed lemma declarations.

    Tolerates code fences and surrounding prose. A proposal is admitted only
    if it looks like a complete ``:= by`` declaration with a non-empty,
    sorry-free body and passes the admission rule (degenerate propositions,
    parent restatements, and — under ``strict`` — non-shrinking splits are
    dropped); everything else is dropped. Accepted declarations are renamed
    to ``<base>_aux<n>`` so they cannot collide with each other or with the
    root theorem, deduplicated by proposition signature, and capped at
    ``max_width``.
    """
    if not text:
        return []
    raw = _extract_json_lemmas(text)
    if raw is None:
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
        if not _admitted(key, seen, parent_key=parent_key, strict=strict):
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


def parse_lemma_plan(
    text: str,
    *,
    base_name: str,
    max_width: int,
    parent_key: str | None = None,
    strict: bool = False,
) -> list[str]:
    """Extract auxiliary lemmas from a Lean-native planner completion.

    The planning prompt ends with the head of the first lemma, so the reply is
    a raw file continuation: zero or more complete ``theorem``/``lemma``
    declarations, possibly interleaved with comments or prose. Blocks sliced
    at declaration keywords are admitted only if they pass the same
    completeness/sorry/signature/admission checks as the JSON path, then
    renamed, deduplicated by proposition, and capped at ``max_width``. The
    kernel remains the real judge of whatever survives.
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
        if not _admitted(key, seen, parent_key=parent_key, strict=strict):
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
        catch_draw_errors: bool = False,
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
        # False propagates engine exceptions to the caller (the controller
        # and the pilot journal own their abort traces).  True treats a
        # failed draw as a charged miss and continues under the tries cap:
        # in the depth-2 arm three planner stalls lost whole theorems with
        # zero samples before this existed.
        self.catch_draw_errors = catch_draw_errors
        self.last_tokens = 0
        self.last_draws = 0

    def propose(
        self,
        root_statement: str,
        theorem_name: str = "",
        *,
        width: int | None = None,
        goal_context: str = "",
        parent_key: str | None = None,
        strict: bool = False,
        before_draw: Callable[[], bool] | None = None,
    ) -> list[str]:
        """Return validated, renamed auxiliary declarations (possibly none).

        The prompt is a Lean file ending with the head of the first auxiliary
        lemma, so the frozen prover answers by continuing the file. A JSON
        reply is still understood if the model produces one anyway. Up to
        ``tries`` draws are made, stopping at the first that parses to at
        least one lemma; ``last_tokens``/``last_draws`` account every draw.

        ``width`` overrides ``max_width`` for this call (the harness decays
        width with depth); ``goal_context`` is pre-formatted ``--`` comment
        lines (ancestor chain, proved siblings) that make a deep split
        informed; ``parent_key``/``strict`` drive the admission rule for
        shrinking splits. ``before_draw`` authorizes and charges each draw
        before inference; returning False stops retries without an engine
        call. Standalone callers may omit it and use the tries cap alone.
        """
        base = sanitize_name(
            theorem_name or declaration_name(root_statement) or "thm"
        )
        max_width = width if width is not None else self.max_width
        max_width = max(2, min(max_width, self.max_width))
        goal_lines = "\n".join(
            "--   " + line for line in root_statement.strip().splitlines()
        )
        first_head = f"theorem {base}_aux1 :"
        prompt = _DECOMPOSE_PROMPT.replace("{goal_lines}", goal_lines)
        prompt = prompt.replace(
            "{min_width}", str(min(self.min_width, max_width))
        )
        prompt = prompt.replace("{max_width}", str(max_width))
        prompt = prompt.replace("{context_lines}", goal_context)
        prompt = prompt.replace("{first_head}", first_head)
        self.last_tokens = 0
        self.last_draws = 0
        lemmas: list[str] = []
        for _ in range(self.tries):
            if before_draw is not None and not before_draw():
                break
            try:
                result = self.engine.infer(prompt, budget=self.budget)
            except Exception:
                if not self.catch_draw_errors:
                    raise
                # A timeout or transport failure consumes the paid draw but
                # must not abort the whole root (opt-in; see
                # ``catch_draw_errors``).  The draw is counted --- it was
                # charged through ``before_draw`` --- and the next try
                # proceeds under the same tries cap.
                self.last_draws += 1
                continue
            self.last_tokens += result.stats.total_tokens
            self.last_draws += 1
            if _extract_json_lemmas(result.text) is not None:
                # A JSON reply is authoritative: if admission refused every
                # lemma in it, that is the answer for this draw — the text
                # must not be re-parsed as a Lean file continuation.
                lemmas = parse_lemma_reply(
                    result.text,
                    base_name=base,
                    max_width=max_width,
                    parent_key=parent_key,
                    strict=strict,
                )
            else:
                lemmas = parse_lemma_plan(
                    first_head + result.text,
                    base_name=base,
                    max_width=max_width,
                    parent_key=parent_key,
                    strict=strict,
                )
            if lemmas:
                break
        return lemmas
