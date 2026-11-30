"""Kernel-guided skeletal decomposition (v23).

The lemma-list decomposer buys structure by asking the frozen model for
auxiliary lemmas and then rebuilding the root from them. Two failures are
structural, not incidental: a proposed lemma can be irrelevant to the goal,
and the children can all be proved while the root still refuses to assemble
(measured: 17/74 miniF2F decompositions). Both failures disappear if the
model instead writes a *proof skeleton* — the goal's proof with the hard
steps left as ``sorry`` holes — because the skeleton is the assembly: once
the holes are filled in place, the root proof is already a single
kernel-checked declaration.

This module implements the pipeline:

    skeleton       the model continues the theorem and states a chain of
                   ``have`` steps, each proved by ``sorry``
    shape gate     the skeleton must elaborate with zero errors and at
                   least one hole (the kernel is the only critic)
    hole goals     the REPL returns the exact local context and goal at
                   every hole (``pos`` + ``goal``)
    filling        deterministic tactic portfolio first; on failure one
                   model draw asked to continue the file at that hole.
                   Every candidate is spliced at the hole's ``pos`` and the
                   whole declaration is re-checked
    acceptance     no errors and the sorry count did not increase; a
                   tactic that introduces a *smaller* hole (e.g. a nested
                   ``have``) is a legal reduction step

Soundness is never this module's job: every acceptance decision is a
kernel check of the full declaration, and the final proof counts only when
the kernel reports neither errors nor ``sorry``.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ach.inference.base import InferenceEngine

#: Same completion marker as the harness / official dpskcot protocol.
PROMPT_PREFIX = "\nComplete the following Lean 4 code:\n```lean4\n"

#: The model continues the theorem body. The instruction sits in a comment
#: before the declaration, in the raw-Lean-file modality the frozen prover
#: was measured to answer (chat-mode planning produces prose, not steps).
SKELETON_PROMPT = """{context}-- Next: write a proof skeleton for the theorem below.
-- A skeleton is a chain of at most {width} `have` steps, each stating a
-- fact the goal needs, with every proof left as `by sorry`. Every step
-- must use the hypotheses or an earlier step, and the last step must
-- reduce to the goal. Write the skeleton inside the theorem body now.

{goal_lines}
{statement}
  """

#: Model prompt for one hole: the file is complete up to the hole, so the
#: model's continuation is exactly the missing tactic block.
HOLE_PROMPT = """{context}-- Complete the proof below. The final `have` is missing its tactic
-- proof; its goal is shown in the comment. Write only that tactic block
-- (no new theorem), using the hypotheses and earlier `have` steps.
{goal_comment}
{prefix}"""

_DECL_RE = re.compile(r"^\s*(?:theorem|lemma)\s+[A-Za-z_][A-Za-z0-9_.']*", re.MULTILINE)
_FENCE_RE = re.compile(r"^\s*```(.*)$")
_PROSE_START_RE = re.compile(
    r"^\s*(?:#|Here|The |This |We |Note|Explanation|Proof of|Complete |```)"
)
_TACTIC_LINE_RE = re.compile(
    r"^\s*(?:have|haveI|let|show|calc|by|·|case|next|rw|simp|simpa|exact|"
    r"apply|refine|intro|intros|constructor|obtain|rcases|cases|induction|"
    r"use|exists|exfalso|contrapose|push_neg|by_cases|specialize|subst|"
    r"obtain|norm_num|norm_cast|push_cast|ring|ring_nf|linarith|nlinarith|"
    r"omega|positivity|field_simp|aesop|decide|trivial|assumption|rfl|"
    r"done|all_goals|any_goals|repeat|try|first|fail_if_success|suffices|"
    r"trans|convert|mono|gcongr|measure|termination_by|decreasing_by|"
    r"sorry|admit|set|letI|conv|enter|skip|trace_state)\b"
)

# Deterministic one-line tactic portfolio, tried in this order. Every
# acceptance is a kernel check, so a wrong tactic only costs a check.
BASE_TACTICS: tuple[str, ...] = (
    "rfl",
    "trivial",
    "assumption",
    "exact h",
    "exact h0",
    "exact h0.1",
    "exact h0.2",
    "simp_all",
    "linarith",
    "norm_num",
    "ring_nf",
    "simp",
    "positivity",
    "omega",
    "nlinarith",
    "field_simp",
    "norm_cast",
    "decide",
    # added after experiments/floor_expansion_probe.py measured it closing
    # one more miniF2F miss (mathd_numbertheory_135) at zero model cost;
    # last because it is the slowest check in the list.
    "aesop",
)


# ---------------------------------------------------------------------------
# Hole discovery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Hole:
    """One ``sorry`` in the checked declaration, with its exact goal."""

    start: int  # absolute offset of the ``sorry`` token
    end: int  # absolute offset just past it
    goal: str
    line: int
    column: int


@dataclass
class FillRecord:
    """One accepted hole replacement."""

    goal: str
    tactic: str
    source: str  # "portfolio" | "model"
    before: int  # sorry count before
    after: int  # sorry count after


@dataclass
class SkeletonResult:
    """Outcome of filling one skeleton to completion."""

    verified: bool = False
    code: str = ""
    initial_holes: int = 0
    remaining: int = 0
    fills: list[FillRecord] = field(default_factory=list)
    checks: int = 0
    draws: int = 0
    tokens: int = 0
    errors: list[str] = field(default_factory=list)
    skeleton_errors: list[str] = field(default_factory=list)

    @property
    def model_fills(self) -> int:
        return sum(1 for f in self.fills if f.source == "model")


def _line_offsets(text: str) -> list[int]:
    offsets = [0]
    for match in re.finditer(r"\n", text):
        offsets.append(match.end())
    return offsets


def holes_from_raw(raw: Any, code: str) -> list[Hole]:
    """Turn a REPL check's ``sorries`` payload into absolute-offset holes."""
    entries = raw.get("sorries") if isinstance(raw, dict) else None
    if not isinstance(entries, list):
        return []
    offsets = _line_offsets(code)
    holes: list[Hole] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        pos = entry.get("pos") or {}
        end = entry.get("endPos") or {}
        try:
            line = int(pos.get("line", 0))
            column = int(pos.get("column", 0))
            end_line = int(end.get("line", line))
            end_column = int(end.get("column", column))
        except (TypeError, ValueError):
            continue
        if line < 1 or line > len(offsets) or end_line < 1 or end_line > len(offsets):
            continue
        start = min(len(code), offsets[line - 1] + column)
        stop = min(len(code), offsets[end_line - 1] + end_column)
        if stop < start:
            continue
        # The token itself is the ground truth; the reported offsets may
        # include surrounding whitespace in other REPL builds.
        token = code[start:stop]
        if token.strip() != "sorry":
            found = code.find("sorry", start)
            if found != -1 and found - start <= 4:
                start, stop = found, found + len("sorry")
            else:
                continue
        holes.append(
            Hole(
                start=start,
                end=stop,
                goal=str(entry.get("goal", "")),
                line=line,
                column=column,
            )
        )
    holes.sort(key=lambda h: (h.start, h.end))
    return holes


# ---------------------------------------------------------------------------
# Skeleton extraction
# ---------------------------------------------------------------------------


def _strip_leading_by(body: str) -> str:
    body = body.lstrip("\n")
    if body.startswith("by\n") or body.startswith("by "):
        body = body[2:].lstrip("\n")
    elif body == "by":
        body = ""
    return body


def _body_after_declaration(block: str, statement: str) -> str | None:
    """The tactics after ``:= by`` in a full declaration block."""
    index = block.find(":= by")
    if index == -1:
        return None
    return block[index + len(":= by") :]


def _longest_tactic_run(lines: list[str]) -> str:
    """Keep the longest run of tactic-like/blank/indented lines."""
    best: list[str] = []
    current: list[str] = []
    for line in lines:
        keep = (
            not line.strip()
            or line[:1].isspace()
            or bool(_TACTIC_LINE_RE.match(line))
        )
        if keep:
            current.append(line)
            continue
        if len(current) > len(best):
            best = current
        current = []
    if len(current) > len(best):
        best = current
    return "\n".join(best).strip("\n")


def _candidate_body(block: str, statement: str) -> str | None:
    """One body candidate from a text block, declaration or tactic run."""
    decl = _DECL_RE.search(block)
    if decl is not None:
        body = _body_after_declaration(block[decl.start() :], statement)
        if body is not None and body.strip():
            return _strip_leading_by(body)
    run = _longest_tactic_run(block.split("\n"))
    return _strip_leading_by(run) if run.strip() else None


def extract_skeleton_body(reply: str, statement: str = "") -> str | None:
    """Pull a theorem-body continuation out of a raw model reply.

    The unfenced continuation is the completion model's native answer and
    the fenced blocks are typically explanatory restatements (the model
    often writes a skeleton, then a full proof inside a fence). Candidates
    are collected in that order; one containing ``sorry`` — an actual
    skeleton — wins over a sorry-free restatement. Returns ``None`` when no
    non-empty body is found.
    """
    if not reply or not reply.strip():
        return None
    text = reply.replace("\r\n", "\n")
    unfenced_lines: list[str] = []
    fenced: list[str] = []
    fence_open = False
    current: list[str] = []
    for line in text.split("\n"):
        fence = _FENCE_RE.match(line)
        if fence:
            info = fence.group(1).strip()
            if fence_open:
                fenced.append("\n".join(current))
                fence_open = False
                current = []
            elif info:
                # A bare fence with no info string and no open block is the
                # close of the prompt's own fence (the model continues in
                # it); only an info-string fence opens a new block.
                fence_open = True
                current = []
            continue
        if fence_open:
            current.append(line)
        else:
            unfenced_lines.append(line)
    if fence_open and current:  # an unterminated fence still carries code
        fenced.append("\n".join(current))

    candidates: list[str] = []
    for block in ["\n".join(unfenced_lines)] + fenced:
        body = _candidate_body(block, statement)
        if body is not None:
            candidates.append(body)
    if not candidates:
        return None
    for body in candidates:
        if re.search(r"\bsorry\b", body):
            return body
    return candidates[0]


def raw_reply_text(reply: Any) -> str:
    """The chat message content behind an ``InferenceResult``.

    ``reply.text`` is the protocol-spliced body and is empty whenever the
    splice failed (header missing, unterminated fence). Recovery needs the
    draft itself, which the engine keeps in ``meta['message']['content']``.
    """
    meta = getattr(reply, "meta", None) or {}
    message = meta.get("message") if isinstance(meta, dict) else None
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return message["content"]
    return getattr(reply, "text", "") or ""


def tolerant_code_block(raw: str) -> str | None:
    """The last lean block in a raw reply, tolerating an unterminated fence.

    The official prompt asks for a plan before the code, so a draw that hits
    the output cap can end inside the block. The proof is often complete by
    then; the kernel check decides whether the truncated block is usable.
    """
    if not raw:
        return None
    from ach.inference.dpsk import extract_code_block  # avoids an import cycle

    block = extract_code_block(raw)
    if block is not None:
        return block
    for fence in ("```lean4\n", "```lean\n"):
        index = raw.rfind(fence)
        if index != -1:
            return raw[index + len(fence):]
    return None


def tolerant_body(block: str | None, declaration: str = "") -> str | None:
    """The tactic body of a code block that may not echo the header.

    The strict splice requires the model to reproduce the declaration
    header; two thirds of measured dpskcot replies do not (v19 telemetry).
    The body after the last ``:= by`` is spliced into the *original*
    statement and kernel-checked, so a mismatched header costs a check,
    never soundness.
    """
    if not block:
        return None
    if declaration:
        start = block.rfind(declaration)
        if start != -1:
            end = start + len(declaration)
            body = block[end:]
            if body.strip():
                return body
    index = block.rfind(":= by")
    if index == -1:
        return None
    body = block[index + len(":= by"):]
    return body if body.strip() else None


def prefix_bodies(
    body: str,
    *,
    stop_line: int | None = None,
    limit: int = 120,
) -> list[str]:
    """Tactic-block prefixes cut at line boundaries, longest first.

    A draft can close the goal and then continue with unrelated tactics
    that fail; every prefix ending before the first kernel error is a
    candidate, and the kernel accepts only prefixes that prove the goal.
    """
    if not body.strip():
        return []
    lines = body.split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    end = len(lines)
    if stop_line is not None:
        end = max(1, min(end, stop_line))
    out: list[str] = []
    for cut in range(end - 1, 0, -1):
        line = lines[cut - 1]
        if not line.strip() or line.lstrip().startswith("--"):
            continue
        out.append("\n".join(lines[:cut]))
        if len(out) >= limit:
            break
    return out


def error_body_line(raw: Any, code: str, body_start_line: int) -> int | None:
    """Index of the first kernel error line inside a body, if any.

    ``body_start_line`` is the 0-based line of ``code`` where the body
    begins (the line holding the statement's ``:= by``). Returns ``None``
    when the error is in the statement or cannot be localized.
    """
    positions = error_positions(raw, code)
    if not positions:
        return None
    offsets = _line_offsets(code)
    line = 0
    for index, offset in enumerate(offsets):
        if offset <= positions[0]:
            line = index
        else:
            break
    index = line - body_start_line
    return index if index > 0 else None


def repair_variants(
    check: Callable[[str], Any],
    code: str,
    *,
    max_holes: int = 4,
    max_rounds: int = 8,
) -> list[tuple[str, str]]:
    """Hole skeletons from a failed proof, one per repair strategy.

    * ``hole`` keeps every step and only relaxes the innermost failing
      proof (the model's own structure is preserved; the statement may be
      false, in which case its hole is unprovable but harmless);
    * ``graft`` drops the outermost failing step, so a false intermediate
      statement cannot poison the skeleton.

    Both are returned when both elaborate without errors; the caller fills
    them and the kernel picks the one that completes.
    """
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    try:
        holed, _holes, errors = repair_skeleton(
            check, code, max_holes=max_holes, max_rounds=max_rounds
        )
        if not errors and holed != code:
            out.append(("hole", holed))
            seen.add(holed)
    except Exception:  # noqa: BLE001 - a repair strategy must not kill the run
        pass
    grafted = code
    for _ in range(max_rounds):
        result = check(grafted)
        if not result.errors:
            break
        positions = error_positions(result.raw, grafted)
        changed = False
        for pos in positions:
            candidate = truncate_before_failure(grafted, pos)
            if candidate is None or candidate == grafted:
                continue
            check_result = check(candidate)
            if len(check_result.errors) < len(result.errors):
                grafted = candidate
                changed = True
                break
        if not changed:
            break
    if grafted != code and grafted not in seen:
        result = check(grafted)
        if not result.errors:
            out.append(("graft", grafted))
    return out


def build_skeleton_prompt(
    context: str,
    statement: str,
    *,
    width: int = 4,
) -> str:
    goal_lines = "\n".join(
        "--   " + line for line in statement.strip().splitlines()
    )
    return SKELETON_PROMPT.format(
        context=context,
        width=width,
        goal_lines=goal_lines,
        statement=statement.rstrip() + "\n",
    )


def build_hole_prompt(context: str, code: str, hole: Hole) -> str:
    goal_comment = "\n".join(
        "--   " + line for line in hole.goal.splitlines()
    )
    return HOLE_PROMPT.format(
        context=context,
        goal_comment=goal_comment,
        prefix=code[: hole.start],
    )


# ---------------------------------------------------------------------------
# Standalone hole reconstruction
#
# A completion model reading the skeleton keeps copying its ``sorry``
# pattern. The frozen prover is far better at its native task: a complete
# standalone declaration ending in ``:= by``. The skeleton carries exact
# types for every theorem binder and every ``have``, so the hole's local
# context can be rebuilt verbatim — no pretty-printed type information is
# lost, and the official dpskcot protocol can be used to fill it.
# ---------------------------------------------------------------------------

_HAVE_RE = re.compile(
    r"^(?P<indent>[ \t]*)have\s+(?P<name>[A-Za-z_][A-Za-z0-9_.'₀-₉]*)\s*:\s*"
    r"(?P<type>.+?)\s*:=\s*by\b"
)
_BINDER_GROUP_RE = re.compile(r"[\(\{\[]")


@dataclass(frozen=True)
class _Have:
    name: str
    type: str
    indent: int
    header_start: int
    scope_end: int
    line: int


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _split_signature(statement: str) -> tuple[str, str, str] | None:
    """(binders, goal, declaration_head) of a theorem signature.

    The split point is the first top-level ``:`` after the declaration
    name; binder types may contain ``:`` inside brackets. Returns ``None``
    if the statement does not look like a declaration ending in ``:= by``.
    """
    text = statement.replace("\r\n", "\n")
    body = text.rfind(":= by")
    if body == -1:
        return None
    sig = text[:body]
    decl = _DECL_RE.search(sig)
    if decl is None:
        return None
    start = decl.start()
    name = re.match(r"\s*(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)", sig[start:])
    if name is None:
        return None
    cursor = start + name.end()
    depth = 0
    colon = -1
    for index in range(cursor, len(sig)):
        char = sig[index]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth = max(0, depth - 1)
        elif char == ":" and depth == 0:
            colon = index
            break
    if colon == -1:
        return None
    binders = sig[cursor:colon].strip()
    goal = sig[colon + 1 :].strip()
    if not goal:
        return None
    return binders, goal, sig[start:].strip()


def _binder_names(binders: str) -> set[str] | None:
    """Names bound by a binder group string; ``None`` on unparseable input."""
    names: set[str] = set()
    index = 0
    while index < len(binders):
        char = binders[index]
        if char.isspace() or char == ",":
            index += 1
            continue
        if char not in "({[":
            return None
        close = ")" if char == "(" else "}" if char == "{" else "]"
        depth = 0
        end = index
        while end < len(binders):
            if binders[end] == char:
                depth += 1
            elif binders[end] == close:
                depth -= 1
                if depth == 0:
                    break
            end += 1
        if end >= len(binders):
            return None
        inside = binders[index + 1 : end]
        # The name list is before the first top-level colon.
        d = 0
        colon = -1
        for pos, c in enumerate(inside):
            if c in "([{":
                d += 1
            elif c in ")]}":
                d = max(0, d - 1)
            elif c == ":" and d == 0:
                colon = pos
                break
        if colon == -1:
            return None
        for token in inside[:colon].replace(",", " ").split():
            if token != "_":
                names.add(token)
        index = end + 1
    return names


def _parse_haves(code: str) -> list[_Have]:
    """Top-level ``have`` headers in a tactic block, with their scopes."""
    lines = code.replace("\r\n", "\n").split("\n")
    offsets = _line_offsets(code.replace("\r\n", "\n"))
    haves: list[_Have] = []
    for line_no, line in enumerate(lines):
        match = _HAVE_RE.match(line)
        if match is None:
            continue
        indent = len(match.group("indent").replace("\t", "    "))
        # The scope ends at the next nonblank line indented at most at the
        # have's own indentation.
        end_line = len(lines)
        for later in range(line_no + 1, len(lines)):
            candidate = lines[later]
            if not candidate.strip():
                continue
            if _indent_of(candidate) <= indent:
                end_line = later
                break
        haves.append(
            _Have(
                name=match.group("name"),
                type=match.group("type").strip(),
                indent=indent,
                header_start=offsets[line_no] + match.start("indent"),
                scope_end=offsets[end_line] if end_line < len(offsets) else len(code),
                line=line_no + 1,
            )
        )
    return haves


def _absolute_pos(pos: dict[str, Any], code: str) -> int | None:
    try:
        line = int(pos.get("line", 0))
        column = int(pos.get("column", 0))
    except (TypeError, ValueError):
        return None
    offsets = _line_offsets(code)
    if line < 1 or line > len(offsets):
        return None
    return min(len(code), offsets[line - 1] + column)


def error_positions(raw: Any, code: str) -> list[int]:
    """Absolute offsets of kernel error messages, earliest first."""
    messages = raw.get("messages") if isinstance(raw, dict) else None
    if not isinstance(messages, list):
        return []
    positions: list[int] = []
    for message in messages:
        if not isinstance(message, dict) or message.get("severity") != "error":
            continue
        pos = _absolute_pos(message.get("pos") or {}, code)
        if pos is not None:
            positions.append(pos)
    return sorted(set(positions))


def replace_failure_with_hole(code: str, pos: int) -> str | None:
    """Turn the innermost failed ``have`` (or tactic) at ``pos`` into a hole.

    The kernel reports the position of the first error. Replacing the
    enclosing step's proof with ``sorry`` leaves the rest of the model's
    proof untouched, so a successful fill later is a single kernel-checked
    declaration: the assembly is the model's own proof, not a rebuilt one.
    """
    haves = _parse_haves(code)
    enclosing = [
        have for have in haves if have.header_start < pos < have.scope_end
    ]
    if enclosing:
        have = enclosing[-1]  # deepest enclosing step
        body = code.find(":= by", have.header_start, have.scope_end)
        if body == -1:
            return None
        start = body + len(":= by")
        # Keep the header line's remainder (usually just whitespace).
        return code[:start] + " sorry\n" + code[have.scope_end :]
    # No enclosing have: replace the whole tactic line at the error.
    lines = code.split("\n")
    offsets = _line_offsets(code)
    line_index = 0
    for index in range(len(lines)):
        if offsets[index] <= pos < offsets[index] + len(lines[index]) + 1:
            line_index = index
            break
    line = lines[line_index]
    stripped = line.strip()
    if not stripped or stripped.startswith(("theorem ", "lemma ")):
        return None
    indent = " " * _indent_of(line)
    lines[line_index] = indent + "sorry"
    return "\n".join(lines)


def truncate_before_failure(code: str, pos: int) -> str | None:
    """Keep the error-free prefix and make the remaining goal one hole.

    Unlike :func:`replace_failure_with_hole`, this drops the failed step's
    *statement* as well as its proof. A failed ``have`` may be false; a
    ``sorry`` for a false statement can never be filled. Truncating at the
    outermost enclosing step preserves only steps that already elaborated
    and leaves the goal at the state before the failure.
    """
    haves = _parse_haves(code)
    enclosing = [
        have for have in haves if have.header_start < pos < have.scope_end
    ]
    if enclosing:
        outer = enclosing[0]
        line_start = code.rfind("\n", 0, outer.header_start) + 1
        indent = " " * _indent_of(code[line_start:])
        return code[: outer.header_start] + indent + "sorry\n"
    lines = code.split("\n")
    offsets = _line_offsets(code)
    line_index = 0
    for index in range(len(lines)):
        if offsets[index] <= pos < offsets[index] + len(lines[index]) + 1:
            line_index = index
            break
    line = lines[line_index]
    if not line.strip() or line.strip().startswith(("theorem ", "lemma ")):
        return None
    indent = " " * _indent_of(line)
    return "\n".join(lines[:line_index] + [indent + "sorry"]) + "\n"


def repair_skeleton(
    check: Callable[[str], Any],
    code: str,
    *,
    max_holes: int = 6,
    max_rounds: int = 12,
) -> tuple[str, int, list[str]]:
    """Convert a failed proof into a hole skeleton, one kernel error a time.

    Returns ``(code, holes, errors)``. Every iteration is a kernel check;
    the loop stops when the declaration has no errors, when no error can be
    localized, or when the hole cap is reached. The returned skeleton has
    no errors and at least one ``sorry`` (or the original code with its
    errors, when nothing could be localized).
    """
    result = check(code)
    errors = list(result.errors)
    holes = result.sorries
    rounds = 0
    while errors and rounds < max_rounds and holes < max_holes:
        rounds += 1
        positions = error_positions(result.raw, code)
        changed = False
        for pos in positions:
            candidate = replace_failure_with_hole(code, pos)
            if candidate is None or candidate == code:
                continue
            check_result = check(candidate)
            if len(check_result.errors) < len(errors):
                code = candidate
                result = check_result
                errors = list(check_result.errors)
                holes = check_result.sorries
                changed = True
                break
        if not changed:
            break
    return code, holes, errors


def _goal_context_names(goal: str) -> set[str]:
    """Hypothesis names printed in a REPL goal (lines before ``⊢``)."""
    names: set[str] = set()
    for line in goal.splitlines():
        if "⊢" in line:
            break
        text = line.strip()
        if not text:
            continue
        # ``name₁ name₂ : type`` (local definitions keep the same shape).
        before = text.split(":", 1)[0]
        for token in before.split():
            if re.match(r"^[A-Za-z_][A-Za-z0-9_.'₀-₉]*$", token):
                names.add(token)
    return names


def reconstruct_hole_declaration(
    statement: str,
    code: str,
    hole: Hole,
    *,
    name: str = "skel_hole",
) -> str | None:
    """A standalone declaration whose goal is the hole.

    Returns ``None`` when the local context cannot be rebuilt exactly
    (tactic-introduced variables, shadowed names, or a multi-line ``have``
    header); callers then fall back to the in-context continuation prompt.
    """
    split = _split_signature(statement)
    if split is None:
        return None
    binders, theorem_goal, _head = split
    binder_names = _binder_names(binders)
    if binder_names is None:
        return None
    haves = _parse_haves(code)
    enclosing = [
        have
        for have in haves
        if have.header_start < hole.start < have.scope_end
    ]
    goal = enclosing[-1].type if enclosing else theorem_goal
    # Only steps whose scope has already closed are in scope at the hole.
    # The enclosing chain is excluded automatically (its scope still covers
    # the hole): a ``have h : G := by ...`` cannot refer to ``h`` while its
    # own proof is being elaborated, so including an enclosing step would
    # make the hole trivially (and circularly) provable. A step nested in a
    # *completed* have was local to that proof and is not in scope either —
    # a grafted skeleton can carry such nested steps, and treating them as
    # hypotheses would invent facts the checked code never exported.
    completed = [
        have
        for have in haves
        if have.header_start < hole.start and have.scope_end <= hole.start
    ]
    scoped = [
        have
        for have in completed
        if not any(
            other.header_start < have.header_start < other.scope_end
            for other in completed
            if other is not have
        )
    ]
    # Duplicate names shadow earlier bindings, so only the most recent one
    # is in scope; the list keeps source order for readability.
    latest: dict[str, _Have] = {have.name: have for have in scoped}
    sources = [have for have in scoped if latest[have.name] is have]
    if any(have.name in binder_names for have in sources):
        return None  # shadowing a binder cannot be rebuilt verbatim
    # The printed context is ground truth for scope: every name it shows
    # must exist in the rebuilt declaration, or the reconstruction would
    # be missing a hypothesis.
    context_names = _goal_context_names(hole.goal)
    known = set(binder_names) | {have.name for have in sources}
    if not context_names <= known:
        return None

    parts = [f"theorem {name}"]
    if binders:
        parts.append(binders)
    for have in sources:
        parts.append(f"({have.name} : {have.type})")
    parts.append(f": {goal} := by")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Splicing
# ---------------------------------------------------------------------------


def _indent_block(body: str, base_indent: int) -> str:
    """Indent a multi-line tactic block for insertion after ``:= by``."""
    lines = body.replace("\r\n", "\n").split("\n")
    first = lines[0].strip()
    rest = [line.rstrip() for line in lines[1:]]
    while rest and not rest[0].strip():
        rest.pop(0)
    while rest and not rest[-1].strip():
        rest.pop()
    if not rest:
        return first
    indent = " " * (base_indent + 2)
    adjusted = []
    for line in rest:
        stripped = line.lstrip(" ")
        # Preserve relative nesting for already-indented lines; otherwise
        # place the line at the tactic-block indentation.
        extra = max(0, len(line) - len(stripped) - base_indent)
        adjusted.append(indent + " " * extra + stripped)
    return first + "\n" + "\n".join(adjusted)


def splice_tactic(code: str, hole: Hole, tactic: str) -> str:
    """Replace the hole's ``sorry`` with a tactic body."""
    line_start = code.rfind("\n", 0, hole.start) + 1
    base_indent = len(code[line_start:]) - len(code[line_start:].lstrip(" "))
    block = _indent_block(tactic, base_indent)
    return code[: hole.start] + block + code[hole.end :]


# ---------------------------------------------------------------------------
# Filling
# ---------------------------------------------------------------------------


def _context_hypotheses(goal: str) -> list[str]:
    """Hypothesis names in a printed goal, for ``exact <name>`` attempts."""
    names: list[str] = []
    for line in goal.splitlines():
        if "⊢" in line:
            break
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_.'₀-₉]*)\s*(?:\s\w+\s*)*:", line)
        if match:
            names.append(match.group(1))
    return names


def _exit_variants(body: str) -> list[str]:
    """Body plus variants that close the goal from the body's last ``have``.

    The frozen prover frequently answers a hole with

        have h_main : <goal> := by <proof>

    and stops — it proved the goal as an intermediate fact but never used
    it. Appending ``exact h_main`` (or an earlier top-level step) turns
    that into a complete hole proof when the inner proof is real; when the
    inner proof still has a hole, the variant is a legal reduction and the
    next round targets the inner hole.
    """
    variants = [body]
    if not body.strip():
        return variants
    haves = _parse_haves(body + "\n")
    for have in reversed(haves):
        tail = body.rstrip().split("\n")[-1].strip()
        if re.match(
            rf"(?:exact|apply|refine|assumption)\s+{re.escape(have.name)}\b",
            tail,
        ):
            continue
        variants.append(body.rstrip() + f"\n  exact {have.name}")
    return variants


def _portfolio(goal: str) -> list[str]:
    names = _context_hypotheses(goal)
    tactics = list(BASE_TACTICS)
    for name in names:
        for candidate in (f"exact {name}", f"linarith [{name}]", f"rw [{name}]"):
            if candidate not in tactics:
                tactics.append(candidate)
    return tactics


def fill_skeleton(
    check: Callable[[str], Any],
    code: str,
    *,
    engine: InferenceEngine | None = None,
    context: str = "",
    statement: str = "",
    max_draws: int = 12,
    max_checks: int = 600,
    on_draw: Callable[[], bool] | None = None,
    on_reply: Callable[[int, str, str, bool], None] | None = None,
) -> SkeletonResult:
    """Fill every hole in ``code`` until the kernel accepts or budget ends.

    ``check`` is ``LeanReplVerifier.check`` (or a compatible callable). The
    declaration is always checked whole, so a splice can never be accepted
    on a locally plausible but globally invalid proof.
    """
    result = SkeletonResult(code=code)
    if not statement:
        marker = code.find(":= by")
        statement = code[: marker + len(":= by")] if marker != -1 else code
    chat_engine = getattr(engine, "name", "") == "ollama-dpskcot"
    first = check(code)
    result.checks += 1
    result.initial_holes = first.sorries
    if not first.verified and first.errors:
        result.skeleton_errors = list(first.errors)
        result.remaining = first.sorries
        return result
    if first.verified:
        result.verified = True
        return result

    best_code = code
    best_sorries = first.sorries
    previous_goals: dict[str, int] = {}
    failed: set[tuple[str, str]] = set()
    while result.checks < max_checks:
        holes = holes_from_raw(first.raw, best_code)
        if not holes:
            result.errors = list(first.errors)
            break

        # Deterministic sweep over every hole, shortest goal first: a free
        # fill anywhere is accepted before any draw is spent. Fills shift
        # later positions, so the sweep restarts from a fresh check after
        # each acceptance. A (goal text, tactic) pair that already failed
        # is not checked again.
        accepted = False
        for hole in sorted(holes, key=lambda h: len(h.goal)):
            goal_key = " ".join(hole.goal.split())
            for tactic in _portfolio(hole.goal):
                if result.checks >= max_checks:
                    break
                cache_key = (goal_key, tactic)
                if cache_key in failed:
                    continue
                candidate = splice_tactic(best_code, hole, tactic)
                check_result = check(candidate)
                result.checks += 1
                if check_result.errors:
                    failed.add(cache_key)
                    continue
                if check_result.sorries < best_sorries:
                    result.fills.append(
                        FillRecord(
                            goal=hole.goal,
                            tactic=tactic,
                            source="portfolio",
                            before=best_sorries,
                            after=check_result.sorries,
                        )
                    )
                    best_code = candidate
                    first = check_result
                    best_sorries = check_result.sorries
                    result.verified = check_result.verified
                    accepted = True
                    break
            if accepted:
                break
        if accepted:
            if result.verified:
                break
            continue

        # One model draw for the cheapest remaining hole. The chat engine
        # is handed a standalone declaration rebuilt from the skeleton's
        # exact types (its native task); a completion engine keeps the
        # in-context continuation.
        hole = min(holes, key=lambda h: len(h.goal))
        goal_key = " ".join(hole.goal.split())
        previous_goals[goal_key] = previous_goals.get(goal_key, 0) + 1
        if engine is None or result.draws >= max_draws:
            result.errors = list(first.errors) or [
                "no deterministic tactic closed the hole and the draw "
                "budget is exhausted"
            ]
            break
        # A shape that keeps re-proposing the same goal would loop.
        if previous_goals[goal_key] > 3:
            result.errors = list(first.errors) or [
                "hole goal repeated without progress"
            ]
            break
        if on_draw is not None and not on_draw():
            result.errors = ["draw refused by budget"]
            break
        declaration = None
        if chat_engine:
            declaration = reconstruct_hole_declaration(
                statement, best_code, hole,
                name=f"skel_hole_{result.draws + 1}",
            )
        if declaration is not None:
            prompt = PROMPT_PREFIX + context + declaration
        else:
            prompt = build_hole_prompt(context, best_code, hole)
        reply = engine.infer(prompt)
        result.draws += 1
        result.tokens += reply.stats.total_tokens
        raw_reply = raw_reply_text(reply)
        if declaration is not None:
            # The strict splice of a hole draw is empty whenever the model
            # reformats the declaration header; the body after ``:= by`` is
            # still a candidate and the whole declaration is re-checked.
            block = tolerant_code_block(raw_reply)
            body = tolerant_body(block, declaration) or reply.text
        else:
            body = extract_skeleton_body(raw_reply, "")
        accepted_body: str | None = None
        accepted_check = None
        if body is not None and body.strip() and body.strip() != "sorry":
            for variant in _exit_variants(body):
                candidate = splice_tactic(best_code, hole, variant)
                check_result = check(candidate)
                result.checks += 1
                if (
                    not check_result.errors
                    and check_result.sorries <= best_sorries
                ):
                    accepted_body = variant
                    accepted_check = check_result
                    if check_result.verified:
                        break
        if on_reply is not None:
            on_reply(
                result.draws, hole.goal, raw_reply,
                accepted_body is not None,
            )
        if accepted_body is None:
            continue
        assert accepted_check is not None
        result.fills.append(
            FillRecord(
                goal=hole.goal,
                tactic=accepted_body,
                source="model",
                before=best_sorries,
                after=accepted_check.sorries,
            )
        )
        best_code = splice_tactic(best_code, hole, accepted_body)
        first = accepted_check
        best_sorries = accepted_check.sorries
        if first.verified:
            result.verified = True
            break

    result.code = best_code
    result.remaining = best_sorries
    if not result.verified and not result.errors:
        result.errors = list(first.errors) or ["holes remain"]
    return result
