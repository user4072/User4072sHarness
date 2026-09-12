"""Lean declaration text handling for the proof-DAG subsystem.

The Cognitive IR of Section 32 needs a concrete syntax layer: nodes in the
proof DAG are Lean declarations, and everything the kernel sees (proposed
lemmas, composed proof blocks) is built here, in one place, so the rest of
the subsystem never manipulates declaration text ad hoc.

All helpers are deliberately conservative string operations; soundness never
depends on them. Every candidate is re-checked by the Lean kernel before it
counts as proved.
"""

from __future__ import annotations

import re

#: A complete top-level proposition declaration: ``theorem name ... := by``.
_DECL_RE = re.compile(r"^\s*(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)")
_FENCE_LINE_RE = re.compile(r"^\s*```.*$", re.MULTILINE)
#: Leading docstrings, module docs, line comments, and attributes are prose
#: around a declaration, not part of its proposition (miniF2F statements
#: arrive documented; the key must not depend on the documentation).
_LEADING_PROSE_RES = (
    re.compile(r"\A\s*/--.*?-/(?=\s)", re.DOTALL),  # docstring
    re.compile(r"\A\s*/-!.*?-/(?=\s)", re.DOTALL),  # module doc
    re.compile(r"\A\s*--[^\n]*"),                  # line comment
    re.compile(r"\A\s*@\[[^\n]*\]"),                # attribute
)
# The first ":=" that is not inside a comment/structure field is, for our
# purposes, the signature/body separator; declarations we handle always end
# their signature with ":= by".
_BODY_SPLIT_RE = re.compile(":=")

# ---------------------------------------------------------------------------
# α-normalization of bound variables (Section 9.2 / the v19 H4 fix)
#
# Sources restate the same mathematics with different binder and hypothesis
# names — ``(a b : ℝ) (h₀ : …)`` versus ``(x y : ℝ) (h1 : …)`` — so keys that
# retain those names never collide across sources. α-normalization renames
# every *bound* name to ``v0, v1, ...`` in order of first appearance, which
# makes such restatements produce the same proposition key.
#
# Safety: over-binding (renaming a global by mistake) can only create a false
# merge, and every library reuse is re-checked by the Lean kernel, so the
# cost of a wrong collision is kernel time, never soundness (Section 41).
# Under-binding (a missed binder) only misses a reuse. On any parse
# uncertainty the text is returned unchanged — the pre-α key semantics.
# ---------------------------------------------------------------------------

#: One lexical token: a Lean identifier (letter/underscore start, then word
#: characters or primes — subscripts like ``₀`` are word characters), a
#: numeric literal, or any other single non-space character. ``!`` and ``?``
#: are deliberately NOT identifier characters: ``n!`` is the factorial of a
#: bound ``n``, and folding it into one token would hide that occurrence.
_TOKEN_RE = re.compile(r"[^\W\d][\w']*|\d[\w.]*|\S", re.UNICODE)
_ID_START_RE = re.compile(r"[^\W\d]", re.UNICODE)
_OPENERS = {"(": ")", "{": "}", "[": "]"}
_CLOSERS = {")": "(", "}": "{", "]": "["}
#: Keywords that introduce binders in ASCII or unicode form.
_QUANT_IDS = {"forall", "exists", "fun"}
_QUANT_SYMS = {"∀", "∃", "λ"}
#: After a binder, these relation sugars mean the following identifiers are
#: references, not new binders: ``∀ n ≥ 1``, ``∀ x ∈ s``.
_SUGAR_OPS = {"∈", "∉", "⊆", "⊇", "<", ">", "≤", "≥", "=", "≠"}


def _tokenize(head: str) -> list[tuple[str, str, int]]:
    """(kind, text, start) triples; kind is 'id', 'num', or 'sym'."""
    out: list[tuple[str, str, int]] = []
    for match in _TOKEN_RE.finditer(head):
        text = match.group(0)
        if _ID_START_RE.match(text):
            kind = "id"
        elif text[0].isdigit():
            kind = "num"
        else:
            kind = "sym"
        out.append((kind, text, match.start()))
    return out


def _token_depths(tokens: list[tuple[str, str, int]]) -> list[int]:
    """Nesting depth each token sits at (openers at d, contents at d+1)."""
    depths: list[int] = []
    depth = 0
    for _kind, text, _start in tokens:
        if text in _CLOSERS:
            depth = max(0, depth - 1)
        depths.append(depth)
        if text in _OPENERS:
            depth += 1
    return depths


def _matching_closer(
    tokens: list[tuple[str, str, int]], depths: list[int], index: int
) -> int | None:
    """Index of the closer matching the opener at ``index``, or None."""
    base = depths[index]
    for j in range(index + 1, len(tokens)):
        if depths[j] < base:
            return j if tokens[j][1] == _OPENERS[tokens[index][1]] else None
        if depths[j] == base and tokens[j][1] == _OPENERS[tokens[index][1]]:
            return j
    return None


def _group_binder_names(
    inner: list[tuple[str, str, int]], opener: str
) -> list[tuple[int, str]] | None:
    """(start, name) pairs bound by one top-level binder group; None = uncertain.

    ``(a b : ℝ)`` / ``{x : ℕ}`` bind the identifiers before the group-level
    ``:``. ``[CommRing R]`` binds the arguments after the class name;
    ``[inst : CommRing R]`` additionally binds the optional instance name.
    """
    # First ':' at the group's own level (depth 0 inside ``inner``).
    inner_depths = _token_depths(inner)
    colon_at = None
    for j, (_kind, text, _start) in enumerate(inner):
        if text == ":" and inner_depths[j] == 0:
            colon_at = j
            break
    if opener in ("(", "{"):
        if colon_at is None:
            return None  # ``(a b)`` without a type is not a binder group we know
        return [
            (start, text)
            for kind, text, start in inner[:colon_at]
            if kind == "id"
        ]
    # Instance group ``[...]``.
    names: list[tuple[int, str]] = []
    if colon_at is not None:
        names.extend(
            (start, text)
            for kind, text, start in inner[:colon_at]
            if kind == "id"
        )
        rest = inner[colon_at + 1 :]
    else:
        rest = inner
    # Skip the class name itself (the first identifier); everything after
    # it in ``[CommRing R]`` / ``[Module ℝ G]`` is a bound argument.
    first_id = True
    for kind, text, start in rest:
        if kind == "id":
            if not first_id:
                names.append((start, text))
            first_id = False
    return names


def _top_level_binder_groups(
    tokens: list[tuple[str, str, int]], depths: list[int]
) -> list[tuple[int, str]] | None:
    """Binders from the declaration's leading ``(…)`/`{…}`/`[…]` groups.

    Returns None on shapes the scanner does not confidently understand —
    the caller then falls back to the pre-α text (a missed normalization
    is safe; a mangled one would not be).
    """
    binders: list[tuple[int, str]] = []
    index = 0
    saw_keyword = False
    while index < len(tokens):
        kind, text, start = tokens[index]
        if depths[index] > 0:
            index += 1
            continue
        if kind == "id" and text in ("theorem", "lemma"):
            saw_keyword = True
            index += 1
            continue
        if text in _OPENERS:
            close = _matching_closer(tokens, depths, index)
            if close is None:
                return None
            names = _group_binder_names(tokens[index + 1 : close], text)
            if names is None:
                return None
            binders.extend(names)
            index = close + 1
            continue
        if text == ":":
            return binders  # result type reached; binder groups are done
        if kind == "id":
            return None if saw_keyword else binders
        return None
    return binders


def _quantifier_binders(
    tokens: list[tuple[str, str, int]],
    depths: list[int],
    index: int,
) -> list[tuple[int, str]]:
    """Names bound by the quantifier/lambda whose keyword is at ``index``.

    Collects identifiers at the quantifier's own level (and the first
    identifier inside an annotated ``(``) until the group-level ``:``) up to
    the depth-0 ``,`` (``∀``/``∃``) or ``=>`` / ``↦`` (``fun``/``λ``), or until
    the span is left. Relation sugars (``∀ n ≥ 1``, ``∀ x ∈ s``) stop name
    collection: the operands are references, not binders.
    """
    base = depths[index]
    is_fun = tokens[index][1] in ("fun", "λ")
    names: list[tuple[int, str]] = []
    # collecting[rel] — identifiers still accepted at this nesting level;
    # a ``:`` disables the current level (what follows is a type, not binders).
    collecting: dict[int, bool] = {0: True}
    j = index + 1
    # ``∃!`` — the ``!`` is sugar on the quantifier, not a token of the binders.
    if tokens[index][1] == "∃" and j < len(tokens) and tokens[j][1] == "!":
        j += 1
    while j < len(tokens):
        kind, text, start = tokens[j]
        rel = depths[j] - base
        if rel < 0:
            return names
        if rel == 0:
            if text == ",":
                return names
            if text == "↦":
                return names
            if text == "=":
                if j + 1 < len(tokens) and tokens[j + 1][1] == ">":
                    return names
                # A lone ``=`` inside binders is sugar on some operand;
                # what follows are references, not new binders.
                collecting[0] = False
                j += 1
                continue
            if text == ":":
                # ``forall n : Nat, ...`` — what follows is the type, not binders.
                collecting[0] = False
                j += 1
                continue
            if kind == "id" and collecting.get(0, False):
                names.append((start, text))
                j += 1
                continue
            if not is_fun and text in _SUGAR_OPS:
                collecting[0] = False
                j += 1
                continue
            if text in _OPENERS:
                collecting[len(collecting)] = True
                j += 1
                continue
            if text in _CLOSERS:
                collecting.pop(max(collecting), None)
                j += 1
                continue
            j += 1
            continue
        # Nested level: identifiers count only before that level's ``:``
        # (the annotated-binder form ``∀ (x : ℝ), ...``).
        if text == ":":
            collecting[rel] = False
        elif kind == "id" and collecting.get(rel, False):
            names.append((start, text))
        elif text in _OPENERS:
            collecting[len(collecting)] = True
        elif text in _CLOSERS:
            collecting.pop(max(collecting), None)
        j += 1
    return names


def alpha_normalize(head: str) -> str:
    """Rename bound variables in a declaration head to ``v0, v1, ...``.

    Two heads differing only in the names of binders — ``(a b : ℝ) (h₀ : …)``
    versus ``(x y : ℝ) (h1 : …)``, or ``forall n, p n`` versus ``forall k, p
    k`` — normalize to the same string, in the order of first appearance.
    Names that are not bound (types, globals, numeric literals, relation
    symbols) are kept verbatim, so restatements that change the mathematics
    never collide.

    Conservative by construction: shapes the scanner does not confidently
    understand are returned unchanged, and false merges under renaming
    remain safe because the kernel re-verifies every reuse.
    """
    tokens = _tokenize(head)
    depths = _token_depths(tokens)

    group_binders = _top_level_binder_groups(tokens, depths)
    if group_binders is None:
        return head

    binders: list[tuple[int, str]] = []
    binders.extend(group_binders)
    for index, (kind, text, _start) in enumerate(tokens):
        trigger = (kind == "id" and text in _QUANT_IDS) or (
            kind == "sym" and text in _QUANT_SYMS
        )
        if trigger:
            binders.extend(_quantifier_binders(tokens, depths, index))

    mapping: dict[str, str] = {}
    for _position, name in sorted(binders, key=lambda item: item[0]):
        if name not in mapping:
            mapping[name] = f"v{len(mapping)}"
    if not mapping:
        return head

    out: list[str] = []
    last = 0
    for match in _TOKEN_RE.finditer(head):
        text = match.group(0)
        if _ID_START_RE.match(text) and text in mapping:
            out.append(head[last : match.start()])
            out.append(mapping[text])
            last = match.end()
    out.append(head[last:])
    return "".join(out)


def strip_code_fences(text: str) -> str:
    """Remove markdown code-fence lines, keeping the fenced content."""
    return _FENCE_LINE_RE.sub("", text).strip()


def clean_completion(text: str) -> str:
    """Post-process one raw prover completion exactly like the official pipeline.

    Everything after a closing ````` ` ```` fence is commentary, not proof.
    Leading whitespace is PRESERVED: the completion continues a declaration
    ending in ``:= by``, and its leading newline/indentation is what keeps
    ``by`` and the first tactic separate tokens. Mirrors
    ``experiments.benchmarks.formalmath.clean_completion``.
    """
    return _FENCE_LINE_RE.sub("", text.split("```")[0])


def declaration_name(text: str) -> str | None:
    """The declared name of a ``theorem``/``lemma`` block, or None."""
    return _match_declaration(text).group(1) if _match_declaration(text) else None


def _match_declaration(text: str) -> re.Match | None:
    """Match a declaration header at the top of ``text`` (BOM-tolerant)."""
    return _DECL_RE.match(text.lstrip().lstrip("﻿"))


def rename_declaration(text: str, new_name: str) -> str | None:
    """Rewrite a declaration's name to ``new_name``; None when not a declaration.

    Used to give model-proposed auxiliary lemmas canonical names so they can
    never collide with each other or with the root theorem (a duplicate
    declaration name would fail elaboration for a reason unrelated to the
    lemma's content).
    """
    match = _match_declaration(text)
    if match is None:
        return None
    offset = len(text) - len(text.lstrip().lstrip("﻿"))
    start = offset + match.start(1)
    end = offset + match.end(1)
    return text[:start] + new_name + text[end:]


def sanitize_name(name: str) -> str:
    """Reduce an identifier to Lean-safe ASCII constituent characters."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = "_" + cleaned
    return cleaned


def is_complete_declaration(text: str) -> bool:
    """True when ``text`` looks like a complete ``:= by``-style declaration.

    A usable node needs all three parts: the keyword header, a signature
    ending in ``:= by``, and a non-empty tactic body. Candidates failing this
    cheap check are rejected before any kernel time is spent on them; the
    kernel remains the real judge (a syntactically plausible but meaningless
    body still has to elaborate).
    """
    if _DECL_RE.match(text.lstrip()) is None:
        return False
    body = body_after_by(text)
    return bool(body) and "sorry" not in body.split()


def body_after_by(text: str) -> str:
    """The tactic body: whatever follows the last ``:= by`` marker."""
    marker = ":= by"
    index = text.rfind(marker)
    if index == -1:
        return ""
    return text[index + len(marker):].strip()


def _strip_leading_prose(text: str) -> str:
    """Drop docstrings/attributes/line comments preceding a declaration."""
    stripped = text
    changed = True
    while changed:
        changed = False
        for pattern in _LEADING_PROSE_RES:
            match = pattern.match(stripped)
            if match is not None:
                stripped = stripped[match.end():]
                changed = True
    return stripped

def signature_key(text: str) -> str | None:
    """A name-independent identity for a declaration's proposition.

    Strips the declared name (FormalMATH statements embed unique names, and
    model-proposed lemmas get renamed) plus the proof body, α-normalizes
    bound variables, then collapses whitespace. Two declarations with the
    same key state the same proposition up to renaming of binders, which is
    what cross-task lemma reuse keys on. A leading docstring or attribute
    block is skipped and excluded from the key: miniF2F statements carry
    documentation prose, which is not part of the proposition. Returns None
    when the text is not recognizable as a proposition declaration.

    The α-normalization is the fix for the v19 H4 null (one reuse in 244
    theorems): sources restate the same mathematics with different binder
    and hypothesis names (`(a b : ℝ) (h₀ : …)` vs `(x y : ℝ) (h1 : …)`),
    and name-retaining keys never collide across sources. False merges
    under renaming are possible in principle; every reuse is re-checked by
    the kernel, so the cost of a wrong collision is kernel time, never
    soundness (Section 41).
    """
    probe = _strip_leading_prose(text)
    match = _DECL_RE.search(probe)
    if match is None:
        return None
    split = _BODY_SPLIT_RE.search(probe, match.end())
    head = probe[: split.start()] if split else probe
    head = head[: match.start(1)] + head[match.end(1):]
    return " ".join(alpha_normalize(head).split())


def join_declarations(parts: list[str]) -> str:
    """Concatenate declarations into one kernel command block.

    The REPL accepts multi-declaration commands, so a parent checked against
    ``[child proofs..., parent attempt]`` is one elaboration: the kernel
    validates both the children and every reference the parent makes to them.
    """
    return "\n\n".join(part.strip() for part in parts if part and part.strip())
