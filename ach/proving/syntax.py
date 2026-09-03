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
_BODY_SPLIT_RE = re.compile(r":=")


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
    model-proposed lemmas get renamed) plus the proof body, then collapses
    whitespace. Two declarations with the same key state the same proposition,
    which is what cross-task lemma reuse keys on. A leading docstring or
    attribute block is skipped and excluded from the key: miniF2F statements
    carry documentation prose, which is not part of the proposition. Returns
    None when the text is not recognizable as a proposition declaration.
    """
    probe = _strip_leading_prose(text)
    match = _DECL_RE.search(probe)
    if match is None:
        return None
    split = _BODY_SPLIT_RE.search(probe, match.end())
    head = probe[: split.start()] if split else probe
    head = head[: match.start(1)] + head[match.end(1):]
    return " ".join(head.split())


def join_declarations(parts: list[str]) -> str:
    """Concatenate declarations into one kernel command block.

    The REPL accepts multi-declaration commands, so a parent checked against
    ``[child proofs..., parent attempt]`` is one elaboration: the kernel
    validates both the children and every reference the parent makes to them.
    """
    return "\n\n".join(part.strip() for part in parts if part and part.strip())
