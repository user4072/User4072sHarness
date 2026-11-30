"""Binder context for decomposition children (the strict-lift mechanism).

The near-miss audit behind the composition analysis found the silent
interface break: with Lean's ``autoImplicit`` on, a proposed child that
mentions a parent variable without binding it still compiles --- as a
fresh implicitly quantified lemma that says nothing about the goal it
was meant to help (33 of 53 proved children on the composition
near-misses were disconnected this way).  This module moves the offline
repair into the live harness:

* :data:`AUTO_IMPLICIT_OFF` --- the per-check strict prefix.  ``set_option
  ... in`` scopes the option to exactly the next command, so a strict
  check cannot leak into the shared REPL session;
* :func:`lift_child` --- close a child over its parent's binders, replay
  the child's proof after the matching ``intro``, and return the
  kernel-checkable lifted declaration (47 of the 53 audited children
  lift cleanly this way, at zero model cost);
* :func:`conclusion_symbols` / :func:`shares_symbols` --- the audited
  relevance rule: a child is relevant when its *conclusion* mentions at
  least one identifier of the parent's conclusion.  Composition against
  irrelevant children was measured at 0 conversions, so the harness can
  refuse to pay for it.
"""

from __future__ import annotations

import re

#: Scope ``autoImplicit false`` to exactly the next command.  A child
#: checked under this prefix cannot silently quantify over fresh names:
#: mentioning the parent's variables without binding them becomes a
#: kernel error instead of a disconnected success.
AUTO_IMPLICIT_OFF = "set_option autoImplicit false in"

_BINDER_GROUP = re.compile(r"[({\[]([^{}()\[\]]*)[)}\]]")
_NAME_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_']*")
_IDENT = re.compile(r"[A-Za-z_\u0370-\u03ff][\w'\u0370-\u03ff]*")
_DECL_HEAD = re.compile(r"(?m)^[ \t]*(?:theorem|lemma|example)\b")


def split_head(stmt: str) -> tuple[str, str, str] | None:
    """(name, binder_text, proposition) of ``theorem name <binders> : prop``.

    ``stmt`` may carry a docstring before the declaration; the last
    declaration keyword wins.  Returns ``None`` when the shape does not
    parse (no ``:= by``, no top-level colon, empty proposition).
    """
    idx = stmt.find(":= by")
    if idx == -1:
        return None
    head = stmt[:idx].strip()
    starts = list(_DECL_HEAD.finditer(head))
    if not starts:
        return None
    head = head[starts[-1].start():].strip()
    m = re.match(r"^(?:theorem|lemma|example)\s+([A-Za-z0-9_'.]+)?", head)
    if not m:
        return None
    name = m.group(1) or "thm"
    rest = head[m.end():].strip()
    depth = 0
    cut = -1
    for i, ch in enumerate(rest):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == ":" and depth == 0:
            # The first top-level colon separates name from type; further
            # ones (``∀ a b : ℕ, ...``) belong to the type.
            cut = i
            break
    if cut == -1:
        return None
    binders = rest[:cut].strip()
    prop = rest[cut + 1:].strip()
    if not prop:
        return None
    return name, binders, prop


def binder_groups(binders: str) -> list[tuple[str, str]]:
    """Top-level ``(...)`` / ``{...}`` / ``[...]`` groups, nest-aware."""
    groups: list[tuple[str, str]] = []
    i, n = 0, len(binders)
    while i < n:
        ch = binders[i]
        if ch in "({[":
            depth, j = 0, i
            while j < n:
                if binders[j] in "({[":
                    depth += 1
                elif binders[j] in ")}]":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            groups.append((ch, binders[i + 1:j]))
            i = j + 1
        else:
            i += 1
    return groups


def binder_names(binders: str) -> list[str]:
    """Names a sequence of binder groups introduces, in order.

    ``(x y : ℝ) {α : Type} [inst : Foo] (h : P)`` -> ``[x, y, α, inst, h]``.
    Anonymous ``_`` binders are kept as ``_`` (``intro _`` is legal).
    """
    names: list[str] = []
    for _kind, inner in binder_groups(binders):
        if ":" not in inner:
            continue  # typeclass bracket without a name, e.g. [Group G]
        left = inner.split(":", 1)[0]
        for part in re.split(r"[\s,]+", left.strip()):
            if _IDENT.fullmatch(part):
                names.append(part)
    return names


def reindent(proof: str, pad: str = "  ") -> str:
    """Re-indent a dedented tactic body to ``pad`` relative depth."""
    lines = [line for line in proof.splitlines() if line.strip()]
    if not lines:
        return ""
    base = min(len(line) - len(line.lstrip()) for line in lines)
    return "\n".join(pad + line[base:] for line in lines)


def lift_child(
    parent_stmt: str, child_stmt: str, child_id: str
) -> str | None:
    """Close ``child_stmt`` over ``parent_stmt``'s binders.

    Returns the lifted declaration text (name derived from ``child_id``)
    with the child's proof replayed after the parent-binder ``intro``, or
    ``None`` when either head does not parse.  The lifted proposition is
    ``∀ <parent binders>, <child binders>, <child proposition>`` --- the
    mechanically repaired, connection-preserving form of the child.  The
    kernel, not this function, decides whether the replay survives.
    """
    parts = split_head(child_stmt)
    if parts is None:
        return None
    _cname, cbinders, cprop = parts
    parent = split_head(parent_stmt)
    if parent is None:
        return None
    rbinders = parent[1]
    body = child_stmt[child_stmt.find(":= by") + len(":= by"):]
    cnames = set(binder_names(cbinders))
    lead = f"∀ {rbinders}, " if rbinders and ":" in rbinders else ""
    cquant = f"∀ {cbinders}, " if cbinders and ":" in cbinders else ""
    sig = f"{lead}{cquant}{cprop}"
    intro = " ".join(
        n for n in binder_names(rbinders) if n not in cnames
    )
    intro_line = f"  intro {intro}\n" if intro.strip() else ""
    name = child_id.replace(".", "_")
    # The proof must sit at the same column as the intro line: a deeper
    # tactic would parse as a continuation of the preceding ``intro``.
    return f"theorem {name} : {sig} := by\n{intro_line}{reindent(body, '  ')}"


def conclusion(stmt: str) -> str:
    """Text after the last top-level ':' that precedes ':=' or end."""
    body = stmt.split(":=", 1)[0]
    if ":" not in body:
        return body
    return body.rsplit(":", 1)[1]


def _symbols(text: str) -> set[str]:
    return set(_NAME_TOKEN.findall(text))


def conclusion_symbols(stmt: str) -> set[str]:
    """Identifiers of ``stmt``'s conclusion (the audited relevance basis)."""
    return _symbols(conclusion(stmt)) - {"theorem", "lemma"}


def shares_symbols(child_stmt: str, parent_stmt: str) -> bool:
    """True when the child's conclusion mentions a parent-conclusion symbol.

    This is the audited rule from the composition near-miss analysis:
    composition against children with an empty intersection converted
    zero of the audited roots, so the harness treats it as refused spend.
    When either conclusion carries no identifier at all the rule is
    undecidable and the pair is allowed (real benchmark conclusions always
    carry identifiers; synthetic numeric ones cannot be judged).
    """
    child = conclusion_symbols(child_stmt)
    parent = conclusion_symbols(parent_stmt)
    if not child or not parent:
        return True
    return bool(child & parent)
