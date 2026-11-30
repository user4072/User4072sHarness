"""Binder-context helpers: strict child checks, mechanical lifts, relevance."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ach.inference.lean_repl import LeanReplVerifier
from ach.proving.binders import (
    AUTO_IMPLICIT_OFF,
    binder_names,
    conclusion_symbols,
    lift_child,
    shares_symbols,
    split_head,
)

PARENT = (
    "theorem lift_probe (w : Nat) (hw : 0 < w) : w + 0 = w := by"
)
CHILD = "theorem lift_probe_aux : w = w := by\n  rfl"


def test_split_head_extracts_binders_and_proposition():
    stmt = (
        "/-- docstring -/\n"
        "theorem amc12b_2021_p3 (x : ℝ) (h₀ : 2 + 1 = 3) : x = 3 / 4 := by"
    )
    name, binders, prop = split_head(stmt)
    assert name == "amc12b_2021_p3"
    assert binders == "(x : ℝ) (h₀ : 2 + 1 = 3)"
    assert prop == "x = 3 / 4"


def test_split_head_rejects_unparsable_shapes():
    assert split_head("theorem no_body : P") is None
    assert split_head("just prose := by") is None
    assert split_head("theorem thm (x : ℕ) : := by rfl") is None


def test_binder_names_reads_groups_in_order():
    assert binder_names("(x y : ℝ) {α : Type} [inst : Foo] (h : P)") == [
        "x", "y", "α", "inst", "h",
    ]
    assert binder_names("[Group G]") == []  # unnamed typeclass bracket
    assert binder_names("") == []


def test_lift_child_closes_the_child_over_parent_binders():
    lifted = lift_child(PARENT, CHILD, "root.c1")
    assert lifted is not None
    assert lifted.startswith("theorem root_c1 : ∀ (w : Nat) (hw : 0 < w), w = w")
    assert "intro w hw" in lifted
    assert "rfl" in lifted


def test_lift_child_does_not_reintro_shadowed_names():
    child = "theorem lift_probe_aux (hw : 0 < w) : w = w := by\n  rfl"
    lifted = lift_child(PARENT, child, "root.c1")
    assert lifted is not None
    # `hw` is introduced by the child itself; only `w` is newly bound here.
    assert "intro w" in lifted
    assert "intro w hw" not in lifted


def test_lift_child_rejects_unparsable_inputs():
    assert lift_child(PARENT, "prose := by", "root.c1") is None
    assert lift_child("prose := by", CHILD, "root.c1") is None


def test_conclusion_symbols_strips_decl_keywords():
    syms = conclusion_symbols("theorem t (f : ℕ) : f + q = 0 := by")
    assert syms == {"f", "q"}


def test_shares_symbols_is_the_audited_relevance_rule():
    root = "theorem imo : w + z = 60 := by"
    # a lemma about Real.sqrt says nothing about a w/z conclusion
    disconnected = "theorem aux : 0 ≤ Real.sqrt 31 := by\n  norm_num"
    assert not shares_symbols(disconnected, root)
    # a lemma about the goal's own variable is relevant
    connected = "theorem aux : w ^ 2 = 4 := by\n  norm_num"
    assert shares_symbols(connected, root)
    # identifier-free conclusions cannot be judged: allow
    assert shares_symbols("theorem aux : 1 = 1 := by rfl", root)


# -- real REPL integration (skipped unless the binary has been built) ------


def _real_repl_available() -> bool:
    root = Path(__file__).resolve().parents[1]
    bin_name = "repl.exe" if os.name == "nt" else "repl"
    return (root / "lean_env" / "repl" / ".lake" / "build" / "bin" / bin_name).exists()


@pytest.mark.skipif(not _real_repl_available(), reason="REPL not built")
def test_real_repl_strict_check_and_lift():
    """The audited failure and its repair, against the real kernel.

    Under the REPL's default options the disconnected child compiles
    (the autoImplicit bug); scoped strictly it is a kernel error; the
    mechanical lift reconnects it and the kernel accepts the replay.
    """
    root = Path(__file__).resolve().parents[1]
    repl_dir = root / "lean_env" / "repl"
    with LeanReplVerifier(str(repl_dir), check_timeout=120.0) as verifier:
        verifier.load_context("")
        # The bug, live: a child naming an unbound variable compiles.
        loose = verifier.check(CHILD)
        assert loose.verified
        # Scoped strictly, the same text is a kernel error.
        strict = verifier.check(f"{AUTO_IMPLICIT_OFF}\n{CHILD}")
        assert not strict.verified
        assert strict.errors
        # The lift closes the child over the parent's binders; kernel-accepted.
        lifted = lift_child(PARENT, CHILD, "root.c1")
        assert lifted is not None
        repaired = verifier.check(f"{AUTO_IMPLICIT_OFF}\n{lifted}")
        assert repaired.verified
        assert not repaired.sorries
