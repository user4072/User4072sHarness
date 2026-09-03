"""Tests for Lean declaration text helpers (no kernel, no network)."""

from __future__ import annotations

import pytest

from ach.proving.syntax import (
    body_after_by,
    declaration_name,
    is_complete_declaration,
    join_declarations,
    rename_declaration,
    sanitize_name,
    signature_key,
    strip_code_fences,
)

DECL = "theorem foo : forall n : Nat, n + 0 = n := by\n  exact Nat.add_zero"
LEMMA = "lemma bar.help : 1 = 1 := by rfl"


def test_declaration_name():
    assert declaration_name(DECL) == "foo"
    assert declaration_name(LEMMA) == "bar.help"
    assert declaration_name("def x := 1") is None
    assert declaration_name("not a declaration") is None


def test_rename_declaration():
    renamed = rename_declaration(DECL, "aux_1")
    assert renamed is not None
    assert renamed.startswith("theorem aux_1 :")
    assert "exact Nat.add_zero" in renamed
    # The original text is untouched.
    assert declaration_name(DECL) == "foo"
    assert rename_declaration("def x := 1", "y") is None


def test_rename_declaration_preserves_leading_whitespace():
    renamed = rename_declaration("\n\n" + LEMMA, "z")
    assert renamed.startswith("\n\nlemma z :")


def test_sanitize_name():
    assert sanitize_name("My.Theorem-2") == "My_Theorem_2"
    assert sanitize_name("9lives")[0] == "_"
    assert sanitize_name("") == "_"


def test_is_complete_declaration():
    assert is_complete_declaration(DECL)
    assert not is_complete_declaration("theorem foo : P := by")
    assert not is_complete_declaration("theorem foo : P := by\n  sorry")
    assert not is_complete_declaration(LEMMA.replace(":= by rfl", ""))
    assert not is_complete_declaration("just some text")


def test_body_after_by():
    assert body_after_by(DECL) == "exact Nat.add_zero"
    assert body_after_by("theorem t : P := by\n  exact h\n  exact g") == (
        "exact h\n  exact g"
    )
    assert body_after_by("theorem t : P") == ""


def test_signature_key_ignores_name_and_body():
    a = signature_key(DECL)
    b = signature_key(
        "theorem completely_other_name : forall n : Nat, n + 0 = n := by sorry"
    )
    assert a == b
    assert a is not None and "foo" not in a
    assert signature_key("garbage") is None

def test_signature_key_skips_leading_docstring():
    # miniF2F statements arrive documented; the prose is not the proposition.
    documented = (
        "/-- The volume of a cone is V = (1/3)Bh. -/\n"
        "theorem a_name (h : P) : Q := by\n  exact h"
    )
    bare = "theorem other_name (h : P) : Q := by\n  some other proof"
    assert signature_key(documented) == signature_key(bare)
    assert "cone" not in signature_key(documented)

def test_signature_key_docstring_is_not_identity():
    a = "/-- one prose -/\ntheorem t1 : Q := by\n  x"
    b = "/-- entirely different prose -/\ntheorem t2 : Q := by\n  y"
    assert signature_key(a) == signature_key(b)

def test_signature_key_skips_attributes_and_line_comments():
    attr = "@[simp]\ntheorem t1 : Q := by\n  x"
    comment = "-- note\ntheorem t2 : Q := by\n  y"
    bare = "theorem t9 : Q := by\n  z"
    assert signature_key(attr) == signature_key(bare)
    assert signature_key(comment) == signature_key(bare)


def test_strip_code_fences():
    fenced = "```lean4\ntheorem t : P := by rfl\n```"
    assert strip_code_fences(fenced) == "theorem t : P := by rfl"


def test_join_declarations():
    joined = join_declarations(["theorem a : P := by ha", "", "  theorem b : Q := by hb"])
    assert joined == "theorem a : P := by ha\n\ntheorem b : Q := by hb"
    assert join_declarations([]) == ""
    assert join_declarations(["", "   "]) == ""


@pytest.mark.parametrize(
    "text", ["theorem t : P := by sorry", "theorem t : P := by\n  sorry"]
)
def test_sorry_body_rejected(text):
    assert not is_complete_declaration(text)
