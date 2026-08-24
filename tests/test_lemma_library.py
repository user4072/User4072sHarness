"""Tests for the verified-lemma library."""

from __future__ import annotations

from ach.proving.library import LemmaLibrary

CTX = "import Mathlib\n\n"
STMT_A = "theorem foo : forall n : Nat, n + 0 = n := by"
STMT_B = "theorem other_name : forall n : Nat, n + 0 = n := by"


def test_add_lookup_roundtrip(tmp_path):
    library = LemmaLibrary(tmp_path / "lib.json")
    key = library.add(CTX, STMT_A, "theorem foo ... := by rfl", source_task="t1")
    assert key is not None
    entry = library.lookup(CTX, STMT_A)
    assert entry is not None and entry["proof_text"].endswith("rfl")
    # A differently-named restatement of the same proposition hits the entry.
    assert library.lookup(CTX, STMT_B) is not None


def test_persistence(tmp_path):
    path = tmp_path / "lib.json"
    library = LemmaLibrary(path)
    library.add(CTX, STMT_A, "P")
    library.save()
    revived = LemmaLibrary(path)
    assert revived.lookup(CTX, STMT_A) is not None


def test_record_use_and_prune(tmp_path):
    library = LemmaLibrary(tmp_path / "lib.json")
    key = library.add(CTX, STMT_A, "P")
    for _ in range(3):
        library.record_use(key, False)
    assert library.prune(min_uses=3, min_success_rate=0.5) == [key]
    assert library.lookup(CTX, STMT_A) is None


def test_disabled_library():
    library = LemmaLibrary(None)
    assert library.add(CTX, STMT_A, "P") is not None
    library.save()  # no-op without a path
