"""Cross-theorem lemma retrieval + replay pairing (v17 machinery)."""

from __future__ import annotations

from ach.proving.library import LemmaLibrary
from tests.test_proof_harness import (
    CTX,
    STMT,
    RouterEngine,
    ScriptedVerifier,
    _harness,
)

OTHER = "theorem other_thm : P n := by"
NEAR = "theorem near_thm : Q := by"


def _library_with(tmp_path, statement: str) -> LemmaLibrary:
    lib = LemmaLibrary(tmp_path / "lib.json")
    lib.add(CTX, statement, statement + "\n  exact GOODMARK", source_task="t0")
    return lib


def test_candidates_ranks_by_similarity_and_skips_exact(tmp_path):
    lib = LemmaLibrary(tmp_path / "lib.json")
    near = "theorem near_thm : forall n : Nat, n + 0 = n := by"
    other = "theorem other_thm : forall m : Nat, m * 1 = m := by"
    lib.add(CTX, near, near + "\n  exact x")
    lib.add(CTX, other, other + "\n  exact x")
    got = [e["statement"] for e in lib.candidates(CTX, near, limit=2)]
    # The queried proposition itself is never its own candidate.
    assert all("near_thm" not in s for s in got)
    # The related proposition is retrieved as a premise candidate.
    assert got == ["theorem other_thm : forall m : Nat, m * 1 = m := by"]


def test_candidates_respects_context_and_limit(tmp_path):
    lib = LemmaLibrary(tmp_path / "lib.json")
    lib.add("import A\n\n", OTHER, OTHER + "\n  exact x")
    assert lib.candidates(CTX, STMT) == []
    lib.add(CTX, OTHER, OTHER + "\n  exact x")
    assert lib.candidates(CTX, STMT, limit=0) == []


def test_harness_offers_library_entry_as_premise_and_counts_hit(tmp_path):
    lib = _library_with(tmp_path, OTHER)
    engine = RouterEngine([], ["\n  exact GOODMARK"])
    verifier = ScriptedVerifier(lambda code: "GOODMARK" in code)
    record = _harness(
        engine, verifier, k_direct=1, node_samples=2,
        library=lib, library_similarity=0.05,
    ).solve(context=CTX, statement=STMT, theorem_name="main_thm")
    # The stored block was retrieved as an extra premise and the proof passed.
    assert record["library_hits"] >= 1


def test_library_similarity_threshold_actually_filters(tmp_path):
    # The harness passes its threshold into ``candidates``: a value above
    # the true similarity must silence the entry, a low one must offer it.
    # (Before the pass-through the value was ignored — any positive
    # similarity qualified whenever the flag was nonzero.)
    from ach.proving.dag import ProofDAG, ProofNode

    lib = LemmaLibrary(tmp_path / "lib.json")
    near = "theorem near_thm : forall n : Nat, n + 0 = n := by"
    lib.add(CTX, near, near + "\n  exact NEARPROOF", source_task="t0")
    harness = _harness(
        RouterEngine([], []), ScriptedVerifier(lambda _: False), library=lib
    )
    dag = ProofDAG()
    target = dag.add(
        ProofNode(id="root", statement="theorem goal : forall m : Nat, m * 1 = m := by")
    )
    # alpha-keys Jaccard-sim at ~0.56: a 0.9 threshold filters it out...
    harness.library_similarity = 0.9
    assert harness._select_extras(dag, target, CTX) == ([], 0)
    # ...a 0.05 threshold offers the stored block.
    harness.library_similarity = 0.05
    extras, hits = harness._select_extras(dag, target, CTX)
    assert hits == 1
    assert extras == [near + "\n  exact NEARPROOF"]


def test_replay_reproduces_stream_without_engine_calls(tmp_path):
    verifier = ScriptedVerifier(lambda code: "GOODMARK" in code)

    def make():
        return _harness(
            RouterEngine([], ["bad", "\n  exact GOODMARK"]),
            verifier, k_direct=2,
        )

    live = make().solve(context=CTX, statement=STMT)
    stream = [False] * live["direct"]["n_samples"]
    if live["direct"]["first_success"] is not None:
        first = live["direct"]["first_success"]
        stream = [False] * first + [True]
    engine = RouterEngine([], [])
    replayed = _harness(
        engine, verifier, k_direct=2,
    ).solve(
        context=CTX, statement=STMT,
        replay_direct=stream,
        replay_proof_text="\n  exact GOODMARK",
    )
    assert replayed["outcomes"] == live["outcomes"]
    assert engine.calls == []          # no generation happened
    assert replayed["samples"] == 2    # budget still charged exactly
    assert replayed["budget_spent"] == 2.0
