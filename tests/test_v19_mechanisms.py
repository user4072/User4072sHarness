"""v19 mechanisms: node-level skill reuse and verifier-error feedback."""

from __future__ import annotations

import json

from ach.proving.harness import PROMPT_PREFIX, feedback_digest
from tests.test_proof_harness import (
    CTX,
    L1,
    STMT,
    PLAN_REPLY,
    PLANNER_MARKER,
    RouterEngine,
    ScriptedVerifier,
    _harness,
)

# Same proposition as L1 ("forall n : Nat, n + 0 = n") under a different
# theorem name — signature_key strips the name, so this is a library match
# for a planner-proposed child whose statement is L1.
L1_CLONE = "theorem from_earlier_task : forall n : Nat, n + 0 = n := by"
L1_PROOF = L1_CLONE + "\n  exact GOODMARK"


def _seeded_library(tmp_path):
    from ach.proving.library import LemmaLibrary

    lib = LemmaLibrary(tmp_path / "lib.json")
    lib.add(CTX, L1_CLONE, L1_PROOF, source_task="t_earlier")
    return lib


def _nodes(record: dict) -> dict[str, dict]:
    return {n["id"]: n for n in record["dag"]["nodes"]}


# -- mechanism A: node-level skill reuse -------------------------------------


def test_node_skill_reuse_proves_child_without_sampling(tmp_path):
    lib = _seeded_library(tmp_path)
    # Flat stream fails; the planner proposes L1 (library match for c1) and
    # L2 (no match); c2 and the root assembly still sample normally.
    engine = RouterEngine(
        [PLAN_REPLY],
        ["bad", "bad2", "\n  exact GOODMARK", "\n  exact GOODMARK"],
    )
    verifier = ScriptedVerifier(lambda code: "GOODMARK" in code)
    record = _harness(
        engine, verifier, k_direct=2, node_samples=2, library=lib
    ).solve(context=CTX, statement=STMT, theorem_name="main_thm")
    assert record["outcomes"]["D"] is True
    nodes = _nodes(record)
    c1 = nodes["root.c1"]
    # c1's proposition matched the stored lemma: PROVED with zero samples.
    assert c1["status"] == "PROVED"
    assert c1["samples_spent"] == 0
    assert record["skill_reuses"] == 1
    assert record["skill_sources"] == [
        {"node": "root.c1", "source_task": "t_earlier"}
    ]
    # Reuse is charged (skill_cost), recorded, and re-verified by the kernel.
    assert record["budget_spent"] > 4.0  # 2 flat + plan + samples + skill
    key = lib.key_for(CTX, L1_CLONE)
    assert lib.entries[key]["uses"] == 1
    assert lib.entries[key]["successes"] == 1
    # The stored proof itself was the kernel input for the reuse check.
    assert L1_PROOF in verifier.checked
    # Mid-path skill is a tier-0 transition on the walked organization.
    assert "skill" in record["states"]["path"]


def test_stale_node_entry_is_removed_and_node_samples(tmp_path):
    lib = _seeded_library(tmp_path)
    # The stored proof no longer verifies (no GOODMARK anywhere passes).
    verifier = ScriptedVerifier(lambda code: False)
    engine = RouterEngine(
        [PLAN_REPLY],
        ["b", "b2", "c1_bad", "c2_bad", "root_bad"],
    )
    record = _harness(
        engine, verifier, k_direct=2, node_samples=2, library=lib
    ).solve(context=CTX, statement=STMT, theorem_name="main_thm")
    assert record["skill_reuses"] == 0
    assert record["skill_sources"] == []
    # Dead entry dropped on first contact; the node fell back to sampling.
    assert lib.lookup(CTX, L1_CLONE) is None
    nodes = _nodes(record)
    assert nodes["root.c1"]["samples_spent"] == 2
    # The failed reuse was still charged its lookup + re-verification cost.
    assert record["budget_spent"] > 5.0


def test_no_library_match_leaves_sampling_unchanged(tmp_path):
    from ach.proving.library import LemmaLibrary

    lib = LemmaLibrary(tmp_path / "lib.json")  # empty: never matches
    engine = RouterEngine(
        [PLAN_REPLY],
        ["b", "b2", "\n  exact GOODMARK", "\n  exact GOODMARK",
         "\n  exact GOODMARK"],
    )
    verifier = ScriptedVerifier(lambda code: "GOODMARK" in code)
    record = _harness(
        engine, verifier, k_direct=2, node_samples=2, library=lib
    ).solve(context=CTX, statement=STMT, theorem_name="main_thm")
    assert record["outcomes"]["D"] is True
    assert record["skill_reuses"] == 0
    nodes = _nodes(record)
    assert nodes["root.c1"]["samples_spent"] == 1  # sampled normally
    assert len(lib.entries) >= 1  # proved children were consolidated


def test_node_skill_off_with_library_none(tmp_path):
    # Library disabled entirely (the v19-nolib ablation): children sample.
    engine = RouterEngine(
        [PLAN_REPLY],
        ["b", "b2", "\n  exact GOODMARK", "\n  exact GOODMARK",
         "\n  exact GOODMARK"],
    )
    verifier = ScriptedVerifier(lambda code: "GOODMARK" in code)
    record = _harness(
        engine, verifier, k_direct=2, node_samples=2, library=None
    ).solve(context=CTX, statement=STMT, theorem_name="main_thm")
    assert record["outcomes"]["D"] is True
    assert record["skill_reuses"] == 0
    nodes = _nodes(record)
    assert nodes["root.c1"]["samples_spent"] == 1


# -- mechanism B: verifier-error feedback -------------------------------------


def test_digest_capped_and_normalized():
    text = "tactic 'omega' failed\n" + "noise " * 100
    digest = feedback_digest([text] * 5)
    assert digest.startswith("/- kernel rejected earlier attempts")
    assert digest.count("error:") == 3  # capped at the last 3
    assert "failed\nnoise" not in digest  # newlines collapsed to spaces
    for line in digest.splitlines():
        assert len(line) <= 200 + len("  error: ")
    assert digest.rstrip().endswith("-/")
    assert feedback_digest([]) == ""


def test_feedback_appears_from_second_node_sample_only():
    # Flat stream fails (2 samples, no feedback ever); then c1 fails both
    # node samples. Prompts are identified by content, not call order.
    engine = RouterEngine(
        [PLAN_REPLY], ["b", "b2", "c1_s1", "c1_s2", "c2_s", "c2_s2"]
    )
    verifier = ScriptedVerifier(lambda code: False)
    record = _harness(
        engine, verifier, k_direct=2, node_samples=2, error_feedback=True
    ).solve(context=CTX, statement=STMT, theorem_name="main_thm")
    direct = [p for p in engine.calls if p == PROMPT_PREFIX + CTX + STMT]
    planner = [p for p in engine.calls if PLANNER_MARKER in p]
    c1 = [
        p for p in engine.calls
        if p.startswith(PROMPT_PREFIX) and "theorem main_thm_aux1 :" in p
    ]
    c2 = [
        p for p in engine.calls
        if p.startswith(PROMPT_PREFIX) and "main_thm_aux2 :" in p
    ]
    assert len(direct) == 2 and len(planner) == 1
    # The direct phase (arms A/B/C) and the planner never see the digest.
    for prompt in direct + planner:
        assert "kernel rejected" not in prompt
    # First sample of each node is clean; the second carries the digest.
    assert len(c1) == 2
    assert "kernel rejected" not in c1[0]
    assert "kernel rejected" in c1[1]
    assert len(c2) == 2
    assert "kernel rejected" not in c2[0]
    assert "kernel rejected" in c2[1]
    # The checked code never contains the note — verification untouched.
    for code in verifier.checked:
        assert "kernel rejected" not in code
    assert record["feedback_uses"] == 2  # one digested prompt per node


def test_feedback_accumulates_across_reopened_pass():
    # c1 fails 2 samples, replans (depth budget 2), reopens, and samples
    # again: those are c1's 3rd+ samples, so they carry the digest of the
    # earlier rejections — the accumulation is per node, not per call.
    # The grandchild must be strictly smaller than its parent (H6 admission):
    # ``n = n`` shrinks ``n + 0 = n``.
    fresh = "theorem nested_helper : forall n : Nat, n = n := by\n  rfl"
    second = '{"lemmas": %s}' % json.dumps([fresh])
    engine = RouterEngine(
        [PLAN_REPLY, second],
        ["x", "x",           # flat stream fails
         "c1_s1", "c1_s2",   # c1 first pass: both fail
         "g_s",              # grandchild proves
         "c1_s3", "c1_s4",   # c1 reopen: digested prompts
         "c2_s", "c2_s2"],   # c2
    )
    verifier = ScriptedVerifier(lambda code: code.endswith("g_s"))
    record = _harness(
        engine, verifier, k_direct=2, node_samples=2, max_depth=2,
        error_feedback=True,
    ).solve(context=CTX, statement=STMT, theorem_name="main_thm")
    c1_prompts = [
        p for p in engine.calls
        if p.startswith(PROMPT_PREFIX) and "theorem main_thm_aux1 :" in p
    ]
    assert len(c1_prompts) == 4          # two passes of two samples
    assert "kernel rejected" not in c1_prompts[0]
    for prompt in c1_prompts[1:]:
        assert "kernel rejected" in prompt
    # c1: s2, s3, s4 digested; c2: s2 digested.
    assert record["feedback_uses"] == 4


def test_feedback_off_by_default():
    engine = RouterEngine(
        [PLAN_REPLY], ["b", "b2", "c1_s1", "c1_s2", "c2_s", "root_s"]
    )
    verifier = ScriptedVerifier(lambda code: False)
    _harness(
        engine, verifier, k_direct=2, node_samples=2
    ).solve(context=CTX, statement=STMT, theorem_name="main_thm")
    for prompt in engine.calls:
        assert "kernel rejected" not in prompt


# -- ledger -------------------------------------------------------------------


def test_skill_cost_is_charged_exactly(tmp_path):
    lib = _seeded_library(tmp_path)
    engine = RouterEngine(
        [PLAN_REPLY],
        ["bad", "bad2", "\n  exact GOODMARK", "\n  exact GOODMARK"],
    )
    verifier = ScriptedVerifier(lambda code: "GOODMARK" in code)
    record = _harness(
        engine, verifier, k_direct=2, node_samples=2, library=lib,
        skill_cost=0.25,
    ).solve(context=CTX, statement=STMT, theorem_name="main_thm")
    # 2 flat samples + 1 plan + 2 node samples (c2, root) + 1 skill = 5.25
    assert record["budget_spent"] == 5.25


# -- report rendering --------------------------------------------------


def _mini_summary() -> dict:
    from experiments.v16_proof_dag import summarize

    return summarize(
        [
            {
                "outcomes": {"A": True, "B": True, "C": True, "D": True},
                "samples": 1,
                "tokens": 100,
                "direct": {"n_samples": 1},
                "states": {"path": ["solo", "resolve"]},
                "energy": 2.0,
            },
            {
                "outcomes": {"A": False, "B": False, "C": False, "D": True},
                "samples": 10,
                "tokens": 400,
                "direct": {"n_samples": 8},
                "states": {"path": ["solo", "decomposition", "resolve"]},
                "energy": 12.0,
                "dag": {"nodes": [
                    {"id": "root", "depth": 0},
                    {"id": "root.c1", "depth": 1},
                ]},
            },
        ],
        8,
    )


def test_render_report_with_growth_and_mechanisms():
    import importlib

    spec = importlib.util.spec_from_file_location(
        "v19_minif2f_full",
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "experiments" / "v19_minif2f_full.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    counters = {
        "skill_reuses": 2,
        "feedback_uses": 5,
        "prove_calls": 9,
        "block_found": 7,
        "header_found": 6,
        "multi_decl": 1,
        "planner_calls": 0,
        "library_growth": {
            "t0": {"task_id": "t0", "size": 1, "skill_reuses": 0,
                   "feedback_uses": 0},
            "t1": {"task_id": "t1", "size": 4, "skill_reuses": 2,
                   "feedback_uses": 5},
        },
    }
    report = module.render_report(
        _mini_summary(), "Goedel", counters, 12.0,
        error_feedback=True, library_on=True,
    )
    assert "node-level skill reuses: 2" in report
    assert "error-digest injections: 5" in report
    assert "lemma library growth: 1 entries after the first theorem " \
           "-> 4 after the last" in report
    assert "skill reuse ON; error feedback ON" in report


def test_render_report_without_library_is_clean():
    import importlib
    import pathlib

    spec = importlib.util.spec_from_file_location(
        "v19_minif2f_full",
        pathlib.Path(__file__).resolve().parents[1]
        / "experiments" / "v19_minif2f_full.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = module.render_report(
        _mini_summary(), "Goedel", {"skill_reuses": 0}, 5.0,
        error_feedback=False, library_on=False,
    )
    # No library -> no growth line; both mechanisms report their ablation
    # state honestly.
    assert "lemma library growth" not in report
    assert "skill reuse OFF (ablation)" in report
    assert "error feedback OFF (ablation)" in report
