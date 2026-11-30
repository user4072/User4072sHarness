"""End-to-end tests for the proof-DAG harness (scripted engine + kernel)."""

from __future__ import annotations

import json
import os
import pathlib

import pytest

from ach.core.types import StepStats
from ach.inference.base import InferenceResult
from ach.inference.lean_repl import LeanReplVerifier, VerifyResult
from ach.proving.decomposer import LemmaProposer
from ach.proving.harness import PROMPT_PREFIX, ProofHarness
from ach.proving.library import LemmaLibrary

CTX = "import Mathlib\n\n"
STMT = "theorem main_thm : P n := by"
L1 = "theorem aux_1 : forall n : Nat, n + 0 = n := by\n  exact Nat.add_zero"
L2 = "lemma helper_two : 1 = 1 := by rfl"
PLAN_REPLY = '{"lemmas": %s}' % json.dumps([L1, L2])

# Identifies the Lean-native planning prompt (its instruction line); sampler
# prompts never contain it.
PLANNER_MARKER = "-- Plan: first prove"


class RouterEngine:
    """Planner prompts get the scripted reply; sampler prompts drain a queue."""

    def __init__(self, plan_replies: list[str], completions: list[str]):
        self.plan_replies = list(plan_replies)
        self.completions = list(completions)
        self.calls: list[str] = []
        self.planner_calls = 0

    def infer(self, prompt, budget=None, response_format=None):
        self.calls.append(prompt)
        if PLANNER_MARKER in prompt:
            self.planner_calls += 1
            text = (
                self.plan_replies.pop(0)
                if self.plan_replies
                else '{"lemmas": []}'
            )
            return InferenceResult(text=text, stats=StepStats(total_tokens=50))
        text = self.completions.pop(0) if self.completions else ""
        return InferenceResult(text=text, stats=StepStats(total_tokens=10))


class ScriptedVerifier(LeanReplVerifier):
    """Verifies whatever ``decide`` says about the checked command block."""

    def __init__(self, decide):
        super().__init__(repl_dir=".")
        self.decide = decide
        self.checked: list[str] = []

    def check(self, code: str, env=None) -> VerifyResult:
        self.checked.append(code)
        ok = self.decide(code)
        return VerifyResult(verified=ok, errors=[] if ok else ["tactic failed"])


def _harness(engine, verifier, **kwargs) -> ProofHarness:
    defaults = dict(
        total_budget=24.0,
        k_direct=2,
        node_samples=2,
        max_width=4,
        max_depth=1,
    )
    defaults.update(kwargs)
    return ProofHarness(engine, verifier, **defaults)


@pytest.mark.parametrize("plan_cost", [1.0, 2.0])
def test_planner_retries_charge_shared_budget(plan_cost):
    engine = RouterEngine([], ["bad", "bad"])
    proposer = LemmaProposer(engine, tries=10)
    record = _harness(
        engine, ScriptedVerifier(lambda code: False), proposer=proposer,
        total_budget=2 + 2 * plan_cost, node_samples=1, plan_cost=plan_cost,
    ).solve(context=CTX, statement=STMT)
    assert engine.planner_calls == 2
    assert record["plan_calls"] == 2
    assert record["budget_spent"] == pytest.approx(2 + 2 * plan_cost)
    assert record["budget_left"] == pytest.approx(0)
    assert record["tokens"] == 120


def test_direct_success_is_paired_stream():
    engine = RouterEngine([], ["bad", "\n  exact GOODMARK"])
    verifier = ScriptedVerifier(lambda code: "GOODMARK" in code)
    record = _harness(engine, verifier, k_direct=2).solve(
        context=CTX, statement=STMT, theorem_name="main_thm"
    )
    assert record["outcomes"] == {"A": False, "B": True, "C": True, "D": True}
    assert record["direct"] == {"n_samples": 2, "first_success": 1}
    assert record["structure"] == "sampling"
    assert record["dag"] is None
    assert record["samples"] == 2
    assert engine.planner_calls == 0
    # The kernel saw raw statement + cleaned completion, exactly as v15.
    assert verifier.checked[-1] == STMT + "\n  exact GOODMARK"


def test_pass_at_1_when_first_sample_verifies():
    engine = RouterEngine([], ["\n  exact GOODMARK"])
    verifier = ScriptedVerifier(lambda code: "GOODMARK" in code)
    record = _harness(engine, verifier).solve(context=CTX, statement=STMT)
    assert record["outcomes"]["A"] and record["outcomes"]["C"]
    assert record["samples"] == 1


def test_decomposition_repairs_flat_failure():
    engine = RouterEngine([PLAN_REPLY], ["bad", "bad2",
                                         "\n  exact GOODMARK",   # child c1
                                         "\n  exact GOODMARK",   # child c2
                                         "\n  exact GOODMARK"])  # root assembly
    verifier = ScriptedVerifier(lambda code: "GOODMARK" in code)
    record = _harness(engine, verifier).solve(
        context=CTX, statement=STMT, theorem_name="main_thm"
    )
    assert record["outcomes"]["B"] is False  # flat stream failed...
    assert record["outcomes"]["D"] is True   # ...structure repaired it
    assert record["structure"] == "decomposition"
    assert record["plan_calls"] == 1
    dag = record["dag"]
    assert len(dag["nodes"]) == 3
    statuses = {n["id"]: n["status"] for n in dag["nodes"]}
    assert statuses == {"root": "PROVED", "root.c1": "PROVED", "root.c2": "PROVED"}
    # Samples: 2 direct + 1 per child + 1 assembly = 5; budget likewise.
    assert record["samples"] == 5
    assert record["budget_spent"] == pytest.approx(6.0)
    # Section 19 energy over the run: C=6 spent, U=0 (proved), R=1 plan
    # call, S=3 nodes.
    assert record["energy_terms"] == {
        "cost": 6.0,
        "uncertainty": 0.0,
        "communication": 1,
        "structure": 3,
    }
    assert record["energy"] == pytest.approx(10.0)
    # The walked organization is inspectable per theorem.
    states = record["states"]
    assert states["path"] == ["solo", "decomposition", "compose", "resolve"]
    assert states["level"] == 2
    assert states["resolve_reason"] == "kernel_verified"
    reasons = [t["reason"] for t in states["transitions"]]
    assert reasons == ["decompose", "assemble", "kernel_verified"]


def test_failed_run_carries_unresolved_uncertainty():
    engine = RouterEngine([PLAN_REPLY], ["b", "c1_bad", "c2_bad"])
    verifier = ScriptedVerifier(lambda code: False)
    record = _harness(engine, verifier, node_samples=1).solve(
        context=CTX, statement=STMT
    )
    terms = record["energy_terms"]
    # Nothing was proved: U = 1 - 0/3.
    assert terms["uncertainty"] == pytest.approx(1.0)
    assert record["states"]["resolve_reason"] == "unsolved"
    assert record["states"]["path"] == ["solo", "decomposition", "resolve"]


def test_assembly_prompt_shows_proved_children():
    engine = RouterEngine(
        [PLAN_REPLY], ["x", "x", "\n  exact G1", "\n  exact G2", "\n  exact G3"]
    )
    verifier = ScriptedVerifier(lambda code: any(g in code for g in ("G1", "G2", "G3")))
    _harness(engine, verifier).solve(context=CTX, statement=STMT)
    final_prompt = engine.calls[-1]
    # The completer sees the proved lemmas it may reference.
    assert "main_thm_aux1" in final_prompt
    assert "main_thm_aux2" in final_prompt
    assert final_prompt.startswith(PROMPT_PREFIX + CTX)
    # The kernel checks children + parent as ONE command block.
    assert "main_thm_aux1" in verifier.checked[-1]
    assert verifier.checked[-1].endswith(STMT + "\n  exact G3")


def test_failed_children_block_assembly():
    engine = RouterEngine([PLAN_REPLY], ["b", "c1_bad", "c2_bad"])
    verifier = ScriptedVerifier(lambda code: False)
    record = _harness(engine, verifier, node_samples=1).solve(
        context=CTX, statement=STMT
    )
    assert record["outcomes"]["D"] is False
    statuses = {n["id"]: n["status"] for n in record["dag"]["nodes"]}
    assert statuses["root.c1"] == "FAILED"
    assert statuses["root.c2"] == "FAILED"
    # With zero proved premises the assembly is refused (Section 17): the
    # root fails without repurchasing the flat phase's failure.
    assert statuses["root"] == "FAILED"
    assert record["samples"] == 4  # 2 flat + 2 node attempts, no assembly


def test_partial_children_still_feed_assembly():
    engine = RouterEngine(
        [PLAN_REPLY], ["b", "x", "\n  exact GOODMARK", "bad", "\n  exact GOODMARK"]
    )
    verifier = ScriptedVerifier(lambda code: "GOODMARK" in code)
    record = _harness(engine, verifier, node_samples=1).solve(
        context=CTX, statement=STMT
    )
    statuses = {n["id"]: n["status"] for n in record["dag"]["nodes"]}
    assert statuses["root.c1"] == "PROVED"
    assert statuses["root.c2"] == "FAILED"
    # The one proved lemma still becomes a usable premise.
    assert statuses["root"] == "PROVED"
    assert "main_thm_aux1" in verifier.checked[-1]
    assert "main_thm_aux2" not in verifier.checked[-1]


def test_nested_decomposition_replans_a_failed_child():
    """A failed direct attempt earns the child its own decomposition (S33)."""
    # The grandchild must be strictly smaller than its parent (H6 admission
    # for depth-2 splits): ``n = n`` shrinks ``n + 0 = n``; the equal-size
    # ``0 + n = n`` restatement would be refused.
    fresh_prop = "theorem nested_helper : forall n : Nat, n = n := by\n  rfl"
    second_plan = '{"lemmas": %s}' % json.dumps([fresh_prop])
    engine = RouterEngine(
        [PLAN_REPLY, second_plan],
        ["x", "x",              # flat stream fails
         "bad",                 # c1 fails its own direct pass...
         "\n  exact GOODMARK",  # ...so it replans; grandchild proves
         "\n  exact GOODMARK",  # c1 assembles over the grandchild
         "\n  exact GOODMARK",  # c2 proves directly (no planner call)
         "\n  exact GOODMARK"],  # root assembles over c1+c2
    )
    verifier = ScriptedVerifier(lambda code: "GOODMARK" in code)
    record = _harness(
        engine, verifier, max_depth=2, node_samples=1, k_direct=2
    ).solve(context=CTX, statement=STMT)
    assert record["plan_calls"] == 2  # root + the one child that earned it
    depths = {n["id"]: n["depth"] for n in record["dag"]["nodes"]}
    assert depths == {"root": 0, "root.c1": 1, "root.c2": 1, "root.c1.c1": 2}
    statuses = {n["id"]: n["status"] for n in record["dag"]["nodes"]}
    assert set(statuses.values()) == {"PROVED"}
    assert record["outcomes"]["D"] is True


def test_reproposed_lemma_merges_into_existing_node():
    """Section 26: a re-proposed proposition links instead of re-sampling."""
    # Second planner call proposes L2 again — the proposition root.c2 owns.
    repeat_plan = '{"lemmas": %s}' % json.dumps([L2])
    engine = RouterEngine(
        [PLAN_REPLY, repeat_plan],
        ["x", "x",              # flat stream fails
         "bad",                 # c1 fails directly and earns a replan...
         "\n  exact GOODMARK",  # ...but its proposal merges with c2 (proved
                                # later in the sweep) — no new node sampled
         "\n  exact GOODMARK",  # c2 proves directly
         "\n  exact GOODMARK"],  # root assembles over c1+c2 premises
    )
    verifier = ScriptedVerifier(lambda code: "GOODMARK" in code)
    record = _harness(
        engine, verifier, max_depth=2, node_samples=1, k_direct=2
    ).solve(context=CTX, statement=STMT)
    assert record["merges"] == 1
    nodes = {n["id"]: n for n in record["dag"]["nodes"]}
    assert "root.c1.c1" not in nodes  # no duplicate node was created
    assert nodes["root.c1"]["deps"] == ["root.c2"]  # cross-branch edge
    statuses = {nid: n["status"] for nid, n in nodes.items()}
    assert statuses["root"] == "PROVED"
    assert record["outcomes"]["D"] is True
    # The decomposition transition reports the merge.
    decompose_signals = [
        t["signal"]
        for t in record["states"]["transitions"]
        if t["reason"] in ("decompose", "replan")
    ]
    assert any(s["merged"] == 1 for s in decompose_signals)


def test_lemma_restating_the_goal_is_dropped_not_linked():
    """A proposed lemma identical to its own ancestor would be a cycle."""
    restated = '{"lemmas": %s}' % json.dumps(
        ["theorem dup_of_root : P n := by\n  exact whatever"]
    )
    engine = RouterEngine([restated], ["x", "x"])
    verifier = ScriptedVerifier(lambda code: False)
    record = _harness(engine, verifier).solve(context=CTX, statement=STMT)
    assert record["merges"] == 0
    assert len(record["dag"]["nodes"]) == 1  # nothing created
    assert record["dag"]["nodes"][0]["deps"] == []
    assert record["outcomes"]["D"] is False
    # With zero proved premises the assembly is refused (Section 17); the
    # plan produced nothing usable, hence "planner_unhelpful".
    assert record["states"]["resolve_reason"] == "planner_unhelpful"


def test_planner_context_informs_deep_splits():
    """A deep split sees its ancestor chain and proved siblings (H6)."""
    from ach.proving.dag import NodeStatus, ProofDAG, ProofNode

    harness = _harness(RouterEngine([], []), ScriptedVerifier(lambda _: False))
    dag = ProofDAG()
    root = dag.add(ProofNode(id="root", statement=STMT))
    c1 = dag.add(ProofNode(id="root.c1", statement=L1, depth=1))
    c2 = dag.add(ProofNode(id="root.c2", statement=L2, depth=1))
    root.deps = ["root.c1", "root.c2"]
    c2.status = NodeStatus.PROVED
    c2.proof_text = "PROOF_BLOCK"

    ancestors = harness._ancestors(dag, c1)
    assert [node.id for node in ancestors] == ["root"]

    context = harness._planner_context(dag, c1)
    assert "outermost goal" in context
    assert "theorem : P" in context  # the root's α-key, one line
    assert "Already proved" in context
    # The root's own split carries no context: nothing is deeper than it.
    assert harness._planner_context(dag, root) == ""


def test_planner_base_is_unique_per_node():
    """Depth-2+ renames cannot collide across siblings (one kernel block)."""
    from ach.proving.dag import ProofDAG, ProofNode

    harness = _harness(RouterEngine([], []), ScriptedVerifier(lambda _: False))
    dag = ProofDAG()
    root = dag.add(ProofNode(id="root", statement=STMT))
    c1 = dag.add(ProofNode(id="root.c1", statement=L1, depth=1))
    c2 = dag.add(ProofNode(id="root.c2", statement=L2, depth=1))
    grandchild = dag.add(
        ProofNode(id="root.c1.c1", statement=L1, depth=2)
    )
    record = {"theorem_name": "main_thm"}
    bases = {
        harness._planner_base(dag, node, record)
        for node in (root, c1, c2, grandchild)
    }
    assert bases == {"main_thm", "main_thm_c1", "main_thm_c2", "main_thm_c1_c1"}


def test_select_extras_similarity_offering():
    from ach.proving.dag import NodeStatus, ProofDAG, ProofNode

    harness = _harness(RouterEngine([], []), ScriptedVerifier(lambda _: False))
    dag = ProofDAG()
    proved = dag.add(
        ProofNode(id="root.a", statement="theorem pa : forall n : Nat, n + 0 = n := by")
    )
    proved.status = NodeStatus.PROVED
    proved.proof_text = "PROOF_BLOCK"
    target = dag.add(ProofNode(id="root.b", statement="theorem pb : forall m : Nat, m + 0 = m := by"))

    # Off by default.
    assert harness._select_extras(dag, target, CTX) == ([], 0)
    # Enabled: the proved block is offered as an extra premise.
    harness.premise_similarity = 0.3
    extras, lib_hits = harness._select_extras(dag, target, CTX)
    assert extras == ["PROOF_BLOCK"] and lib_hits == 0
    # A node never offers premises to itself or its own ancestors.
    harness.premise_similarity = 1.0
    assert harness._select_extras(dag, proved, CTX) == ([], 0)


def test_premise_channel_offers_are_counted():
    # § 9.2 telemetry: with the channel on, a proved sibling's block is
    # offered to a similar open goal and every offer is counted, so an
    # ablation can tell a silent channel from a useless one.
    l1 = "theorem aux_1 : forall n : Nat, n + 0 = n := by\n  exact Nat.add_zero"
    l2 = "theorem aux_2 : forall n : Nat, n * 1 = n := by\n  exact Nat.mul_one"
    plan = json.dumps({"lemmas": [l1, l2]})

    def run(threshold: float) -> dict:
        engine = RouterEngine(
            [plan],
            [
                "bad",
                "bad2",
                "\n  exact GOODMARK",  # child c1
                "\n  exact GOODMARK",  # child c2
                "\n  exact GOODMARK",  # root assembly
            ],
        )
        verifier = ScriptedVerifier(lambda code: "GOODMARK" in code)
        return _harness(engine, verifier, premise_similarity=threshold).solve(
            context=CTX, statement=STMT
        )

    record = run(0.3)
    assert record["outcomes"]["D"] is True
    # c1's kernel-verified block is offered once (c2's verbatim window) —
    # and the offer itself verifies c2 against its tactic body, so c2
    # costs zero samples. The root's assembly sees only its deps
    # (children are excluded as premises), so it offers nothing.
    assert record["premise_offers"] == 1
    nodes = {n["id"]: n for n in record["dag"]["nodes"]}
    assert nodes["root.c2"]["samples_spent"] == 0
    assert record["samples"] == 4  # 2 direct + c1 + root assembly
    # Channel off: c2 needs its own sample, so the run costs one more.
    baseline = run(0.0)
    assert baseline["premise_offers"] == 0
    assert baseline["outcomes"]["D"] is True
    assert baseline["samples"] == 5


def test_planner_garbage_costs_one_call_and_stops():
    engine = RouterEngine(["not json at all"], [])
    verifier = ScriptedVerifier(lambda code: False)
    record = _harness(engine, verifier).solve(context=CTX, statement=STMT)
    assert record["plan_calls"] == 1
    assert record["outcomes"]["D"] is False
    assert record["guards"] == []
    # No usable lemmas: the root is not re-sampled anonymously.
    assert record["samples"] == 2
    assert record["states"]["resolve_reason"] == "planner_unhelpful"


def test_budget_guard_refuses_decomposition_layer():
    engine = RouterEngine([PLAN_REPLY], [])
    verifier = ScriptedVerifier(lambda code: False)
    # Exactly enough for the flat phase; nothing left to fund a layer.
    harness = _harness(engine, verifier, total_budget=2.0, k_direct=2)
    record = harness.solve(context=CTX, statement=STMT)
    assert "decompose" in record["guards"]
    assert record["plan_calls"] == 0
    assert len(record["dag"]["nodes"]) == 1
    # Section 17 guard is visible in the walked path, not just a tag.
    assert record["states"]["guards"] == ["decompose:root"]
    assert record["states"]["resolve_reason"] == "budget_guard"


def test_max_depth_zero_disables_structure():
    engine = RouterEngine([PLAN_REPLY], [])
    verifier = ScriptedVerifier(lambda code: False)
    record = _harness(engine, verifier, max_depth=0).solve(
        context=CTX, statement=STMT
    )
    assert engine.planner_calls == 0
    assert record["guards"] == []
    assert record["structure"] == "sampling"


def test_adaptive_depth_proves_deeper_than_any_fixed_cap():
    """``max_depth=None``: depth adapts until a trivial state stops it.

    The strictly-smaller rule (word count of the alpha-normalized key)
    makes each replan a descent — 11 -> 7 -> 5 words here — so with no
    fixed cap the chain runs until the trivial ``1 = 1`` proves. The same
    scripted run under the v20 fixed cap of 2 is cut at depth 2 and dies.
    """
    shrink_7 = "theorem aux_3 : 1 + 1 = 2 := by rfl"          # 7-word key
    shrink_5 = "theorem aux_4 : 1 = 1 := by rfl"              # 5-word key
    plans = [
        '{"lemmas": %s}' % json.dumps([L1]),                 # 11-word child
        '{"lemmas": %s}' % json.dumps([shrink_7]),
        '{"lemmas": %s}' % json.dumps([shrink_5]),
    ]
    completions = [
        "bad", "bad2",          # root flat window (K=2)
        "fa",                   # root.c1 fails, earns its replan
        "fb",                   # root.c1.c1 fails, earns its replan
        "\n  exact GOODMARK",   # root.c1.c1.c1: the trivial state proves
        "\n  exact GOODMARK",   # root.c1.c1 assembles over its child
        "\n  exact GOODMARK",   # root.c1 assembles
        "\n  exact GOODMARK",   # root assembles
    ]
    engine = RouterEngine(plans, list(completions))
    verifier = ScriptedVerifier(lambda code: "GOODMARK" in code)
    record = _harness(engine, verifier, max_depth=None, node_samples=1).solve(
        context=CTX, statement=STMT, theorem_name="main_thm"
    )
    assert record["outcomes"]["D"] is True
    assert record["structure"] == "decomposition"
    assert record["plan_calls"] == 3
    assert record["samples"] == 8
    assert record["budget_spent"] == pytest.approx(11.0)  # 8 samples + 3 plans
    depths = {n["id"]: n["depth"] for n in record["dag"]["nodes"]}
    assert depths == {
        "root": 0,
        "root.c1": 1,
        "root.c1.c1": 2,
        "root.c1.c1.c1": 3,  # deeper than any fixed v20 cap of 2
    }
    statuses = {n["id"]: n["status"] for n in record["dag"]["nodes"]}
    assert set(statuses.values()) == {"PROVED"}

    # The identical scripted run under the fixed cap of 2: root.c1.c1
    # fails at depth 2 and may not replan, so the chain never reaches a
    # trivial state and the theorem dies with it.
    capped = _harness(
        RouterEngine(plans, list(completions)),
        ScriptedVerifier(lambda code: "GOODMARK" in code),
        max_depth=2,
        node_samples=1,
    ).solve(context=CTX, statement=STMT, theorem_name="main_thm")
    assert capped["outcomes"]["D"] is False
    assert capped["plan_calls"] == 2  # the depth-2 replan never happens
    capped_statuses = {n["id"]: n["status"] for n in capped["dag"]["nodes"]}
    assert capped_statuses["root.c1.c1"] == "FAILED"


def test_adaptive_depth_terminates_when_children_cannot_shrink():
    """Adaptive is not unbounded: no fixed cap is ever consulted here.

    The second planner call can only restate the failed child's size (11
    words, ``n * 1 = n`` vs ``n + 0 = n``), and the strictly-smaller rule
    refuses it at depth >= 1 — the chain stops on the descent measure.
    """
    same_size = (
        "theorem aux_2 : forall n : Nat, n * 1 = n := by\n  exact Nat.mul_one n"
    )
    engine = RouterEngine(
        ['{"lemmas": %s}' % json.dumps([L1]),
         '{"lemmas": %s}' % json.dumps([same_size])],
        ["bad", "bad2", "fa"],
    )
    verifier = ScriptedVerifier(lambda code: False)
    record = _harness(engine, verifier, max_depth=None, node_samples=1).solve(
        context=CTX, statement=STMT, theorem_name="main_thm"
    )
    assert record["outcomes"]["D"] is False
    assert record["plan_calls"] == 2
    assert record["samples"] == 3
    ids = {n["id"] for n in record["dag"]["nodes"]}
    assert ids == {"root", "root.c1"}


def test_adaptive_depth_stops_when_budget_cannot_pay():
    """The budget bounds adaptive depth before any depth counter could.

    With budget 4: the flat window spends 2, the root split spends its
    plan plus one child sample, and the depth-1 replan reserve (plan +
    one child sample) cannot be paid — Section 17 refuses the layer.
    """
    engine = RouterEngine(
        ['{"lemmas": %s}' % json.dumps([L1])],
        ["bad", "bad2", "fa"],
    )
    verifier = ScriptedVerifier(lambda code: False)
    record = _harness(
        engine, verifier, max_depth=None, node_samples=1, total_budget=4.0
    ).solve(context=CTX, statement=STMT, theorem_name="main_thm")
    assert record["outcomes"]["D"] is False
    assert record["plan_calls"] == 1
    assert record["samples"] == 3
    assert record["guards"] == ["decompose"]
    assert record["states"]["guards"] == ["decompose:root.c1"]


def test_skill_hit_skips_all_inference(tmp_path):
    library = LemmaLibrary(tmp_path / "lib.json")
    library.add(CTX, STMT, STMT + "\n  exact KNOWN")
    engine = RouterEngine([], [])
    verifier = ScriptedVerifier(lambda code: "KNOWN" in code)
    record = _harness(engine, verifier, library=library).solve(
        context=CTX, statement=STMT
    )
    assert record["skill_hit"] is True
    assert record["structure"] == "skill"
    assert record["outcomes"]["D"] is True
    assert record["samples"] == 0
    assert engine.calls == []
    assert library.entries[library.key_for(CTX, STMT)]["uses"] == 1


def test_stale_skill_is_dropped_and_run_continues(tmp_path):
    library = LemmaLibrary(tmp_path / "lib.json")
    library.add(CTX, STMT, STMT + "\n  exact WRONG")
    engine = RouterEngine([], ["bad"])
    verifier = ScriptedVerifier(lambda code: False)
    record = _harness(engine, verifier, library=library, k_direct=1).solve(
        context=CTX, statement=STMT
    )
    assert record["skill_hit"] is False
    assert library.lookup(CTX, STMT) is None  # dead entry pruned immediately
    assert record["samples"] == 1


def test_direct_success_consolidates_into_library(tmp_path):
    path = tmp_path / "lib.json"
    library = LemmaLibrary(path)
    engine = RouterEngine([], ["\n  exact NEW"])
    verifier = ScriptedVerifier(lambda code: "NEW" in code)
    _harness(engine, verifier, library=library, k_direct=1).solve(
        context=CTX, statement=STMT
    )
    entry = library.lookup(CTX, STMT)
    assert entry is not None and entry["proof_text"].endswith("exact NEW")
    assert path.exists()


# -- real REPL integration (skipped unless the binary has been built) --------


def _real_repl_available() -> bool:
    root = pathlib.Path(__file__).resolve().parents[1]
    bin_name = "repl.exe" if os.name == "nt" else "repl"
    return (root / "lean_env" / "repl" / ".lake" / "build" / "bin" / bin_name).exists()


@pytest.mark.skipif(not _real_repl_available(), reason="REPL not built")
def test_real_kernel_accepts_composed_dag_proof():
    """The full loop against the actual Lean kernel: a flat failure repaired
    by a proposed lemma that the parent provably uses."""
    root_stmt = "theorem ach_dag_main : (1 : Nat) + 1 = 2 := by"
    aux = (
        '{"lemmas": %s}'
        % json.dumps(["theorem ach_dag_aux : (1 : Nat) + 0 = 1 := by rfl"])
    )
    engine = RouterEngine(
        [aux],
        [
            "\n  exact bogus_tactic",   # flat attempt the kernel rejects
            "\n  rfl",                  # the proposed lemma proves...
            "\n  exact ach_dag_main_aux1",  # ...and the root provably uses it
        ],
    )
    root = pathlib.Path(__file__).resolve().parents[1]
    repl_dir = root / "lean_env" / "repl"
    with LeanReplVerifier(str(repl_dir), check_timeout=120.0) as verifier:
        verifier.load_context("")
        harness = ProofHarness(
            engine,
            verifier,
            total_budget=8.0,
            k_direct=1,
            node_samples=2,
            max_width=2,
            max_depth=1,
        )
        record = harness.solve(context="", statement=root_stmt)
    assert record["outcomes"] == {"A": False, "B": False, "C": False, "D": True}
    statuses = {n["id"]: n["status"] for n in record["dag"]["nodes"]}
    assert statuses == {"root": "PROVED", "root.c1": "PROVED"}
