"""Composition-audit repairs: relevance gate, strict children, auto-lift.

Each test pins one mechanism the composition analysis motivated, using the
scripted fakes from test_proof_harness.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ach.proving.dag import NodeStatus, ProofDAG, ProofNode
from ach.proving.decomposer import LemmaProposer
from ach.proving.harness import COMPOSE_NOTE
from ach.proving.states import ProofStateMachine
from ach.scheduling.resource_manager import Budget
from tests.test_proof_harness import CTX, RouterEngine, ScriptedVerifier, _harness

STMT = "theorem main_thm (w : Nat) : P w := by"
RELEVANT = "theorem aux1 : w = 2 := by\n  simp"
IRRELEVANT = "theorem aux2 : forall m : Nat, m * 1 = m := by\n  simp"


def _plan(*lemmas: str) -> str:
    return '{"lemmas": %s}' % json.dumps(list(lemmas))


def _nodes(record: dict) -> dict[str, dict]:
    return {n["id"]: n for n in record["dag"]["nodes"]}


# -- the relevance gate -------------------------------------------------------


def test_gate_keeps_the_relevant_subset_and_counts_drops():
    engine = RouterEngine(
        [_plan(RELEVANT, IRRELEVANT)],
        ["bad", "bad2", "\n  exact G1", "\n  exact G2"],
    )
    verifier = ScriptedVerifier(lambda code: "G1" in code or "G2" in code)
    record = _harness(engine, verifier, k_direct=2, node_samples=2).solve(
        context=CTX, statement=STMT, theorem_name="main_thm"
    )
    nodes = _nodes(record)
    assert "root.c1" in nodes and "root.c2" not in nodes
    assert record["irrelevant_dropped"] == 1


def test_gate_refuses_an_entirely_irrelevant_round():
    engine = RouterEngine(
        [_plan(IRRELEVANT)],
        ["bad", "bad2"],  # direct stream only; nothing else may be sampled
    )
    verifier = ScriptedVerifier(lambda code: False)
    record = _harness(engine, verifier, k_direct=2, node_samples=2).solve(
        context=CTX, statement=STMT, theorem_name="main_thm"
    )
    assert record["outcomes"]["D"] is False
    assert _nodes(record).keys() == {"root"}
    # the planning draws stay charged; no child window was ever bought
    assert record["plan_calls"] == 1
    assert record["samples"] == 2
    assert record["irrelevant_dropped"] == 1
    assert "irrelevant_children" in record["guards"][0]


# -- strict children + mechanical lift ----------------------------------------


class BinderVerifier:
    """Mimics the autoImplicit bug: unbound `w` passes loose checks only."""

    @staticmethod
    def check(code: str):
        strict = "set_option autoImplicit false in" in code
        mentions_w = "w" in code
        bound = "intro w" in code or "(w :" in code
        if strict and mentions_w and not bound:
            return SimpleNamespace(
                verified=False, errors=["unknown identifier 'w'"], sorries=0,
            )
        return SimpleNamespace(verified=True, errors=[], sorries=0)


def test_disconnected_child_is_lifted_into_parent_binders():
    engine = RouterEngine(
        [_plan(RELEVANT)],
        ["bad", "\n  rfl"],
    )
    # Accepts the lifted replay (it binds `w` via intro) and nothing else:
    # the direct stream and the raw strict child both fail.
    record = _harness(
        engine, ScriptedVerifier(lambda code: "intro w" in code or "GOODMARK" in code),
        k_direct=1, node_samples=2,
    ).solve(context=CTX, statement=STMT, theorem_name="main_thm")
    nodes = _nodes(record)
    assert nodes["root.c1"]["status"] == "PROVED"
    # the accepted form is the lifted, connection-preserving declaration
    assert nodes["root.c1"]["lifted"] is True
    assert "∀ (w : Nat)" in nodes["root.c1"]["statement"]
    assert "intro w" in nodes["root.c1"]["statement"]
    assert record["lifted_children"] == 1


def test_strict_prefix_scopes_children_but_not_the_root():
    checked: list[str] = []

    class RecordingVerifier(ScriptedVerifier):
        def check(self, code: str):
            checked.append(code)
            return super().check(code)

    engine = RouterEngine(
        [_plan(RELEVANT)],
        ["bad", "\n  rfl", "\n  exact GOODMARK"],
    )
    verifier = RecordingVerifier(lambda code: "intro w" in code or "GOODMARK" in code)
    _harness(engine, verifier, k_direct=1, node_samples=1).solve(
        context=CTX, statement=STMT, theorem_name="main_thm"
    )
    child_checks = [c for c in checked if "aux1" in c]
    assert child_checks, "the child was never checked"
    assert all("set_option autoImplicit false in" in c for c in child_checks)
    direct_checks = [c for c in checked if "P w := by" in c and "aux1" not in c]
    assert direct_checks, "the root was never checked"
    # The root's OWN declaration never sits directly under the strict
    # prefix (a child's scoped block inside a dep proof may legitimately
    # carry it, but it ends at the child's command).
    assert all(
        "set_option autoImplicit false in\ntheorem main_thm (w : Nat)" not in c
        for c in checked
    )


# -- the assembly spend rule --------------------------------------------------


def test_assembly_refused_when_no_dep_shares_the_goal_vocabulary():
    harness = _harness(
        RouterEngine([], []), ScriptedVerifier(lambda code: False)
    )
    dag = ProofDAG()
    root = dag.add(ProofNode(id="root", statement=STMT, depth=0))
    dag.add(
        ProofNode(
            id="root.c1",
            statement="theorem aux1 : forall m : Nat, m * 1 = m := by",
            depth=1,
            status=NodeStatus.PROVED,
            proof_text="theorem aux1 : forall m : Nat, m * 1 = m := by\n  simp",
        )
    )
    root.deps = ["root.c1"]
    state = {
        "sm": ProofStateMachine(),
        "premise_offers": 0,
        "node_errors": {},
        "samples": 0,
        "tokens": 0,
        "lifted_children": 0,
        "irrelevant_dropped": 0,
        "guards": [],
    }
    pool = Budget(total=10.0)
    record: dict = {}
    harness._prove_directly(dag, root, CTX, record, state, pool)
    assert root.status is NodeStatus.FAILED
    assert pool.remaining == 10.0  # nothing was spent on a hopeless assembly
    assert any(g.startswith("irrelevant_children") for g in state["sm"].guards)


def test_compose_note_rides_in_the_prompt_never_in_the_checked_code():
    engine = RouterEngine(
        [_plan(RELEVANT)],
        ["bad", "\n  exact G1", "\n  exact G2"],
    )
    verifier = ScriptedVerifier(lambda code: "G1" in code or "G2" in code)
    _harness(engine, verifier, k_direct=1, node_samples=1).solve(
        context=CTX, statement=STMT, theorem_name="main_thm"
    )
    assembly_prompt = engine.calls[-1]
    assert "-- The lemmas above are already proved" in assembly_prompt
    assert COMPOSE_NOTE.strip() in assembly_prompt
    # the note is prompt-only: no kernel check ever sees it
    assert all("-- The lemmas above are already proved" not in c for c in verifier.checked)


# -- planner robustness --------------------------------------------------------


class FlakyEngine:
    """Raises on the first planner draw, answers on the second."""

    def __init__(self):
        self.calls = 0

    def infer(self, prompt, **kwargs):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("backend failed")
        return SimpleNamespace(text=_plan(RELEVANT), stats=SimpleNamespace(total_tokens=7))


def test_planner_draw_exception_is_consumed_when_opt_in():
    proposer = LemmaProposer(FlakyEngine(), tries=2, catch_draw_errors=True)
    lemmas = proposer.propose(STMT, "main_thm")
    assert len(lemmas) == 1
    assert proposer.last_draws == 2  # the failed draw is accounted
    assert proposer.last_tokens == 7


def test_planner_draw_exception_propagates_by_default():
    proposer = LemmaProposer(FlakyEngine(), tries=2)
    with pytest.raises(RuntimeError, match="backend failed"):
        proposer.propose(STMT, "main_thm")
