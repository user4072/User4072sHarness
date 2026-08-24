"""Tests for the proving topology state machine."""

from __future__ import annotations

from ach.proving.states import ProofState, ProofStateMachine


def test_initial_state_is_solo_with_trivial_path():
    sm = ProofStateMachine()
    assert sm.path() == ["solo"]
    assert not sm.resolved
    assert sm.level() == 1  # solo sampling is tier-1 organization


def test_full_hard_theorem_path():
    sm = ProofStateMachine()
    sm.begin_decomposition(node_id="root", depth=0, width=2, merged=0)
    sm.begin_compose(node_id="root", premises=2)
    sm.resolve("kernel_verified")
    assert sm.path() == ["solo", "decomposition", "compose", "resolve"]
    assert sm.resolved and sm.resolve_reason == "kernel_verified"
    assert sm.level() == 2
    report = sm.report()
    assert [t["reason"] for t in report["transitions"]] == [
        "decompose",
        "assemble",
        "kernel_verified",
    ]
    assert report["guards"] == []
    # The decompose signal carries its evidence.
    first = report["transitions"][0]
    assert first["signal"] == {
        "node_id": "root",
        "depth": 0,
        "width": 2,
        "merged": 0,
    }


def test_replan_enters_same_state_with_replan_reason():
    sm = ProofStateMachine()
    sm.begin_decomposition(node_id="root.c1", depth=1, width=1, merged=0)
    transition = sm.transitions[-1]
    assert transition.reason == "replan"
    assert sm.state is ProofState.DECOMPOSITION


def test_skill_run_is_tier_zero():
    sm = ProofStateMachine()
    sm.begin_skill(key="k")
    sm.resolve("skill_reused")
    assert sm.level() == 0
    assert sm.path() == ["solo", "skill", "resolve"]


def test_guard_counts_without_transitioning():
    sm = ProofStateMachine()
    before = len(sm.transitions)
    sm.guard("decompose", "root")
    sm.guard("node_sample")
    assert len(sm.transitions) == before  # guards are not transitions
    assert sm.state is ProofState.SOLO
    assert sm.report()["guards"] == ["decompose:root", "node_sample"]


def test_resolve_is_terminal():
    sm = ProofStateMachine()
    sm.resolve("unsolved")
    assert sm.begin_skill() is None
    assert sm.begin_decomposition(node_id="r", depth=0, width=1, merged=0) is None
    assert sm.resolve("again") is None  # idempotent
    assert len(sm.transitions) == 1
    assert sm.state is ProofState.RESOLVE


def test_max_transitions_caps_growth_but_not_resolution():
    sm = ProofStateMachine(max_transitions=2)
    sm.begin_decomposition(node_id="r", depth=0, width=1, merged=0)
    sm.begin_compose(node_id="r", premises=1)
    assert sm.begin_compose(node_id="r", premises=1) is None
    # The cap blocks structure, never the honest ending.
    assert sm.resolve("unsolved") is not None
    assert sm.path()[-1] == "resolve"
