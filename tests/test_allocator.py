"""Gap #2: Section 19 energy allocator — estimation, margins, harness wiring.

Every numeric assertion here is hand-derived from the design formulas:

    p_hat(node)  = (prior_a + successes)
                   / (prior_a + prior_b + successes + failures + local_failures)
    credit(n)    = beta * value / max(1, n)
    dE_sample    = alpha*sample_cost - p_hat * credit
    q            = min(1, child_boost * p_hat)   a child's per-sample success
    per_child    = 1 - (1 - q) ** spc           window success
    E            = per_child / q                expected window spend
                   (q -> 0 is spc, q -> 1 is 1)
    dE_decompose = alpha*plan_cost + gamma
                   + alpha*sample_cost * (width + per_child ** width) * E
                   + delta*width - per_child ** width * assembly_p * credit
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from ach.proving.allocator import Decision, EnergyAllocator
from tests.test_proof_harness import (
    CTX,
    PLAN_REPLY,
    STMT,
    RouterEngine,
    ScriptedVerifier,
    _harness,
)


# -- estimation --------------------------------------------------------------


def test_prior_mean_is_half():
    alloc = EnergyAllocator()
    assert alloc.p_hat("root") == pytest.approx(0.5)
    assert alloc.p_hat("any_unseen_node") == pytest.approx(0.5)


def test_run_counts_persist_across_theorems():
    alloc = EnergyAllocator()
    alloc.begin_theorem("t1")
    alloc.observe("root", True)
    alloc.observe("root", True)
    alloc.observe("root", False)
    alloc.begin_theorem("t2")
    # Node-local failures clear per theorem; run counts self-organize across
    # the task distribution and survive.
    assert alloc.node_failures == {}
    assert alloc.successes == 2
    assert alloc.failures == 1
    assert alloc.p_hat("root") == pytest.approx(4 / 7)
    alloc.observe("n", True)
    assert alloc.p_hat("n") == pytest.approx(5 / 8)


def test_local_failures_are_double_weighted():
    alloc = EnergyAllocator()
    alloc.observe("n1", False)
    alloc.observe("n1", False)
    # Global view: prior 2 / (4 + 2 failures)...
    assert alloc.p_hat("other") == pytest.approx(2 / 6)
    # ...but n1 itself is penalized twice over: 2 / (4 + 2 + 2 local).
    assert alloc.p_hat("n1") == pytest.approx(2 / 8)


def test_failed_then_succeeded_node_keeps_local_penalty():
    alloc = EnergyAllocator()
    alloc.observe("n1", False)
    alloc.observe("n1", True)
    assert alloc.p_hat("n1") == pytest.approx(3 / 7)  # the failure lingers
    assert alloc.p_hat("other") == pytest.approx(3 / 6)


# -- marginal energies --------------------------------------------------------


def test_midrun_decompose_margin_matches_design():
    # The design's worked example: p-hat 0.5 saturates child_boost (q = 1),
    # so every window is expected to cost one sample and succeed. The
    # package (width 2 children + assembly) spends 3 expected samples plus
    # the plan call against 0.7*24 credit: dE = 5 - 16.8 = -11.8.
    alloc = EnergyAllocator()
    d = alloc.decide(can_decompose=True, width=2, samples_per_child=4, node_count=1)
    assert d.action == "decompose"
    assert d.margins["decompose"] == pytest.approx(-11.8)
    assert d.margins["prune"] == 0.0
    assert d.reason == "negative_margin"


def test_early_hard_theorem_refuses_structure():
    # Eight root failures: p-hat = 2/20 = 0.1, so q = 0.2. A 4-sample child
    # window succeeds with probability 1 - 0.8**4 = 0.5904 and is expected
    # to cost 0.5904 / 0.2 = 2.952 samples. The package spends
    # (2 + 0.5904**2) * 2.952 = 6.933 expected samples plus the plan call
    # against 0.5904**2 * 0.7 * 24 = 5.856 credit: structure is not worth
    # buying yet.
    alloc = EnergyAllocator()
    for _ in range(8):
        alloc.observe("root", False)
    d = alloc.decide(
        can_decompose=True, node_id="root", width=2, samples_per_child=4, node_count=1
    )
    assert d.action == "prune"
    assert d.reason == "no_negative_margin"
    assert d.margins["decompose"] == pytest.approx(
        1 + 1 + (2 + 0.5904 ** 2) * 2.952 - (0.5904 ** 2 * 0.7) * 24
    )


def test_sample_margin_threshold_and_boundary():
    alloc = EnergyAllocator()
    for _ in range(21):
        alloc.observe("n1", False)
    # p-hat = 2/46: one more sample still buys more credit than it costs.
    assert alloc.decide(can_sample=True, node_id="n1", node_count=1).action == "sample"
    alloc.observe("n1", False)
    # p-hat = 2/48: marginal energy is exactly zero -> not negative -> prune.
    d = alloc.decide(can_sample=True, node_id="n1", node_count=1)
    assert d.action == "prune"
    assert d.margins["sample"] == pytest.approx(0.0)
    assert d.reason == "no_negative_margin"


def test_budget_excludes_unaffordable_actions():
    alloc = EnergyAllocator()
    # A sample costs 1 and the decompose upfront purchase is the plan call
    # plus one child sample (2); neither fits in a pool with 0.5 left, so
    # only the null action remains.
    d = alloc.decide(
        can_sample=True,
        can_decompose=True,
        width=2,
        samples_per_child=4,
        node_count=1,
        budget_left=0.5,
    )
    assert d.action == "prune"
    assert d.reason == "budget"
    assert d.margins == {"prune": 0.0}
    # Offered-but-unaffordable actions are named in the log entry, so a
    # budget refusal is attributable instead of silent.
    entry = alloc.report()["decisions"][0]
    assert entry["excluded_budget"] == ["sample", "decompose"]


def test_no_actions_offered_is_prune():
    alloc = EnergyAllocator()
    d = alloc.decide(can_sample=False, can_decompose=False)
    assert d.action == "prune"
    assert d.reason == "no_action"


def test_gamma_and_delta_enter_the_decompose_margin():
    base = EnergyAllocator()
    richer = EnergyAllocator(gamma=2.0, delta=1.0)
    kwargs = dict(can_decompose=True, width=3, samples_per_child=2, node_count=1)
    d_base = base.decide(**kwargs)
    d_rich = richer.decide(**kwargs)
    # One extra broadcast unit (gamma 1 -> 2) plus width * delta (3 * 1).
    assert d_rich.margins["decompose"] == pytest.approx(
        d_base.margins["decompose"] + 1.0 + 3.0
    )


def test_child_boost_caps_at_one():
    alloc = EnergyAllocator(prior_alpha=10.0, prior_beta=2.0)  # p-hat 10/12
    d = alloc.decide(can_decompose=True, width=2, samples_per_child=1, node_count=1)
    # boost * p-hat > 1 caps at 1, so p_d is exactly assembly_p.
    assert d.margins["decompose"] == pytest.approx(1 + 1 + 3 - 0.7 * 24)


# -- validation and reporting --------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(alpha=-1.0),
        dict(prior_alpha=0.0),
        dict(prior_beta=-1.0),
        dict(child_boost=0.0),
        dict(assembly_p=1.5),
        dict(value=-1.0),
    ],
)
def test_constructor_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        EnergyAllocator(**kwargs)


def test_decide_rejects_bad_context():
    alloc = EnergyAllocator()
    with pytest.raises(ValueError):
        alloc.decide(can_decompose=True, width=0)
    with pytest.raises(ValueError):
        alloc.decide(can_sample=True, node_count=0)
    with pytest.raises(ValueError):
        alloc.decide(can_decompose=True, samples_per_child=-1)


def test_decision_log_and_report():
    alloc = EnergyAllocator()
    alloc.begin_theorem("t9")
    alloc.decide(can_decompose=True, width=2, samples_per_child=4, node_count=1)
    alloc.observe("root", False)
    report = alloc.report()
    assert report["task_id"] == "t9"
    assert report["successes"] == 0
    assert report["failures"] == 1
    # Run-level p-hat excludes the node-local penalty...
    assert report["p_hat"] == pytest.approx(2 / 5, abs=1e-4)
    # ...which the per-node snapshot carries: 2 / (4 + 1 + 1).
    assert report["node_p_hats"] == {"root": pytest.approx(2 / 6, abs=1e-4)}
    assert len(report["decisions"]) == 1
    entry = report["decisions"][0]
    assert entry["action"] == "decompose"
    assert entry["node_id"] == "root"
    assert entry["width"] == 2
    assert entry["budget_left"] is None  # unbounded context
    # Per-theorem log clears on the next theorem; run counts do not.
    alloc.begin_theorem("t10")
    assert alloc.report()["decisions"] == []
    assert alloc.report()["failures"] == 1


def test_decision_dataclass_is_frozen():
    decision = EnergyAllocator().decide(can_sample=True, node_count=1)
    assert isinstance(decision, Decision)
    with pytest.raises(FrozenInstanceError):
        decision.action = "prune"


# -- harness integration -------------------------------------------------------


def test_harness_without_allocator_reports_none():
    engine = RouterEngine([], ["\n  exact GOODMARK"])
    verifier = ScriptedVerifier(lambda code: "GOODMARK" in code)
    record = _harness(engine, verifier).solve(context=CTX, statement=STMT)
    assert record["allocator"] is None


def test_allocator_refuses_planner_on_hard_start():
    # Fresh allocator, two flat failures: p-hat(root) = 2/8 = 0.25, so
    # q = 0.5. A 2-sample child window succeeds with probability 0.75 and
    # costs 1.5 expected samples; the package spends
    # (4 + 0.75**4) * 1.5 = 6.475 plus the plan call against
    # 0.75**4 * 0.7 * 24 = 5.316 credit, so the root decompose margin is
    # +3.159 — the planner is never even consulted.
    engine = RouterEngine([PLAN_REPLY], ["bad", "bad2", "\n  exact GOODMARK"])
    verifier = ScriptedVerifier(lambda code: "GOODMARK" in code)
    record = _harness(
        engine, verifier, allocator=EnergyAllocator()
    ).solve(context=CTX, statement=STMT)
    assert engine.planner_calls == 0
    assert record["samples"] == 2  # the flat stream only
    assert record["structure"] == "sampling"
    assert all(not value for value in record["outcomes"].values())
    assert record["states"]["guards"] == ["energy_refused:root"]
    decisions = record["allocator"]["decisions"]
    assert len(decisions) == 1
    assert decisions[0]["action"] == "prune"
    assert decisions[0]["reason"] == "no_negative_margin"
    assert decisions[0]["margins"]["decompose"] == pytest.approx(3.159)
    assert decisions[0]["budget_left"] == 22.0  # 24 minus the flat window


def test_allocator_allows_structure_and_run_matches_fixed_policy():
    # Six primed successes keep p-hat high enough that the theorem the fixed
    # policy repairs is repaired *identically* under the allocator: when
    # every margin is negative the policy layer changes nothing observable.
    engine = RouterEngine(
        [PLAN_REPLY],
        [
            "bad",
            "bad2",
            "\n  exact GOODMARK",  # child c1
            "\n  exact GOODMARK",  # child c2
            "\n  exact GOODMARK",  # root assembly
        ],
    )
    verifier = ScriptedVerifier(lambda code: "GOODMARK" in code)
    alloc = EnergyAllocator()
    for _ in range(6):
        alloc.observe("earlier_task", True)
    record = _harness(engine, verifier, allocator=alloc).solve(
        context=CTX, statement=STMT, theorem_name="main_thm"
    )
    # Identical run shape to the fixed policy.
    assert record["outcomes"]["D"] is True
    assert record["structure"] == "decomposition"
    assert record["plan_calls"] == 1
    assert record["samples"] == 5
    assert record["budget_spent"] == pytest.approx(6.0)
    # Every structural purchase was gated, in order.
    actions = [d["action"] for d in record["allocator"]["decisions"]]
    assert actions == ["decompose", "sample", "sample", "sample"]
    nodes = {d["node_id"] for d in record["allocator"]["decisions"]}
    assert nodes == {"root", "root.c1", "root.c2"}
    # Observations: 2 flat failures, then c1, c2, and assembly successes.
    assert record["allocator"]["successes"] == 9  # 6 primed + 3 live
    assert record["allocator"]["failures"] == 2


def test_replay_stream_trains_allocator_without_decisions():
    engine = RouterEngine([], [])
    verifier = ScriptedVerifier(lambda code: True)
    alloc = EnergyAllocator()
    record = _harness(engine, verifier, k_direct=2, allocator=alloc).solve(
        context=CTX,
        statement=STMT,
        replay_direct=[False, True],
        replay_proof_text="\n  exact GOODMARK",
    )
    assert record["outcomes"]["D"] is True
    assert record["structure"] == "sampling"
    # The paired replay stream is observation-only: it trains the estimate
    # but asks for no decision.
    assert record["allocator"]["decisions"] == []
    assert record["allocator"]["successes"] == 1
    assert record["allocator"]["failures"] == 1
    assert record["allocator"]["node_p_hats"] == {
        "root": pytest.approx(3 / 7, abs=1e-4)
    }


def test_allocator_refuses_deep_escalation_under_unbounded_depth():
    """Adaptive depth is energy-bounded, not merely arithmetic-bounded.

    Six primed successes keep the root split cheap: p-hat(root) = 8/14
    saturates child_boost (q = 1), so the root decompose margin is
    1 + 1 + 5 - 0.7*24 = -9.8 and the first level is bought. Both child
    windows then fail both of their samples. The depth-1 replan on the
    first child still sees saturated q (p-hat 8/16 = 0.5) but the credit
    has fallen to 24/3 as the DAG grew: margin 1 + 1 + 4 - 0.7*8 = +0.4,
    refused. The second child is worse — p-hat 8/18, q = 8/9, margin
    +1.009 — so the allocator prunes exactly where no fixed cap exists.
    """
    engine = RouterEngine(
        [PLAN_REPLY],
        ["bad", "bad2", "fa", "fb", "fc", "fd"],
    )
    verifier = ScriptedVerifier(lambda code: False)
    alloc = EnergyAllocator()
    for _ in range(6):
        alloc.observe("earlier_task", True)
    record = _harness(
        engine, verifier, allocator=alloc, max_depth=None
    ).solve(context=CTX, statement=STMT, theorem_name="main_thm")
    decisions = record["allocator"]["decisions"]
    assert [d["action"] for d in decisions] == [
        "decompose", "sample", "sample", "prune",
        "sample", "sample", "prune",
    ]
    # The root split was cheap (saturated child_boost)...
    assert decisions[0]["margins"]["decompose"] == pytest.approx(-9.8)
    # ...and both depth-1 escalations were not: credit fell to 24/3 as
    # the DAG grew, and p-hat fell with each child's own failures.
    assert decisions[3]["node_id"] == "root.c1"
    assert decisions[3]["reason"] == "no_negative_margin"
    assert decisions[3]["margins"]["decompose"] == pytest.approx(0.4)
    assert decisions[6]["node_id"] == "root.c2"
    assert decisions[6]["reason"] == "no_negative_margin"
    assert decisions[6]["margins"]["decompose"] == pytest.approx(1.0087)
    assert record["states"]["guards"] == [
        "energy_refused:root.c1",
        "energy_refused:root.c2",
    ]
    assert engine.planner_calls == 1
    assert record["plan_calls"] == 1
    assert record["samples"] == 6  # 2 flat + the two 2-sample child windows
    assert record["budget_spent"] == pytest.approx(7.0)
    assert record["structure"] == "decomposition"
    assert record["outcomes"]["D"] is False
    assert record["allocator"]["successes"] == 6  # primed, none live
    assert record["allocator"]["failures"] == 6  # 2 direct + 4 child


def test_root_package_is_affordable_after_flat_failure():
    """The pilot-D degeneration, as a unit-level regression.

    Eight flat failures leave 16 of 24 budget. The old lump-sum
    affordability check priced the whole layer (plan + width*spc + 1
    samples) up front and silently refused it for budget even though the
    harness's incremental mechanics could buy it piece by piece.
    Affordability is now the minimal live purchase (the plan call plus
    one child sample), so the decision falls to the margin — where it
    is honestly refused while flat evidence says the goal is far.
    """
    alloc = EnergyAllocator()
    for _ in range(8):
        alloc.observe("root", False)
    d = alloc.decide(
        can_decompose=True,
        node_id="root",
        width=4,
        samples_per_child=4,
        node_count=1,
        budget_left=16.0,
    )
    assert d.action == "prune"
    assert d.reason == "no_negative_margin"
    assert "decompose" in d.margins  # considered, priced, refused
    # The same state one step from the pool floor: the plan call plus one
    # child sample no longer fits, and the refusal is attributable.
    d = alloc.decide(
        can_decompose=True,
        node_id="root",
        width=4,
        samples_per_child=4,
        node_count=1,
        budget_left=1.5,
    )
    assert d.action == "prune"
    assert d.reason == "budget"
    assert d.margins == {"prune": 0.0}
    assert alloc.report()["decisions"][-1]["excluded_budget"] == ["decompose"]
