"""v21 policy arithmetic and observation/calibration boundaries; no models."""

import copy
import json

import pytest

from ach.proving.stage_allocator import StageAllocator


def choose(allocator, **overrides):
    inputs = dict(budget_left=24.0, width=4, node_samples=1, planner_tries=1)
    inputs.update(overrides)
    return allocator.choose(**inputs)


def test_prior_sample_and_stop_confidence_trade():
    allocator = StageAllocator()
    before = allocator.report()
    decision = choose(allocator)
    assert decision["action"] == "sample"
    assert decision["width"] == 1
    assert decision["reserved_cost"] == 1
    assert decision["margins"]["sample"] == -11
    assert decision["estimates"] == dict.fromkeys(
        ("direct", "planner", "child", "assembly"), 0.5
    )
    assert choose(allocator, node_samples=13)["action"] == "stop"
    assert choose(allocator, budget_left=0)["margins"] == {"stop": 0}
    assert allocator.report() == before
    json.dumps(decision, allow_nan=False)


def test_prior_decomposes_when_continuation_disabled():
    decision = choose(StageAllocator(), continuation_samples=0)
    assert decision["action"] == "decompose"
    assert decision["width"] == 2
    assert decision["reserved_cost"] == 4
    assert decision["margins"]["decompose:2"] == -0.5
    assert "sample" not in decision["margins"]


def test_stage_learning_can_prefer_decomposition_over_sampling():
    allocator = StageAllocator()
    for _ in range(20):
        allocator.observe("direct", False)
        for stage in ("planner", "child", "assembly"):
            allocator.observe(stage, True)
    decision = choose(allocator)
    assert decision["action"] == "decompose"
    assert decision["margins"]["decompose:2"] < decision["margins"]["sample"]
    assert decision["estimates"]["direct"] == pytest.approx(1 / 22)
    assert decision["estimates"]["child"] == pytest.approx(21 / 22)


def test_paid_windows_not_samples_and_planner_is_per_proposal():
    allocator = StageAllocator()
    allocator.observe("direct", False)
    allocator.observe("child", True)
    allocator.observe("planner", False)
    allocator.observe("planner", True)
    decision = choose(allocator, node_samples=3, planner_tries=2)
    assert decision["margins"]["sample"] == pytest.approx(3 - 24 / 3)
    gain = 0.5 * (1 - (1 - 2 / 3) ** 2) * 0.5
    assert decision["margins"]["decompose:2"] == pytest.approx(11 - 24 * gain)
    assert allocator.report()["counts"]["planner"] == {"successes": 1, "failures": 1}
    assert allocator.report()["counts"]["assembly"] == {"successes": 0, "failures": 0}


def test_full_reserve_and_affordable_widths_only():
    allocator = StageAllocator(value=200, sample_cost=2, plan_cost=3)
    decision = choose(
        allocator,
        budget_left=22,
        node_samples=2,
        planner_tries=2,
        continuation_samples=0,
    )
    assert decision["reserved_cost"] == 22
    assert decision["width"] == 3
    assert set(decision["margins"]) == {"stop", "decompose:2", "decompose:3"}
    stopped = choose(
        allocator,
        budget_left=17.999,
        node_samples=2,
        planner_tries=2,
        continuation_samples=0,
    )
    assert stopped["action"] == "stop"
    assert stopped["width"] == 0
    assert stopped["reserved_cost"] == 0


def test_disabled_decomposition_and_width_one():
    for overrides in ({"can_decompose": False}, {"width": 1}):
        decision = choose(StageAllocator(), continuation_samples=0, **overrides)
        assert decision["margins"] == {"stop": 0}


def test_ties_stop_then_sample_then_smallest_width():
    assert choose(StageAllocator(value=2))["action"] == "stop"
    allocator = StageAllocator(value=48)
    for _ in range(6):
        allocator.observe("direct", False)
    decision = choose(allocator, width=2)
    assert decision["margins"]["sample"] == decision["margins"]["decompose:2"]
    assert decision["action"] == "sample"
    decision = choose(StageAllocator(value=32), continuation_samples=0)
    assert decision["margins"]["decompose:2"] == decision["margins"]["decompose:3"]
    assert decision["width"] == 2


def test_round_trip_and_detached_snapshots():
    allocator = StageAllocator(31, 2, 3, 0.5, 1.5)
    allocator.observe("child", True)
    allocator.observe("assembly", False)
    report = json.loads(json.dumps(allocator.report(), allow_nan=False))
    restored = StageAllocator.from_report(report)
    assert restored.report() == report
    assert choose(restored) == choose(allocator)
    report["counts"]["child"]["successes"] = 100
    report["parameters"]["value"] = 1
    assert restored.report() == allocator.report()
    decision = choose(restored)
    decision["config"]["value"] = 99
    assert restored.report() == allocator.report()


@pytest.mark.parametrize("stage", ["unknown", "DIRECT", None, [], 1])
def test_invalid_stage_does_not_train(stage):
    allocator = StageAllocator()
    before = allocator.report()
    with pytest.raises(ValueError):
        allocator.observe(stage, True)
    assert allocator.report() == before


@pytest.mark.parametrize("success", [0, 1, None, "true", [], 0.5])
def test_only_bool_observations(success):
    allocator = StageAllocator()
    before = allocator.report()
    with pytest.raises(ValueError):
        allocator.observe("direct", success)
    assert allocator.report() == before


@pytest.mark.parametrize(
    "parameter",
    [
        "value",
        "prior_success",
        "prior_failure",
        "sample_cost",
        "plan_cost",
    ],
)
@pytest.mark.parametrize("bad", [0, -1, True, "1", None, float("nan"), float("inf")])
def test_invalid_parameters(parameter, bad):
    with pytest.raises(ValueError):
        StageAllocator(**{parameter: bad})


@pytest.mark.parametrize(
    "overrides",
    [
        {"budget_left": -1},
        {"budget_left": float("inf")},
        {"budget_left": float("nan")},
        {"budget_left": True},
        {"width": 0},
        {"width": 2.0},
        {"width": True},
        {"node_samples": 0},
        {"node_samples": 1.5},
        {"planner_tries": 0},
        {"planner_tries": False},
        {"can_decompose": 1},
        {"continuation_samples": -1},
        {"continuation_samples": True},
        {"continuation_samples": 2},
    ],
)
def test_invalid_choices(overrides):
    with pytest.raises(ValueError):
        choose(StageAllocator(), **overrides)


def test_strict_report_validation():
    original = StageAllocator().report()
    bad_reports = [None, [], {}, {**original, "extra": 1}]
    for version in (True, 2, "1"):
        bad_reports.append({**original, "version": version})
    for key in original:
        report = copy.deepcopy(original)
        del report[key]
        bad_reports.append(report)
    for bad in (-1, True, 1.5, "0", float("inf")):
        report = copy.deepcopy(original)
        report["counts"]["direct"]["successes"] = bad
        bad_reports.append(report)
    for location in ("parameters", "counts"):
        report = copy.deepcopy(original)
        report[location]["extra"] = 0
        bad_reports.append(report)
    report = copy.deepcopy(original)
    report["counts"]["direct"]["extra"] = 0
    bad_reports.append(report)
    report = copy.deepcopy(original)
    report["parameters"]["value"] = float("nan")
    bad_reports.append(report)
    for report in bad_reports:
        with pytest.raises(ValueError):
            StageAllocator.from_report(report)


def test_large_finite_priors_remain_json_safe():
    allocator = StageAllocator(prior_success=1e308, prior_failure=1e308)
    decision = choose(allocator)
    assert decision["estimates"]["direct"] == 0.5
    json.dumps(decision, allow_nan=False)
