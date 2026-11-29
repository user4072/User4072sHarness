"""Bounded cold-start exploration with scripted inference, no external services."""
import json
from types import SimpleNamespace

import pytest

from ach.proving.pilot import PilotHarness
from ach.proving.stage_allocator import StageAllocator
from ach.proving.trace import EventTrace


class Engine:
    def __init__(self, admit=False):
        self.calls = []
        self.admit = admit

    def infer(self, prompt, **kwargs):
        self.calls.append(prompt)
        text = "\n  fail"
        if "-- Plan: first prove" in prompt:
            text = json.dumps({"lemmas": ["theorem aux : 1 = 1 := by rfl"] if self.admit else []})
        return SimpleNamespace(text=text, stats=SimpleNamespace(total_tokens=10))


class Verifier:
    def check(self, code):
        return SimpleNamespace(verified=False, errors=["rejected"])


def run(allocator, *, explore=3, budget=24, depth=None, policy="adaptive", admit=False):
    engine, trace = Engine(admit), EventTrace()
    record = PilotHarness(engine, Verifier(), policy=policy, stage_allocator=allocator,
                        exploration_proposals=explore, total_budget=budget,
                        max_depth=depth, k_direct=4, node_samples=4, trace=trace).solve(
                            context="", statement="theorem main : 3 = 3 := by",
                            replay_direct=[False] * 4)
    return record, engine, trace


def test_cold_start_purchases_smallest_package_from_existing_budget():
    record, engine, trace = run(StageAllocator())
    decision = next(e["decision"] for e in trace.events if e["event"] == "allocation_decision")
    assert decision["action"] == "decompose"
    assert decision["reason"] == "cold_start_exploration"
    assert decision["greedy_action"] == "sample"
    assert decision["margins"]["decompose:2"] > 0
    assert decision["width"] == 2 and decision["reserved_cost"] == 13
    assert record["plan_calls"] == 1
    assert record["budget_spent"] == len(engine.calls) + 4 <= 24
    assert record["pilot"]["exploration_purchases"] == 1
    assert record["stage_allocator"]["counts"]["planner"]["failures"] == 1


def test_cap_survives_restoration_and_refuses_fourth_forced_purchase():
    allocator = StageAllocator()
    for _ in range(3):
        record, _, _ = run(allocator)
        assert record["pilot"]["exploration_purchases"] == 1
        allocator = StageAllocator.from_report(record["stage_allocator"])
    record, engine, trace = run(allocator)
    assert record["plan_calls"] == 0
    assert record["pilot"]["exploration_purchases"] == 0
    assert not engine.calls  # accumulated failed direct windows now price STOP
    assert next(e["decision"]["action"] for e in trace.events
                if e["event"] == "allocation_decision") == "stop"


@pytest.mark.parametrize("kwargs", [{"budget": 16}, {"depth": 0}, {"explore": 0}, {"policy": "flat"}])
def test_exploration_respects_affordability_depth_and_opt_out(kwargs):
    record, _, _ = run(StageAllocator(), **kwargs)
    assert record["plan_calls"] == 0
    assert record["pilot"]["exploration_purchases"] == 0


def test_fixed_policy_is_not_labelled_exploration():
    record, _, trace = run(StageAllocator(), policy="fixed")
    assert record["plan_calls"] == 1
    assert record["pilot"]["exploration_purchases"] == 0
    assert all(e["decision"]["reason"] != "cold_start_exploration"
               for e in trace.events if e["event"] == "allocation_decision")


def test_successful_prefix_never_explores():
    engine = Engine()
    record = PilotHarness(engine, Verifier(), exploration_proposals=3,
                        k_direct=4, node_samples=4).solve(
                            context="", statement="theorem main : True := by",
                            replay_direct=[True], replay_proof_text=" trivial")
    assert not engine.calls and record["pilot"]["exploration_purchases"] == 0


def test_exploration_collects_child_evidence_without_forcing_deep_splits():
    record, _, trace = run(StageAllocator(), admit=True)
    assert len(record["dag"]["nodes"]) == 2
    assert record["stage_allocator"]["counts"]["child"]["failures"] == 1
    forced = [e for e in trace.events if e["event"] == "allocation_decision"
              and e["decision"]["reason"] == "cold_start_exploration"]
    assert len(forced) == 1 and forced[0]["node_id"] == "root"


@pytest.mark.parametrize("cap", [-1, 1.5, True])
def test_invalid_cap_is_rejected(cap):
    with pytest.raises(ValueError, match="exploration_proposals"):
        PilotHarness(Engine(), Verifier(), exploration_proposals=cap)
