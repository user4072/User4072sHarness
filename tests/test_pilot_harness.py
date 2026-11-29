"""Runtime tests using real v21 orchestration with scripted inference/checks."""

import json
from types import SimpleNamespace

import pytest

from ach.proving.decomposer import LemmaProposer
from ach.proving.pilot import PilotHarness
from ach.proving.stage_allocator import StageAllocator
from ach.proving.trace import EventTrace
from experiments import pilot_minif2f as pilot
from experiments.benchmarks.minif2f import MiniF2FTask


class Engine:
    def __init__(self):
        self.calls = []

    def infer(self, prompt, **kwargs):
        self.calls.append(prompt)
        if "-- Plan: first prove" in prompt:
            text = '{"lemmas": ["theorem a : 1 = 1 := by rfl", "theorem b : 2 = 2 := by rfl"]}'
        else:
            text = "\n  fail"
        return SimpleNamespace(text=text, stats=SimpleNamespace(total_tokens=10))


class Verifier:
    def check(self, code):
        return SimpleNamespace(verified=False, errors=["rejected"])


def test_fixed_package_preserves_sibling_budget():
    engine = Engine()
    harness = PilotHarness(
        engine, Verifier(), policy="fixed", total_budget=9,
        k_direct=2, node_samples=2, max_width=2,
        proposer=LemmaProposer(engine, max_width=2, tries=1),
    )
    result = harness.solve(context="", statement="theorem main : 3 = 3 := by")
    # Prefix 2 + planner 1 + both child windows 4. No proved child:
    # assembly reservation is released, leaving one root continuation window.
    assert result["budget_spent"] == 9
    assert len(engine.calls) == 9
    nodes = {n["id"]: n for n in result["dag"]["nodes"]}
    assert nodes["root.c1"]["samples_spent"] == 2
    assert nodes["root.c2"]["samples_spent"] == 2
    assert result["plan_calls"] == 1
    assert result["tokens"] == 90
    assert result["stage_allocator"]["counts"]["child"]["failures"] == 2
    assert result["stage_allocator"]["counts"]["assembly"]["failures"] == 0


@pytest.mark.parametrize("policy", ["flat", "fixed", "adaptive"])
def test_replay_success_is_logically_charged_without_inference(policy):
    engine = Engine()
    result = PilotHarness(engine, Verifier(), policy=policy, k_direct=2, node_samples=2).solve(
        context="", statement="theorem main : True := by", replay_direct=[False, True],
        replay_proof_text="\n  trivial")
    assert result["outcomes"]["D"]
    assert result["accepted_completion"] == "\n  trivial"
    assert result["budget_spent"] == result["samples"] == 2
    assert result["tokens"] == sum(result["pilot"]["stage_calls"].values()) == 0
    assert not engine.calls
    assert result["stage_allocator"]["counts"]["direct"]["successes"] == 1


@pytest.mark.parametrize("replay,proof", [([], None), ([False], None), ([1], "x"),
                                        ([True, False], "x"), ([True], None)])
def test_invalid_replay_refused_before_inference(replay, proof):
    engine = Engine()
    with pytest.raises(ValueError):
        PilotHarness(engine, Verifier(), k_direct=2, node_samples=2).solve(
            context="", statement="theorem main : True := by",
            replay_direct=replay, replay_proof_text=proof)
    assert not engine.calls


class BodyVerifier:
    def __init__(self, assemble=False):
        self.assemble = assemble

    def check(self, code):
        # "main :" cannot match the renamed children (main_aux1 : ...).
        ok = "main :" not in code or (self.assemble and "main_aux" in code)
        return SimpleNamespace(verified=ok, errors=[] if ok else ["rejected"])


def test_free_bodies_do_not_train_paid_child_estimator():
    result = PilotHarness(Engine(), BodyVerifier(assemble=True), policy="fixed",
                        total_budget=9, k_direct=2, node_samples=2, max_width=2).solve(
                            context="", statement="theorem main : 3 = 3 := by")
    assert result["outcomes"]["D"]
    assert "main_aux" in result["accepted_completion"]
    assert result["budget_spent"] == 4  # prefix + planner + assembly
    assert result["stage_allocator"]["counts"]["child"] == {"successes": 0, "failures": 0}
    assert result["stage_allocator"]["counts"]["assembly"]["successes"] == 1
    assert result["pilot"]["stage_tokens"] == {"direct": 20, "planner": 10, "child": 0, "assembly": 10}


def test_flat_continuation_after_assembly_omits_premises():
    engine = Engine()
    result = PilotHarness(engine, BodyVerifier(), policy="fixed", total_budget=9,
                        k_direct=2, node_samples=2, max_width=2).solve(
                            context="", statement="theorem main : 3 = 3 := by")
    assert result["stage_allocator"]["counts"]["assembly"]["failures"] == 1
    assert result["stage_allocator"]["counts"]["direct"]["failures"] == 3
    assert "main_aux" not in engine.calls[-1]


@pytest.mark.parametrize("cost", [1, 2])
def test_all_planner_retries_paid_inside_full_reserve(cost):
    class EmptyPlanner(Engine):
        def infer(self, prompt, **kwargs):
            self.calls.append(prompt)
            return SimpleNamespace(text='{"lemmas": []}', stats=SimpleNamespace(total_tokens=10))

    engine = EmptyPlanner()
    result = PilotHarness(engine, Verifier(), policy="fixed", total_budget=8 + 3 * cost,
                        k_direct=2, node_samples=2, max_width=2, plan_cost=cost,
                        proposer=LemmaProposer(engine, tries=3)).solve(
                            context="", statement="theorem main : 3 = 3 := by")
    assert result["plan_calls"] == 3
    assert result["budget_spent"] == 8 + 3 * cost
    assert result["tokens"] == 110
    assert result["stage_allocator"]["counts"]["planner"]["failures"] == 1


def test_adaptive_can_buy_with_explicit_favorable_stage_evidence():
    allocator = StageAllocator(value=24)
    for _ in range(100):
        allocator.observe("direct", False)
        for stage in ("planner", "child", "assembly"):
            allocator.observe(stage, True)
    result = PilotHarness(Engine(), BodyVerifier(assemble=True), stage_allocator=allocator,
                        k_direct=2, node_samples=2, max_width=2).solve(
                            context="", statement="theorem main : 3 = 3 := by")
    assert result["outcomes"]["D"] and result["plan_calls"] == 1


def test_cold_adaptive_does_not_force_structure():
    result = PilotHarness(Engine(), Verifier(), k_direct=4, node_samples=4).solve(
        context="", statement="theorem main : 3 = 3 := by")
    assert result["plan_calls"] == 0
    assert result["budget_spent"] < 24


def test_recursive_depth_preserves_ancestor_and_sibling_windows():
    class DeepEngine(Engine):
        def infer(self, prompt, **kwargs):
            self.calls.append(prompt)
            if "-- Plan: first prove" in prompt:
                lemmas = (["theorem a (x y z : Nat) : x + y + z = z + y + x := by fail",
                           "theorem b : 8 = 8 := by fail"]
                          if "outermost goal" not in prompt else
                          ["theorem a : 1 = 1 := by rfl", "theorem b : 2 = 2 := by rfl"])
                text = json.dumps({"lemmas": lemmas})
            else:
                text = "\n  fail"
            return SimpleNamespace(text=text, stats=SimpleNamespace(total_tokens=10))

    trace = EventTrace()
    result = PilotHarness(DeepEngine(), Verifier(), policy="fixed", total_budget=20,
                        k_direct=2, node_samples=2, max_width=2, trace=trace).solve(
                            context="", statement="theorem main : 3 = 3 := by")
    nodes = result["dag"]["nodes"]
    assert max(n["depth"] for n in nodes) == 2
    assert next(n for n in nodes if n["id"] == "root.c2")["samples_spent"] == 2
    assert result["budget_spent"] <= 20
    nested = [e for e in trace.events if e["event"] == "package_reserved" and e["node_id"] != "root"]
    assert nested and nested[0]["held_cost"] >= 10
    for e in trace.events:
        if e["event"] == "allocation_decision":
            assert e["decision"]["reserved_cost"] <= e["decision"]["config"]["budget_left"]


@pytest.mark.parametrize("fail_stage", ["direct", "planner", "child"])
def test_aborted_windows_are_not_negative_observations(fail_stage):
    class BrokenEngine(Engine):
        def infer(self, prompt, **kwargs):
            planner = "-- Plan: first prove" in prompt
            if ((fail_stage == "direct" and not self.calls)
                    or (fail_stage == "planner" and planner)
                    or (fail_stage == "child" and not planner and "main_aux" in prompt)):
                raise RuntimeError("sensitive error text")
            return super().infer(prompt, **kwargs)

    trace, allocator = EventTrace(), StageAllocator()
    with pytest.raises(RuntimeError):
        PilotHarness(BrokenEngine(), Verifier(), policy="fixed", total_budget=9,
                   k_direct=2, node_samples=2, max_width=2, stage_allocator=allocator,
                   trace=trace).solve(context="", statement="theorem main : 3 = 3 := by")
    assert allocator.report()["counts"][fail_stage] == {"successes": 0, "failures": 0}
    assert trace.events[-1]["event"] == "attempt_aborted"
    assert "sensitive error text" not in json.dumps(trace.events)


@pytest.mark.parametrize("success", [False, True])
def test_actual_live_adapter_and_pilot_journal(tmp_path, monkeypatch, success):
    # Replace only external I/O, not PilotHarness, LemmaProposer, or driver methods.
    from ach.inference import dpsk, lean_repl, llm

    engine = Engine()

    class ContextVerifier(BodyVerifier):
        def load_context(self, context):
            pass

        def close(self):
            pass

        def check(self, code):
            return SimpleNamespace(verified=success, errors=[] if success else ["rejected"])

    monkeypatch.setattr(dpsk, "DpskProverEngine", lambda *a, **kw: engine)
    monkeypatch.setattr(llm, "OllamaEngine", lambda *a, **kw: engine)
    monkeypatch.setattr(lean_repl, "LeanReplVerifier", lambda *a, **kw: ContextVerifier())
    monkeypatch.setattr(lean_repl, "default_repl_paths", lambda: ("unused", "unused"))
    config = pilot.parser().parse_args(["--output", str(tmp_path / "pilot.json"),
                                       "--k-direct", "2", "--node-samples", "2",
                                       "--max-width", "2", "--budget", "9"])
    task = MiniF2FTask("test", "main", "", "theorem main : 3 = 3 := by", "mathd")
    result = pilot.run_pilot(config, tasks=[task])
    row = result["rows"][0]
    assert row["actual_calls"] == len(engine.calls)
    assert row["actual_tokens"] == 10 * len(engine.calls)
    for arm in row["arms"].values():
        assert sum(arm["pilot"]["stage_tokens"].values()) == arm["tokens"]
        assert sum(arm["pilot"]["stage_calls"].values()) == arm["budget_spent"] - row["prefix"]["samples"]
    if not success:
        assert len(row["arms"]["fixed"]["dag"]["nodes"]) == 3
    config.resume = True
    calls = len(engine.calls)
    assert pilot.run_pilot(config, tasks=[task]) == result
    assert len(engine.calls) == calls
