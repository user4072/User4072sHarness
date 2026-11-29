"""Real Lean verification with scripted completions; zero model/API calls."""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from ach.proving.trace import EventTrace
from experiments.controller.benchmark import source_hashes
from experiments.controller.memory import OrganizationMemory
from experiments.controller.runtime import OrgConfig, OrgHarness

CONTEXT = "import Mathlib\n\n"
STATEMENT = "theorem smoke_v22 : (1 : Nat) = 1 ∧ (2 : Nat) = 2 := by"


class ScriptedEngine:
    def __init__(self, policy):
        self.policy = policy
        self.calls = 0

    def infer(self, prompt, **kwargs):
        self.calls += 1
        if "-- Plan: first prove" in prompt:
            text = json.dumps({"lemmas": [
                "theorem a : (1 : Nat) = 1 := by rfl",
                "theorem b : (2 : Nat) = 2 := by rfl",
            ]})
        elif "smoke_v22_p1_aux1" in prompt:
            text = "\n  exact And.intro smoke_v22_p1_aux1 smoke_v22_p1_aux2"
        elif self.policy == "flat":
            text = "\n  constructor <;> rfl"
        else:
            text = '\n  fail "intentional integration-test failure"'
        return SimpleNamespace(text=text, stats=SimpleNamespace(total_tokens=0))


class NoInference:
    def infer(self, *args, **kwargs):
        raise AssertionError("memory reuse unexpectedly requested inference")


def run(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"preserve existing smoke report: {output}")
    started = time.monotonic()
    report = {"kind": "integration-smoke-not-benchmark", "python": platform.python_version(),
              "actual_model_calls": 0, "source_hashes": source_hashes(), "checks": [], "arms": {}}
    repl, env = default_repl_paths()
    verifier = LeanReplVerifier(repl, env, startup_timeout=90, check_timeout=30)
    try:
        verifier.load_context(CONTEXT)
        for label, code, expected in (
            ("valid", "theorem smoke_valid : (2 : Nat) + 2 = 4 := by norm_num", True),
            ("false", "theorem smoke_false : (1 : Nat) = 2 := by rfl", False),
            ("incomplete", "theorem smoke_incomplete : True := by sorry", False),
        ):
            check = verifier.check(code)
            report["checks"].append({"label": label, "verified": check.verified,
                                      "sorries": check.sorries, "errors": check.errors})
            assert check.verified is expected, label
            print(f"Lean {label}: expected verdict confirmed", flush=True)
        for policy in ("flat", "fixed", "adaptive"):
            memory = OrganizationMemory()
            engine = ScriptedEngine(policy)
            trace = EventTrace()
            harness = OrgHarness(engine, verifier, memory=memory, trace=trace,
                config=OrgConfig(policy=policy, total_calls=8, max_width=2,
                                 skills=False, shortcuts=False, max_seconds=120))
            result = harness.solve(CONTEXT, STATEMENT, task_id="smoke-source", family="smoke", split="dev")
            assert result["solved"], (policy, result["resources"])
            assert verifier.check(result["proof_text"]).verified
            assert result["calls"] == engine.calls
            if policy != "flat":
                assert len(result["dag"]["nodes"]) == 3
                assert result["resources"]["contractions"] == 1
                assert result["resources"]["messages"] >= 2
                assert any(a["op"] == "assemble" for a in result["actions"])
            reused = OrgHarness(NoInference(), verifier, memory=memory,
                config=OrgConfig(policy="adaptive", total_calls=1)).solve(
                    CONTEXT, STATEMENT, task_id="smoke-reuse", family="smoke", split="dev")
            assert reused["solved"] and reused["calls"] == 0 and reused["checks"] == 1
            report["arms"][policy] = {"result": result, "events": trace.events,
                                      "reuse": reused}
            print(f"{policy}: solved, {engine.calls} scripted calls, real Lean certificate and reuse accepted", flush=True)
        report["passed"] = True
    except BaseException as exc:
        report["passed"] = False
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        verifier.close()
        report["elapsed_seconds"] = time.monotonic() - started
        with output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=True)
        print(f"Report: {output}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="results/v22_lean_smoke.json")
    run(p.parse_args().output)
