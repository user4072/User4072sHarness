"""Assert exact assembled Lean text with a fresh REPL; no model/API calls."""
from __future__ import annotations

import json
import platform
from pathlib import Path
from types import SimpleNamespace

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from experiments.controller.runtime import OrgConfig, OrgHarness

CONTEXT = "import Mathlib\n\n"
STATEMENT = "theorem smoke_exact : (1 : Nat) = 1 ∧ (2 : Nat) = 2 := by"
PLAN = json.dumps({"lemmas": [
    "theorem h1 : (1 : Nat) = 1 := by rfl",
    "theorem h2 : (2 : Nat) = 2 := by rfl",
]})
ASSEMBLY = "\n  exact And.intro smoke_exact_p1_aux1 smoke_exact_p1_aux2"
# The proposer renames admitted lemmas to <base>_aux<n>; the assembled
# certificate must contain exactly those renamed declarations plus the
# unchanged target.
EXPECTED_ASSEMBLED = "\n\n".join([
    "theorem smoke_exact_p1_aux1 : (1 : Nat) = 1 := by rfl",
    "theorem smoke_exact_p1_aux2 : (2 : Nat) = 2 := by rfl",
    STATEMENT + ASSEMBLY,
])


class Engine:
    def infer(self, prompt, **kwargs):
        return SimpleNamespace(
            text=PLAN if "-- Plan: first prove" in prompt else ASSEMBLY,
            stats=SimpleNamespace(total_tokens=0))


def main():
    out = Path("results/v22_exact_assembly.json")
    if out.exists():
        raise FileExistsError(str(out))
    repl, env = default_repl_paths()
    verifier = LeanReplVerifier(repl, env, startup_timeout=90, check_timeout=30)
    report: dict = {"python": platform.python_version()}
    try:
        verifier.load_context(CONTEXT)
        good = verifier.check("theorem t_ok : (1 : Nat) + 1 = 2 := by norm_num")
        bad = verifier.check("theorem t_bad : (1 : Nat) = 2 := by rfl")
        report["fresh_repl"] = {"valid_accepted": good.verified, "false_rejected": not bad.verified}
        print("valid accepted:", good.verified, "| false rejected:", not bad.verified, flush=True)
        assert good.verified and not bad.verified
        harness = OrgHarness(Engine(), verifier, memory=None,
                             config=OrgConfig(policy="fixed", total_calls=8, max_width=2,
                                              skills=False, shortcuts=False, learning=False,
                                              coarse_grain=False, messages=False))
        result = harness.solve(CONTEXT, STATEMENT, task_id="exact-smoke", family="smoke")
        proof = result["proof_text"]
        report["assembled_matches_expected"] = proof == EXPECTED_ASSEMBLED
        report["proof_text"] = proof
        print("exact assembly match:", proof == EXPECTED_ASSEMBLED, flush=True)
        if proof != EXPECTED_ASSEMBLED:
            print("EXPECTED:\n" + EXPECTED_ASSEMBLED, flush=True)
            print("ACTUAL:\n" + proof, flush=True)
        assert proof == EXPECTED_ASSEMBLED, "assembled certificate differs"
        assert result["solved"]
        report["passed"] = True
    finally:
        verifier.close()
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Report:", out, flush=True)


if __name__ == "__main__":
    main()
