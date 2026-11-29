"""Tests for the v15 FormalMATH experiment logic (no Ollama, no Lean)."""

from __future__ import annotations

from ach.core.types import StepStats
from ach.inference.base import InferenceResult
from ach.inference.lean_repl import LeanReplVerifier, VerifyResult
from experiments.benchmarks.formalmath import FormalMATHTask
from experiments.formalmath_adaptive import run_theorem, summarize


class ScriptedEngine:
    """Returns completions from a fixed script, counting calls."""

    def __init__(self, completions: list[str]):
        self.completions = completions
        self.calls = 0

    def infer(self, prompt: str, budget=None, response_format=None):
        text = self.completions[min(self.calls, len(self.completions) - 1)]
        self.calls += 1
        return InferenceResult(
            text=text, stats=StepStats(total_tokens=100, completion_tokens=50)
        )


class ScriptedVerifier(LeanReplVerifier):
    """Returns verify results from a fixed script; records checked code."""

    def __init__(self, verdicts: list[bool]):
        super().__init__(repl_dir=".")
        self.verdicts = verdicts
        self.checked: list[str] = []
        self.calls = 0

    def check(self, code: str, env=None) -> VerifyResult:
        verdict = self.verdicts[min(self.calls, len(self.verdicts) - 1)]
        self.calls += 1
        self.checked.append(code)
        return VerifyResult(
            verified=verdict, errors=[] if verdict else ["tactic failed"]
        )


TASK = FormalMATHTask(
    task_id="formalmath-0",
    theorem_name="t",
    context="import Mathlib\n\n",
    statement="theorem t : 1 = 1 := by",
)


def test_early_stop_on_success():
    engine = ScriptedEngine(["bad0", "bad1", "good2", "never"])
    verifier = ScriptedVerifier([False, False, True])
    record = run_theorem(engine, verifier, TASK, budget_k=8)
    assert record["n_samples"] == 3
    assert record["first_success"] == 2
    assert record["outcomes"] == {"A": False, "B": True, "C": True}
    assert engine.calls == 3  # never drew the 4th sample
    # Verification got the statement + cleaned completion.
    assert verifier.checked[2] == "theorem t : 1 = 1 := bygood2"


def test_exhausts_budget_on_failure():
    engine = ScriptedEngine(["bad"])
    verifier = ScriptedVerifier([False])
    record = run_theorem(engine, verifier, TASK, budget_k=4)
    assert record["n_samples"] == 4
    assert record["first_success"] is None
    assert record["outcomes"] == {"A": False, "B": False, "C": False}


def test_immediate_success():
    engine = ScriptedEngine(["good"])
    verifier = ScriptedVerifier([True])
    record = run_theorem(engine, verifier, TASK, budget_k=8)
    assert record["n_samples"] == 1
    assert record["outcomes"] == {"A": True, "B": True, "C": True}
    assert record["tokens"] == 100


def test_completion_fence_cleaning():
    engine = ScriptedEngine(["exact rfl\n```\ncommentary"])
    verifier = ScriptedVerifier([True])
    record = run_theorem(engine, verifier, TASK, budget_k=1)
    assert record["samples"][0]["completion"] == "exact rfl\n"


def test_summarize_savings():
    records = [
        {  # solved on sample 2 of 8
            "outcomes": {"A": False, "B": True, "C": True},
            "n_samples": 3,
            "tokens": 300,
        },
        {  # solved immediately
            "outcomes": {"A": True, "B": True, "C": True},
            "n_samples": 1,
            "tokens": 100,
        },
        {  # never solved
            "outcomes": {"A": False, "B": False, "C": False},
            "n_samples": 8,
            "tokens": 800,
        },
    ]
    summary = summarize(records, budget_k=8)
    assert summary["theorems"] == 3
    assert summary["pass_at_1"] == round(1 / 3, 4)
    assert summary["pass_at_k_fixed"] == round(2 / 3, 4)
    assert summary["pass_at_k_adaptive"] == round(2 / 3, 4)
    # Fixed spends 24 samples; adaptive spent 12.
    assert summary["avg_samples_fixed"] == 8.0
    assert summary["avg_samples_adaptive"] == 4.0
    assert summary["sample_savings"] == 0.5
    assert summary["avg_tokens_adaptive"] == 400.0
    # 1200 tokens over 12 samples -> 100/sample -> 800 estimated for K=8.
    assert summary["avg_tokens_fixed_est"] == 800.0


def test_summarize_empty():
    assert summarize([], 8) == {"theorems": 0}
