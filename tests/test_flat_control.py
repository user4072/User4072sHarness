"""Tests for the compute-matched flat-continuation control (arm E)."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from ach.core.types import StepStats
from ach.inference.base import InferenceResult
from experiments import v19_flat_control as fc
from experiments.benchmarks.minif2f import MiniF2FTask


def row(task_id, *, prefix, total, b, c, d, statement=None):
    return {
        "task_id": task_id,
        "theorem_name": task_id,
        "statement": statement or f"theorem {task_id} : True := by",
        "outcomes": {"A": c, "B": b, "C": c, "D": d},
        "direct": {"n_samples": prefix, "first_success": 0 if c else None},
        "samples": total,
    }


def task(task_id, statement=None):
    return MiniF2FTask(
        task_id=task_id,
        theorem_name=task_id,
        context="import Mathlib",
        statement=statement or f"theorem {task_id} : True := by",
        category="test",
    )


def test_matched_extra_inherits_prefix_and_copies_structural_spend():
    solved = row("solved", prefix=1, total=1, b=True, c=True, d=True)
    repaired = row("repaired", prefix=8, total=11, b=False, c=False, d=True)
    failed = row("failed", prefix=8, total=8, b=False, c=False, d=False)
    assert fc.matched_extra(solved) == 0
    assert fc.matched_extra(repaired) == 3
    assert fc.matched_extra(failed) == 0


def test_matched_extra_rejects_inconsistent_counts():
    bad = row("bad", prefix=8, total=7, b=False, c=False, d=False)
    with pytest.raises(ValueError):
        fc.matched_extra(bad)


def test_only_repairs_selects_b_failed_d_solved():
    rows = [
        row("a", prefix=1, total=1, b=True, c=True, d=True),
        row("b", prefix=8, total=11, b=False, c=False, d=True),
        row("c", prefix=8, total=8, b=False, c=False, d=False),
    ]
    assert [r["task_id"] for r in fc.select_rows(rows, only_repairs=True)] == ["b"]
    assert len(fc.select_rows(rows, only_repairs=False)) == 3


def test_summarize_counts_discordant_pairs_and_spend():
    rows = [
        row("both", prefix=1, total=1, b=True, c=True, d=True),
        row("d_only", prefix=8, total=11, b=False, c=False, d=True),
        row("e_only", prefix=8, total=10, b=False, c=False, d=False),
        row("neither", prefix=8, total=9, b=False, c=False, d=False),
    ]
    results = [
        {"task_id": "both", "solved": True, "extra_budget": 0, "extra_used": 0, "tokens": 0},
        {"task_id": "d_only", "solved": False, "extra_budget": 3, "extra_used": 3, "tokens": 30},
        {"task_id": "e_only", "solved": True, "extra_budget": 2, "extra_used": 1, "tokens": 10},
        {"task_id": "neither", "solved": False, "extra_budget": 1, "extra_used": 1, "tokens": 10},
    ]
    summary = fc.summarize(rows, results)
    assert summary["n"] == 4
    assert summary["D"] == 2 and summary["E"] == 2
    assert summary["both"] == 1
    assert summary["only_D"] == 1 and summary["only_E"] == 1
    assert summary["neither"] == 1
    assert summary["mcnemar_p"] == 1.0
    assert summary["extra_budget"] == 6 and summary["extra_used"] == 5
    assert summary["extra_tokens"] == 50


class FakeEngine:
    def __init__(self):
        self.calls = 0

    def infer(self, prompt):
        self.calls += 1
        return InferenceResult(text="\n  simp", stats=StepStats(total_tokens=10))


class FakeVerifier:
    def __init__(self, accept_at):
        self.accept_at = accept_at
        self.checks = 0
        self.contexts = []

    def load_context(self, context):
        self.contexts.append(context)

    def check(self, code):
        self.checks += 1
        return SimpleNamespace(verified=self.checks >= self.accept_at)

    def close(self):
        pass


def test_run_control_stops_at_first_success_and_inherits_prefix():
    rows = [
        row("solved", prefix=1, total=1, b=True, c=True, d=True),
        row("repaired", prefix=8, total=11, b=False, c=False, d=True),
    ]
    tasks = [task("solved"), task("repaired")]
    engine, verifier = FakeEngine(), FakeVerifier(accept_at=2)

    @contextmanager
    def backends(_args):
        yield engine, verifier

    results = fc.run_control(rows, tasks, SimpleNamespace(), backends=backends)
    assert results[0]["solved"] is True
    assert results[0]["extra_used"] == 0
    assert verifier.contexts == ["import Mathlib"]       # only the failed row
    assert engine.calls == 2                              # stopped on the 2nd draw
    assert results[1]["extra_used"] == 2
    assert results[1]["extra_budget"] == 3
    assert results[1]["solved"] is True
    assert results[1]["tokens"] == 20


def test_run_control_loads_shared_context_once():
    rows = [row(f"r{i}", prefix=8, total=10, b=False, c=False, d=True) for i in range(3)]
    tasks = [task(f"r{i}") for i in range(3)]
    verifier = FakeVerifier(accept_at=99)

    @contextmanager
    def backends(_args):
        yield FakeEngine(), verifier

    results = fc.run_control(rows, tasks, SimpleNamespace(), backends=backends)
    assert [r["extra_used"] for r in results] == [2, 2, 2]
    assert verifier.contexts == ["import Mathlib"]


def test_run_control_spends_full_budget_when_all_samples_fail():
    rows = [row("failed", prefix=8, total=10, b=False, c=False, d=False)]
    engine, verifier = FakeEngine(), FakeVerifier(accept_at=99)

    @contextmanager
    def backends(_args):
        yield engine, verifier

    results = fc.run_control(rows, [task("failed")], SimpleNamespace(), backends=backends)
    assert results[0]["solved"] is False
    assert results[0]["extra_used"] == 2
    assert engine.calls == 2


def test_run_control_refuses_statement_drift():
    rows = [row("t", prefix=8, total=11, b=False, c=False, d=True,
                statement="theorem t : True := by")]
    tasks = [task("t", statement="theorem t : False := by")]

    @contextmanager
    def backends(_args):
        yield FakeEngine(), FakeVerifier(accept_at=1)

    with pytest.raises(ValueError, match="statement drift"):
        fc.run_control(rows, tasks, SimpleNamespace(), backends=backends)
