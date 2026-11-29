"""Tests for FormalMATH difficulty slices and budget reallocation (D)."""

from __future__ import annotations

import pytest

from experiments.benchmarks.formalmath import FormalMATHTask
from experiments.formalmath_adaptive import difficulty_filter, stratified_sample
from experiments.formalmath_allocation import (
    adaptive_allocation,
    analyze,
    fixed_allocation,
    load_records,
    pass_at_k,
)


def _task(task_id: str, domain: str = "", source: str = "") -> FormalMATHTask:
    return FormalMATHTask(
        task_id=task_id,
        theorem_name=task_id,
        context="import Mathlib\n\n",
        statement=f"theorem {task_id} : True := by",
        domain=domain,
        source=source,
    )


def _record(task_id: str, verdicts: list[bool]) -> dict:
    samples = [{"verified": v, "tokens": 10} for v in verdicts]
    first = next((i for i, v in enumerate(verdicts) if v), None)
    return {
        "task_id": task_id,
        "theorem_name": task_id,
        "samples": samples,
        "n_samples": len(samples),
        "first_success": first,
        "tokens": 10 * len(samples),
    }


# -- difficulty slices -----------------------------------------------------


def test_difficulty_slices_partition_the_dataset():
    tasks = [
        _task("t-easy", domain="Mathematics -> Algebra -> Prealgebra -> Integers"),
        _task("t-hard-aime", domain="Mathematics -> Algebra -> Other", source="aime"),
        _task("t-hard-hardmath", domain="x", source="hardmath"),
        _task("t-medium", domain="Mathematics -> Algebra -> Algebra", source="omni"),
    ]
    easy = [t.task_id for t in tasks if difficulty_filter("easy")(t)]
    hard = [t.task_id for t in tasks if difficulty_filter("hard")(t)]
    medium = [t.task_id for t in tasks if difficulty_filter("medium")(t)]
    assert easy == ["t-easy"]
    assert hard == ["t-hard-aime", "t-hard-hardmath"]
    assert medium == ["t-medium"]
    assert len(easy) + len(hard) + len(medium) == len(tasks)


def test_difficulty_unknown_slice_raises():
    with pytest.raises(ValueError):
        difficulty_filter("extreme")


def test_stratified_sample_round_robins_sources():
    tasks = (
        [_task(f"a{i}", source="omni") for i in range(6)]
        + [_task(f"b{i}", source="aime") for i in range(2)]
    )
    picked = stratified_sample(tasks, 4)
    sources = [t.source for t in picked]
    assert len(picked) == 4
    # Round-robin: the minority source appears in the first two picks.
    assert sources[:2] == ["aime", "omni"]
    assert sorted(t.task_id for t in picked) == ["a0", "a1", "b0", "b1"]


def test_stratified_sample_limit_zero_returns_all():
    tasks = [_task(f"a{i}", source="omni") for i in range(3)]
    assert stratified_sample(tasks, 0) == tasks
    assert stratified_sample(tasks, 99) == tasks


# -- allocation policies ---------------------------------------------------


def test_pass_at_k():
    records = [_record("t1", [False, True]), _record("t2", [False, False])]
    assert pass_at_k(records, 1) == 0.0
    assert pass_at_k(records, 2) == 0.5
    assert pass_at_k([], 1) == 0.0


def test_fixed_allocation_uniform_split():
    records = [_record("t1", [False, True]), _record("t2", [True, False])]
    solved, spent = fixed_allocation(records, 2)  # 1 sample each
    assert solved == {"t2"}
    assert spent == 2
    solved, spent = fixed_allocation(records, 4)  # 2 samples each
    assert solved == {"t1", "t2"}
    assert spent == 4


def test_fixed_allocation_handles_odd_budget():
    records = [_record("t1", [True]), _record("t2", [True, False])]
    solved, spent = fixed_allocation(records, 3)  # 2 to t1, 1 to t2
    assert solved == {"t1", "t2"}
    # t1's stream has only one recorded sample, so it cannot spend its 2.
    assert spent == 2


def test_adaptive_matches_pass_at_k_at_full_budget():
    records = [
        _record("t1", [True, False, False, False]),
        _record("t2", [False, False, True, False]),
        _record("t3", [False, False, False, False]),
    ]
    solved, spent, paths = adaptive_allocation(records, 3 * 4)
    assert solved == {"t1", "t2"}
    # t1 retires after 1 sample, t2 after 3, t3 exhausts its 4-sample
    # stream: round-robin spends exactly 1 + 3 + 4 = 8 of the 12 budget.
    assert spent == 8
    assert paths["t1"] == "solo -> proved"
    assert paths["t2"] == "solo -> esc2 -> esc3 -> proved"
    assert paths["t3"] == "solo -> esc2 -> esc3 -> esc4 -> exhausted"


def test_adaptive_beats_fixed_at_half_budget():
    # Two easy theorems solved on sample 0, one hard solved only at index 3.
    records = [
        _record("easy1", [True, False, False, False]),
        _record("easy2", [True, False, False, False]),
        _record("hard", [False, False, False, True]),
    ]
    budget = 6  # half of the 3*4 envelope: fixed gives 2 samples each
    fixed_solved, _ = fixed_allocation(records, budget)
    adaptive_solved, spent, _ = adaptive_allocation(records, budget)
    assert fixed_solved == {"easy1", "easy2"}  # hard never reaches index 3
    assert adaptive_solved == {"easy1", "easy2", "hard"}
    assert spent <= budget


def test_adaptive_never_worse_than_fixed_any_budget():
    records = [
        _record("t1", [True, False]),
        _record("t2", [False, True]),
        _record("t3", [False, False]),
        _record("t4", [True, True]),
    ]
    for budget in range(1, 4 * 2 + 1):
        fixed_solved, _ = fixed_allocation(records, budget)
        adaptive_solved, spent, _ = adaptive_allocation(records, budget)
        assert len(adaptive_solved) >= len(fixed_solved), budget
        assert spent <= budget


def test_analyze_summary_shape():
    records = [_record("t1", [True, False]), _record("t2", [False, True])]
    result = analyze(records, budget_k=2)
    assert result["theorems"] == 2
    assert result["pass_at_1"] == 0.5
    assert result["pass_at_k_fixed"] == 1.0
    assert result["iso_compute"]
    last = result["iso_compute"][-1]
    assert last["adaptive_rate"] >= last["fixed_rate"]
    assert set(result["paths_at_full_budget"]) == {"t1", "t2"}


def test_load_records_skips_error_rows(tmp_path):
    good = _record("t1", [True])
    bad = _record("t2", [])
    bad["error"] = "boom"
    empty = _record("t3", [])
    path = tmp_path / "ckpt.json"
    path.write_text(
        __import__("json").dumps([good, bad, empty]), encoding="utf-8"
    )
    records = load_records(path)
    assert [r["task_id"] for r in records] == ["t1"]
