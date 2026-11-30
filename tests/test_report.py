"""Tests for the benchmark evaluation/reporting layer (no network)."""

from __future__ import annotations

from experiments.benchmarks.report import (
    ONE_SHOT,
    mcnemar_exact,
    paired_analysis,
    render_markdown,
)


def make_rows():
    """Four tasks: both-right, repaired, broken, both-wrong (vs C)."""
    return [
        # task 0: both right
        {"task_id": "t0", "baseline": ONE_SHOT, "quality": 1.0, "cost": 1.0, "answer": "4", "gold": "4"},
        {"task_id": "t0", "baseline": "C: adaptive", "quality": 1.0, "cost": 1.2, "answer": "4", "gold": "4"},
        # task 1: harness repairs the one-shot error
        {"task_id": "t1", "baseline": ONE_SHOT, "quality": 0.0, "cost": 1.0, "answer": "5", "gold": "9"},
        {"task_id": "t1", "baseline": "C: adaptive", "quality": 1.0, "cost": 2.4, "answer": "9", "gold": "9"},
        # task 2: harness breaks a one-shot success
        {"task_id": "t2", "baseline": ONE_SHOT, "quality": 1.0, "cost": 1.0, "answer": "7", "gold": "7"},
        {"task_id": "t2", "baseline": "C: adaptive", "quality": 0.0, "cost": 1.2, "answer": "8", "gold": "7"},
        # task 3: both wrong
        {"task_id": "t3", "baseline": ONE_SHOT, "quality": 0.0, "cost": 1.0, "answer": "1", "gold": "2"},
        {"task_id": "t3", "baseline": "C: adaptive", "quality": 0.0, "cost": 1.2, "answer": "3", "gold": "2"},
    ]


def test_paired_analysis_buckets():
    analysis = paired_analysis(make_rows())
    stats = analysis["C: adaptive"]
    assert stats["pairs"] == 4
    assert stats["both_right"] == 1
    assert stats["fixed"] == 1
    assert stats["broke"] == 1
    assert stats["both_wrong"] == 1


def test_paired_analysis_rates():
    stats = paired_analysis(make_rows())["C: adaptive"]
    # one-shot: 2 right, 2 wrong; harness repaired 1 of 2 errors,
    # broke 1 of 2 successes.
    assert stats["repair_rate"] == 0.5
    assert stats["regression_rate"] == 0.5
    assert stats["accuracy_a"] == 0.5
    assert stats["accuracy_x"] == 0.5
    assert stats["accuracy_delta"] == 0.0
    # avg costs: A = 1.0, C = (1.2+2.4+1.2+1.2)/4 = 1.5
    assert abs(stats["avg_cost_a"] - 1.0) < 1e-9
    assert abs(stats["avg_cost_x"] - 1.5) < 1e-9
    assert abs(stats["cost_delta"] - 0.5) < 1e-9


def test_paired_analysis_ignores_unpaired_tasks():
    rows = make_rows()
    # A task with only a harness row (one-shot crashed) is not paired.
    rows.append(
        {"task_id": "t4", "baseline": "C: adaptive", "quality": 1.0, "cost": 1.0, "answer": "1", "gold": "1"}
    )
    stats = paired_analysis(rows)["C: adaptive"]
    assert stats["pairs"] == 4


def test_paired_analysis_no_division_by_zero():
    rows = [
        {"task_id": "t0", "baseline": ONE_SHOT, "quality": 1.0, "cost": 1.0, "answer": "4", "gold": "4"},
        {"task_id": "t0", "baseline": "C: adaptive", "quality": 1.0, "cost": 1.0, "answer": "4", "gold": "4"},
    ]
    stats = paired_analysis(rows)["C: adaptive"]
    # No one-shot errors -> repair_rate defined as 0, no ZeroDivisionError.
    assert stats["repair_rate"] == 0.0
    assert stats["regression_rate"] == 0.0


def test_paired_analysis_skips_endpoint_errors():
    rows = make_rows()
    # An endpoint failure on either side is not a harness outcome: the pair
    # is excluded so it can neither inflate repairs nor regressions.
    rows += [
        {"task_id": "t5", "baseline": ONE_SHOT, "quality": 0.0, "cost": 0.0,
         "answer": "", "gold": "9", "error": "HTTP 503"},
        {"task_id": "t5", "baseline": "C: adaptive", "quality": 1.0, "cost": 1.2,
         "answer": "9", "gold": "9"},
        {"task_id": "t6", "baseline": ONE_SHOT, "quality": 1.0, "cost": 1.0,
         "answer": "7", "gold": "7"},
        {"task_id": "t6", "baseline": "C: adaptive", "quality": 0.0, "cost": 0.0,
         "answer": "", "gold": "7", "error": "HTTP 503"},
    ]
    stats = paired_analysis(rows)["C: adaptive"]
    assert stats["pairs"] == 4
    assert stats["fixed"] == 1
    assert stats["broke"] == 1


def test_render_markdown_marks_error_rows():
    rows = [
        {"task_id": "t0", "baseline": ONE_SHOT, "quality": 0.0, "cost": 0.0,
         "answer": "", "gold": "9", "error": "HTTP 503"},
        {"task_id": "t0", "baseline": "C: adaptive", "quality": 1.0, "cost": 1.2,
         "answer": "9", "gold": "9"},
    ]
    meta = {"benchmark": "gsm8k", "model": "m", "tasks": 1, "elapsed_s": 1.0}
    summary = {
        ONE_SHOT: {"tasks": 1, "accuracy": 0.0, "solved": 0.0, "total_cost": 0.0,
                   "avg_cost": 0.0, "avg_tokens": 0.0, "efficiency": 0.0},
        "C: adaptive": {"tasks": 1, "accuracy": 1.0, "solved": 1.0, "total_cost": 1.2,
                        "avg_cost": 1.2, "avg_tokens": 10.0, "efficiency": 0.83},
    }
    md = render_markdown(meta, summary, paired_analysis(rows), rows)
    assert "ERROR" in md


def test_render_markdown_contains_key_sections():
    rows = make_rows()
    meta = {
        "benchmark": "gsm8k",
        "model": "fake-model",
        "engine": "openai",
        "base_url": "http://localhost/v1",
        "tasks": 4,
        "budget": 50.0,
        "threshold": 0.5,
        "samples": 3,
        "elapsed_s": 12.0,
    }
    summary = {
        ONE_SHOT: {"tasks": 4, "accuracy": 0.5, "solved": 2.0, "total_cost": 4.0,
                   "avg_cost": 1.0, "avg_tokens": 20.0, "efficiency": 0.5},
        "C: adaptive": {"tasks": 4, "accuracy": 0.5, "solved": 2.0, "total_cost": 6.0,
                        "avg_cost": 1.5, "avg_tokens": 40.0, "efficiency": 0.333},
    }
    analysis = paired_analysis(rows)
    md = render_markdown(meta, summary, analysis, rows)

    assert "# Harness benchmark report: gsm8k on fake-model" in md
    assert "## Summary" in md
    assert "## Paired analysis (per task vs one-shot)" in md
    assert "## Per-task detail" in md
    assert "| C: adaptive |" in md
    # Verdict line summarizes repair/break counts.
    assert "repaired 1 of 2 one-shot errors" in md
    assert "broke 1 of 2 one-shot successes" in md
    # Per-task rows present with gold answers.
    assert "| t1 | 9 |" in md

def test_mcnemar_exact_no_discordant_pairs():
    assert mcnemar_exact(0, 0) == 1.0

def test_mcnemar_exact_small_cases():
    # n=3, k=0: tail = 1/8, two-sided p = 0.25.
    assert abs(mcnemar_exact(3, 0) - 0.25) < 1e-12
    # n=10, k=0: tail = 1/1024, two-sided p = 2/1024.
    assert abs(mcnemar_exact(10, 0) - 2.0 / 1024.0) < 1e-12

def test_mcnemar_exact_balanced_capped_at_one():
    # Perfectly balanced discordance carries no evidence against the null.
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(2, 2) == 1.0

def test_mcnemar_exact_symmetric():
    assert mcnemar_exact(2, 8) == mcnemar_exact(8, 2)

def test_mcnemar_exact_large_sample_significant():
    # 30 repairs vs 2 breaks is decisively non-random.
    assert mcnemar_exact(30, 2) < 0.001

def test_paired_analysis_reports_p_value():
    stats = paired_analysis(make_rows())["C: adaptive"]
    # 1 fixed vs 1 broke -> no evidence either way.
    assert stats["p_value"] == 1.0

def test_render_markdown_without_harness_rows():
    rows = [
        {"task_id": "t0", "baseline": ONE_SHOT, "quality": 1.0, "cost": 1.0, "answer": "4", "gold": "4"},
    ]
    meta = {"benchmark": "gsm8k", "model": "m", "tasks": 1, "elapsed_s": 1.0}
    summary = {ONE_SHOT: {"tasks": 1, "accuracy": 1.0, "solved": 1.0, "total_cost": 1.0,
                          "avg_cost": 1.0, "avg_tokens": 10.0, "efficiency": 1.0}}
    md = render_markdown(meta, summary, paired_analysis(rows), rows)
    assert "## Summary" in md
    # No paired section content when only one-shot ran.
    assert "## Paired analysis" not in md
