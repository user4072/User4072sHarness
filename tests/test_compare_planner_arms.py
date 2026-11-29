"""Tests for the v18 planner-ablation comparison (no engine, no kernel)."""

from __future__ import annotations

from scripts.compare_planner_arms import compare, render_md, render_text


def _rec(
    task_id: str,
    *,
    d: bool,
    samples: int = 1,
    tokens: int = 100,
    plan_calls: int = 0,
) -> dict:
    return {
        "task_id": task_id,
        "outcomes": {"A": d, "B": d, "C": d, "D": d},
        "samples": samples,
        "tokens": tokens,
        "plan_calls": plan_calls,
        "merges": 0,
        "library_hits": 0,
    }


def test_compare_summarizes_and_classifies_flips():
    pilot = [
        _rec("t1", d=False, samples=8, tokens=800, plan_calls=1),
        _rec("t2", d=True, samples=1, tokens=100),
        _rec("t3", d=False, samples=8, tokens=900),
    ]
    retry = [
        _rec("t1", d=True, samples=5, tokens=700, plan_calls=3),
        _rec("t2", d=True, samples=1, tokens=100),
        _rec("t3", d=False, samples=8, tokens=900),
    ]
    result = compare(pilot, retry, k_direct=8)

    assert result["pilot_summary"]["theorems"] == 3
    assert result["pilot_summary"]["pass_at_dag"] == round(1 / 3, 4)
    assert result["retry_summary"]["pass_at_dag"] == round(2 / 3, 4)
    assert result["n_flips"] == {
        "retry-repairs": 1,
        "retry-loses": 0,
        "both-proved": 1,
        "both-failed": 1,
    }
    # Token totals cover the whole arms, not the intersection.
    assert result["tokens"]["pilot"] == 1800
    assert result["tokens"]["retry"] == 1700


def test_compare_flags_task_mismatch():
    pilot = [_rec("t1", d=False), _rec("t2", d=True)]
    retry = [_rec("t1", d=True), _rec("t9", d=True)]
    result = compare(pilot, retry, k_direct=8)

    assert result["task_mismatch"]["only_pilot"] == ["t2"]
    assert result["task_mismatch"]["only_retry"] == ["t9"]
    # Flips cover the intersection only.
    assert [f["task_id"] for f in result["flips"]] == ["t1"]
    assert result["flips"][0]["class"] == "retry-repairs"


def test_compare_planner_fired_subset():
    pilot = [
        _rec("t1", d=False, plan_calls=1),
        _rec("t2", d=True),  # planner never fired
    ]
    retry = [
        _rec("t1", d=True, plan_calls=2),
        _rec("t2", d=True),  # planner never fired
    ]
    result = compare(pilot, retry, k_direct=8)

    assert result["pilot_planner_fired"]["theorems"] == 1
    assert result["retry_planner_fired"]["theorems"] == 1
    assert result["pilot_planner_fired"]["pass_at_dag"] == 0.0
    assert result["retry_planner_fired"]["pass_at_dag"] == 1.0
    assert result["tokens"]["pilot_planner_fired"] == 100
    assert result["tokens"]["retry_planner_fired"] == 100


def test_renders_produce_reports():
    pilot = [
        _rec("t1", d=False, tokens=800, plan_calls=1),
        _rec("t2", d=True, tokens=100),
    ]
    retry = [
        _rec("t1", d=True, tokens=700, plan_calls=3),
        _rec("t2", d=True, tokens=100),
    ]
    result = compare(pilot, retry, k_direct=8)

    text = render_text(result, 8)
    assert "v18 planner ablation" in text
    assert "retry-repairs" in text
    assert "PLANNER-FIRED SUBSET" in text

    md = render_md(result, 8)
    assert "### Planner ablation" in md
    assert "| single-draw planner |" in md
    assert "| retry planner (tries=3, stop=sorry) |" in md
    assert "`t1`" in md
