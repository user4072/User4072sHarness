"""Tests for the Section 42 hypothesis suite (experiments.research_hypotheses)."""

from __future__ import annotations

import json

from experiments.research_hypotheses import (
    TASKS,
    StallEngine,
    h1_adaptive_organization,
    h2_cost_efficiency,
    h3_runtime_learning,
    h4_skill_consolidation,
    h5_coarse_graining,
    h6_dynamic_topology,
    h7_exploration,
    h8_metacognition,
    run_suite,
    section20_report,
)

SMALL = TASKS[:2]


def test_stall_engine_stalls_then_answers():
    engine = StallEngine(answer="42", stalls=2)
    first = engine.infer("You are agent a-1. work")
    second = engine.infer("You are agent a-1. work")
    third = engine.infer("You are agent a-1. work")
    assert json.loads(first.text)["action"] == "CONTINUE"
    assert json.loads(second.text)["action"] == "CONTINUE"
    assert json.loads(third.text)["content"] == "42"
    # Distinct agents stall independently.
    other = engine.infer("You are agent b-2. work")
    assert json.loads(other.text)["action"] == "CONTINUE"


def test_each_hypothesis_passes_on_small_stream():
    results = [
        h1_adaptive_organization(SMALL),
        h2_cost_efficiency(SMALL),
        h3_runtime_learning(SMALL),
        h4_skill_consolidation(SMALL),
        h5_coarse_graining(SMALL),
        h6_dynamic_topology(SMALL),
        h7_exploration(SMALL),
        h8_metacognition(SMALL),
    ]
    assert [r.hid for r in results] == [f"H{i}" for i in range(1, 9)]
    for result in results:
        assert result.passed, f"{result.hid}: {result.evidence}"
        assert result.evidence  # every verdict carries measured evidence


def test_run_suite_reports_all_supported():
    results = run_suite(SMALL)
    assert len(results) == 8
    assert all(r.passed for r in results)


def test_section20_report_structure_scales_with_difficulty():
    report = section20_report(SMALL)
    assert report["easy_tasks"] > 0 and report["hard_tasks"] > 0
    assert report["scaled"] is True
    assert report["easy_level"] <= report["hard_level"]
