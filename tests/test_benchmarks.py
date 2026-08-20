"""Tests for the real-benchmark loaders and numeric scoring (no network)."""

from __future__ import annotations

import json

import pytest

from experiments.benchmarks import (
    BenchmarkTask,
    extract_last_number,
    numeric_equal,
    score_numeric,
)
from experiments.benchmarks.gsm8k import gold_from_solution, load_gsm8k
from experiments.v13_external_benchmark import summarize


def test_extract_last_number_plain():
    assert extract_last_number("The answer is 18.") == "18"


def test_extract_last_number_takes_last():
    assert extract_last_number("First 16 - 3 = 13, then 13 * 2 = 26") == "26"


def test_extract_last_number_thousands_separator():
    assert extract_last_number("so we get 1,000,000 dollars") == "1000000"


def test_extract_last_number_negative_and_decimal():
    assert extract_last_number("it drops to -3.5 degrees") == "-3.5"


def test_extract_last_number_none():
    assert extract_last_number("no digits here") is None


def test_numeric_equal():
    assert numeric_equal("18", "18.0")
    assert numeric_equal("1000000", "1000000")
    assert not numeric_equal("18", "19")


def test_score_numeric():
    assert score_numeric("The final answer is 70,000", "70000") == 1.0
    assert score_numeric("I think 54", "540") == 0.0
    assert score_numeric("no number at all", "5") == 0.0


def test_gold_from_solution():
    solution = "Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs.\n#### 18"
    assert gold_from_solution(solution) == "18"


def test_gold_from_solution_strips_commas():
    assert gold_from_solution("work\n#### 1,234") == "1234"


def test_gold_from_solution_requires_marker():
    with pytest.raises(ValueError):
        gold_from_solution("no marker here")


def test_load_gsm8k_from_fixture(tmp_path):
    fixture = tmp_path / "gsm8k.jsonl"
    records = [
        {"question": "What is 2+2?", "answer": "2+2=4\n#### 4"},
        {"question": "What is 3*3?", "answer": "3*3=9\n#### 9"},
        {"question": "Big?", "answer": "big\n#### 1,000"},
    ]
    fixture.write_text(
        "\n".join(json.dumps(r) for r in records), encoding="utf-8"
    )
    tasks = load_gsm8k(cache_path=str(fixture), download=False)
    assert [t.gold for t in tasks] == ["4", "9", "1000"]
    assert all(isinstance(t, BenchmarkTask) for t in tasks)
    assert tasks[0].task_id == "gsm8k-0"


def test_load_gsm8k_limit(tmp_path):
    fixture = tmp_path / "gsm8k.jsonl"
    records = [
        {"question": f"q{i}", "answer": f"x\n#### {i}"} for i in range(5)
    ]
    fixture.write_text(
        "\n".join(json.dumps(r) for r in records), encoding="utf-8"
    )
    tasks = load_gsm8k(limit=2, cache_path=str(fixture), download=False)
    assert len(tasks) == 2


def test_load_gsm8k_missing_cache_no_download(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_gsm8k(cache_path=str(tmp_path / "nope.jsonl"), download=False)


def test_summarize():
    rows = [
        {"baseline": "A: one-shot", "quality": 1.0, "cost": 1.0, "tokens": 10},
        {"baseline": "A: one-shot", "quality": 0.0, "cost": 1.0, "tokens": 30},
        {"baseline": "C: adaptive", "quality": 1.0, "cost": 1.2, "tokens": 20},
        {"baseline": "C: adaptive", "quality": 1.0, "cost": 1.2, "tokens": 20},
    ]
    summary = summarize(rows)
    assert summary["A: one-shot"]["accuracy"] == pytest.approx(0.5)
    assert summary["A: one-shot"]["avg_tokens"] == pytest.approx(20.0)
    assert summary["C: adaptive"]["accuracy"] == pytest.approx(1.0)
    assert summary["C: adaptive"]["efficiency"] == pytest.approx(2.0 / 2.4)
