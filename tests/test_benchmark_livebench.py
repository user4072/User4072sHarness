"""Tests for LiveBench loading (stratified sampling) and scoring.

The Harness forces ``response_format=json`` on the model, so answers arrive
wrapped in a JSON object; the scorer must understand that format as well as
the official ``<solution>``/bold conventions.
"""

from __future__ import annotations

import json

from experiments.benchmarks.livebench import (
    _stratified_sample,
    load_livebench,
    score_livebench,
)


def gold(task: str, answer: str) -> str:
    return json.dumps({"task": task, "answer": answer})


# ---------------------------------------------------------------------------
# Scoring: official formats still work
# ---------------------------------------------------------------------------

def test_zebra_solution_tag():
    text = "After long reasoning... <solution>freelancer, animation, thriller, 1</solution>"
    assert score_livebench(text, gold("zebra_puzzle", "freelancer, animation, thriller, 1")) == 1.0


def test_zebra_comma_line():
    text = "reasoning...\nfreelancer, animation, thriller, 1"
    assert score_livebench(text, gold("zebra_puzzle", "freelancer, animation, thriller, 1")) == 1.0


def test_zebra_wrong_order_is_wrong():
    text = "<solution>animation, freelancer, thriller, 1</solution>"
    assert score_livebench(text, gold("zebra_puzzle", "freelancer, animation, thriller, 1")) == 0.0


def test_spatial_bold():
    assert score_livebench("The answer is **5**.", gold("spatial", "5")) == 1.0


def test_web_of_lies_tag():
    text = "<solution>yes, no, yes</solution>"
    assert score_livebench(text, gold("web_of_lies_v2", "yes, no, yes")) == 1.0


# ---------------------------------------------------------------------------
# Scoring: JSON-wrapped answers (forced by response_format=json)
# ---------------------------------------------------------------------------

def test_zebra_json_answers_array():
    text = json.dumps(
        {
            "analysis": "We have two positions...",
            "answers": ["freelancer", "animation", "thriller", "1"],
        },
        indent=2,
    )
    assert score_livebench(text, gold("zebra_puzzle", "freelancer, animation, thriller, 1")) == 1.0


def test_zebra_json_answers_array_wrong():
    text = json.dumps({"answers": ["freelancer", "thriller", "animation", "1"]})
    assert score_livebench(text, gold("zebra_puzzle", "freelancer, animation, thriller, 1")) == 0.0


def test_zebra_json_answer_string():
    text = json.dumps({"reasoning": "...", "answer": "1, filmmaking, police-officer, journalist"})
    assert score_livebench(
        text, gold("zebra_puzzle", "1, filmmaking, police-officer, journalist")
    ) == 1.0


def test_spatial_json_answer():
    text = json.dumps({"reasoning": "rotate the grid...", "answer": "12"})
    assert score_livebench(text, gold("spatial", "12")) == 1.0


def test_spatial_json_answer_in_list():
    text = json.dumps({"answers": ["12"]})
    assert score_livebench(text, gold("spatial", "12")) == 1.0


def test_web_of_lies_json_answers():
    text = json.dumps({"answers": ["yes", "no", "yes"]})
    assert score_livebench(text, gold("web_of_lies_v2", "yes, no, yes")) == 1.0


def test_web_of_lies_json_answer_string():
    text = json.dumps({"answer": "Yes, No, Yes"})
    assert score_livebench(text, gold("web_of_lies_v2", "yes, no, yes")) == 1.0


def test_plain_text_answer_unaffected_by_json_path():
    # No JSON braces at all: falls back to the official extraction.
    assert score_livebench("5", gold("spatial", "5")) == 1.0


def test_empty_answer_scores_zero():
    assert score_livebench("", gold("zebra_puzzle", "a, b")) == 0.0


# ---------------------------------------------------------------------------
# Stratified sampling
# ---------------------------------------------------------------------------

def _records() -> list[dict]:
    out = []
    for i in range(100):
        out.append({"task": "zebra_puzzle", "question_id": f"z{i}", "turns": ["t"], "ground_truth": "x"})
    for i in range(50):
        out.append({"task": "spatial", "question_id": f"s{i}", "turns": ["t"], "ground_truth": "x"})
    for i in range(50):
        out.append({"task": "web_of_lies_v2", "question_id": f"w{i}", "turns": ["t"], "ground_truth": "x"})
    return out


def test_stratified_sample_is_proportional():
    sample = _stratified_sample(_records(), 50)
    counts = {}
    for record in sample:
        counts[record["task"]] = counts.get(record["task"], 0) + 1
    assert len(sample) == 50
    assert counts["zebra_puzzle"] == 25
    assert counts["spatial"] + counts["web_of_lies_v2"] == 25
    # every subtask is represented
    assert counts["spatial"] >= 12 and counts["web_of_lies_v2"] >= 12


def test_stratified_sample_deterministic():
    assert _stratified_sample(_records(), 50) == _stratified_sample(_records(), 50)


def test_load_livebench_stratify(tmp_path):
    cache = tmp_path / "lb.jsonl"
    cache.write_text(
        "\n".join(json.dumps(r) for r in _records()) + "\n", encoding="utf-8"
    )
    tasks = load_livebench(limit=50, cache_path=str(cache), download=False, stratify=True)
    assert len(tasks) == 50
    names = [json.loads(t.gold)["task"] for t in tasks]
    assert names.count("zebra_puzzle") == 25
    assert "spatial" in names and "web_of_lies_v2" in names


def test_load_livebench_default_takes_first_rows(tmp_path):
    cache = tmp_path / "lb.jsonl"
    cache.write_text(
        "\n".join(json.dumps(r) for r in _records()) + "\n", encoding="utf-8"
    )
    tasks = load_livebench(limit=50, cache_path=str(cache), download=False)
    names = [json.loads(t.gold)["task"] for t in tasks]
    # the historical behavior: first 50 rows are all zebra puzzles
    assert names.count("zebra_puzzle") == 50
