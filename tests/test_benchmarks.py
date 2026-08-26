"""Tests for the real-benchmark loaders and numeric scoring (no network)."""

from __future__ import annotations

import json

import pytest

from experiments.benchmarks import (
    BenchmarkTask,
    extract_choice,
    extract_last_number,
    numeric_equal,
    score_choice,
    score_numeric,
)
from experiments.benchmarks.bfcl import (
    format_question as bfcl_format_question,
)
from experiments.benchmarks.bfcl import (
    load_bfcl,
    score_tool_call,
)
from experiments.benchmarks.gsm8k import gold_from_solution, load_gsm8k
from experiments.benchmarks.livebench import load_livebench, score_livebench
from experiments.benchmarks.mmlu import format_question, load_mmlu
from experiments.v13_external_benchmark import split_resume, summarize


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


def test_extract_choice_plain():
    assert extract_choice("B") == "B"
    assert extract_choice("the answer is C") == "C"


def test_extract_choice_takes_last():
    assert extract_choice("A is wrong, so D") == "D"


def test_extract_choice_json_protocol():
    assert extract_choice('{"action": "ANSWER", "content": "B"}') == "B"


def test_extract_choice_ignores_letters_in_words():
    # 'a' inside 'cat' must not match; only standalone letters count.
    assert extract_choice("the cat sat") is None


def test_extract_choice_none():
    assert extract_choice("no letter here 123") is None


def test_score_choice():
    assert score_choice("B", "B") == 1.0
    assert score_choice("the answer is b", "B") == 1.0
    assert score_choice("C", "B") == 0.0
    assert score_choice("no letter", "B") == 0.0


def test_format_question():
    record = {
        "question": "Pick one.",
        "choices": ["alpha", "beta", "gamma", "delta"],
        "answer": 2,
    }
    text = format_question(record)
    assert "Pick one." in text
    assert "A. alpha" in text
    assert "D. delta" in text


def test_load_mmlu_from_fixture(tmp_path):
    fixture = tmp_path / "mmlu.jsonl"
    records = [
        {"question": "Q1?", "choices": ["a", "b", "c", "d"], "answer": 0, "subject": "math"},
        {"question": "Q2?", "choices": ["a", "b", "c", "d"], "answer": 3, "subject": "physics"},
    ]
    fixture.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    tasks = load_mmlu(cache_path=str(fixture), download=False)
    assert [t.gold for t in tasks] == ["A", "D"]
    assert tasks[0].task_id == "mmlu-0"
    assert "A. a" in tasks[0].question


def test_load_mmlu_subject_filter(tmp_path):
    fixture = tmp_path / "mmlu.jsonl"
    records = [
        {"question": "Q1?", "choices": ["a", "b", "c", "d"], "answer": 0, "subject": "math"},
        {"question": "Q2?", "choices": ["a", "b", "c", "d"], "answer": 1, "subject": "physics"},
    ]
    fixture.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    tasks = load_mmlu(cache_path=str(fixture), download=False, subjects=["physics"])
    assert len(tasks) == 1
    assert tasks[0].gold == "B"


def test_load_mmlu_limit(tmp_path):
    fixture = tmp_path / "mmlu.jsonl"
    records = [
        {"question": f"Q{i}?", "choices": ["a", "b", "c", "d"], "answer": i % 4, "subject": "s"}
        for i in range(5)
    ]
    fixture.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    tasks = load_mmlu(limit=2, cache_path=str(fixture), download=False)
    assert len(tasks) == 2


def test_load_mmlu_missing_cache_no_download(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_mmlu(cache_path=str(tmp_path / "nope.jsonl"), download=False)

# ---------------------------------------------------------------------------
# BFCL function-calling benchmark
# ---------------------------------------------------------------------------

def test_split_resume_keeps_all_without_retry():
    rows = [
        {"task_id": "t0", "baseline": "A: one-shot", "quality": 1.0},
        {"task_id": "t1", "baseline": "A: one-shot", "quality": 0.0, "error": "HTTP 503"},
    ]
    kept, done = split_resume(rows, retry_errors=False)
    assert len(kept) == 2
    assert done == {"t0", "t1"}

def test_split_resume_retries_error_tasks():
    rows = [
        {"task_id": "t0", "baseline": "A: one-shot", "quality": 1.0},
        {"task_id": "t0", "baseline": "C: adaptive", "quality": 1.0},
        {"task_id": "t1", "baseline": "A: one-shot", "quality": 0.0, "error": "HTTP 503"},
        {"task_id": "t1", "baseline": "C: adaptive", "quality": 1.0},
    ]
    kept, done = split_resume(rows, retry_errors=True)
    assert {row["task_id"] for row in kept} == {"t0"}
    assert done == {"t0"}

def test_score_tool_call_exact():
    gold = json.dumps([{"get_weather": {"city": ["Paris"]}}])
    answer = '{"name": "get_weather", "arguments": {"city": "Paris"}}'
    assert score_tool_call(answer, gold) == 1.0

def test_score_tool_call_wrong_name():
    gold = json.dumps([{"get_weather": {"city": ["Paris"]}}])
    answer = '{"name": "weather", "arguments": {"city": "Paris"}}'
    assert score_tool_call(answer, gold) == 0.0

def test_score_tool_call_wrong_value():
    gold = json.dumps([{"get_weather": {"city": ["Paris"]}}])
    answer = '{"name": "get_weather", "arguments": {"city": "London"}}'
    assert score_tool_call(answer, gold) == 0.0

def test_score_tool_call_extra_argument():
    gold = json.dumps([{"get_weather": {"city": ["Paris"]}}])
    answer = '{"name": "get_weather", "arguments": {"city": "Paris", "units": "metric"}}'
    assert score_tool_call(answer, gold) == 0.0

def test_score_tool_call_missing_required_argument():
    gold = json.dumps([{"search": {"query": ["cats"], "limit": [10]}}])
    answer = '{"name": "search", "arguments": {"query": "cats"}}'
    assert score_tool_call(answer, gold) == 0.0

def test_score_tool_call_optional_param_omitted():
    gold = json.dumps([{"search": {"query": ["cats"], "limit": ["", 10]}}])
    answer = '{"name": "search", "arguments": {"query": "cats"}}'
    assert score_tool_call(answer, gold) == 1.0

def test_score_tool_call_optional_param_provided():
    gold = json.dumps([{"search": {"query": ["cats"], "limit": ["", 10]}}])
    assert score_tool_call(
        '{"name": "search", "arguments": {"query": "cats", "limit": 10}}', gold
    ) == 1.0
    assert score_tool_call(
        '{"name": "search", "arguments": {"query": "cats", "limit": 5}}', gold
    ) == 0.0

def test_score_tool_call_type_coercion():
    gold = json.dumps([{"page": {"index": [3]}}])
    assert score_tool_call('{"name": "page", "arguments": {"index": "3"}}', gold) == 1.0
    assert score_tool_call('{"name": "page", "arguments": {"index": 3.0}}', gold) == 1.0
    reverse = json.dumps([{"page": {"index": ["3"]}}])
    assert score_tool_call('{"name": "page", "arguments": {"index": 3}}', reverse) == 1.0

def test_score_tool_call_bool_strict():
    gold = json.dumps([{"toggle": {"on": [True]}}])
    assert score_tool_call('{"name": "toggle", "arguments": {"on": true}}', gold) == 1.0
    assert score_tool_call('{"name": "toggle", "arguments": {"on": "true"}}', gold) == 0.0
    assert score_tool_call('{"name": "toggle", "arguments": {"on": 1}}', gold) == 0.0

def test_score_tool_call_any_of():
    gold = json.dumps(
        [{"a": {"x": [1]}}, {"math.factorial": {"n": [5]}}]
    )
    answer = '{"name": "math.factorial", "arguments": {"n": 5}}'
    assert score_tool_call(answer, gold) == 1.0

def test_score_tool_call_no_args_function():
    gold = json.dumps([{"get_time": {}}])
    assert score_tool_call('{"name": "get_time", "arguments": {}}', gold) == 1.0
    assert score_tool_call('{"name": "get_time"}', gold) == 1.0

def test_score_tool_call_tolerant_parsing():
    gold = json.dumps([{"get_weather": {"city": ["Paris"]}}])
    # Alternate key names.
    assert score_tool_call('{"tool": "get_weather", "args": {"city": "Paris"}}', gold) == 1.0
    # Protocol wrapper (harness decision content shape).
    wrapped = json.dumps(
        {"action": "ANSWER", "content": {"name": "get_weather", "arguments": {"city": "Paris"}}}
    )
    assert score_tool_call(wrapped, gold) == 1.0
    # Wrapper whose content is a JSON string.
    wrapped_str = json.dumps(
        {"action": "ANSWER", "content": '{"name": "get_weather", "arguments": {"city": "Paris"}}'}
    )
    assert score_tool_call(wrapped_str, gold) == 1.0
    # JSON embedded in prose.
    prose = 'Sure! The call is {"name": "get_weather", "arguments": {"city": "Paris"}}.'
    assert score_tool_call(prose, gold) == 1.0
    # A list of calls scores the first.
    listed = '[{"name": "get_weather", "arguments": {"city": "Paris"}}]'
    assert score_tool_call(listed, gold) == 1.0
    # Garbage scores zero.
    assert score_tool_call("I cannot call functions.", gold) == 0.0
    assert score_tool_call("", gold) == 0.0

def test_bfcl_format_question():
    record = {
        "id": "simple_0",
        "function": [
            {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "dict",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ],
        "question": [[{"role": "user", "content": "What is the weather in Paris?"}]],
    }
    text = bfcl_format_question(record)
    assert "get_weather" in text
    assert "What is the weather in Paris?" in text
    assert "User request:" in text

def _bfcl_fixture(tmp_path, rows):
    fixture = tmp_path / "bfcl.jsonl"
    fixture.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return fixture

def test_load_bfcl_from_fixture(tmp_path):
    fixture = _bfcl_fixture(
        tmp_path,
        [
            {
                "id": "simple_0",
                "function": [{"name": "f", "parameters": {}}],
                "question": [[{"role": "user", "content": "Call f."}]],
                "ground_truth": [{"f": {}}],
            },
            {
                "id": "simple_1",
                "function": [{"name": "g", "parameters": {}}],
                "question": [[{"role": "user", "content": "Call g."}]],
                "ground_truth": [{"g": {"x": [1]}}],
            },
        ],
    )
    tasks = load_bfcl(cache_path=str(fixture), download=False)
    assert [t.task_id for t in tasks] == ["simple_0", "simple_1"]
    assert json.loads(tasks[1].gold) == [{"g": {"x": [1]}}]
    assert "Call f." in tasks[0].question

def test_load_bfcl_limit(tmp_path):
    fixture = _bfcl_fixture(
        tmp_path,
        [
            {
                "id": f"simple_{i}",
                "function": [],
                "question": [[{"role": "user", "content": f"Q{i}"}]],
                "ground_truth": [],
            }
            for i in range(5)
        ],
    )
    tasks = load_bfcl(limit=2, cache_path=str(fixture), download=False)
    assert len(tasks) == 2

def test_load_bfcl_missing_cache_no_download(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_bfcl(cache_path=str(tmp_path / "nope.jsonl"), download=False)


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

# ---------------------------------------------------------------------------
# LiveBench reasoning benchmark
# ---------------------------------------------------------------------------

def _lb_gold(task, answer):
    return json.dumps({"task": task, "answer": answer})

def test_score_livebench_spatial_bold():
    gold = _lb_gold("spatial", "3")
    answer = "Let me think step by step.\n\nThe answer is **3**."
    assert score_livebench(answer, gold) == 1.0

def test_score_livebench_spatial_wrong_number():
    gold = _lb_gold("spatial", "3")
    answer = "There are 2 cuts, so **4** pieces."
    assert score_livebench(answer, gold) == 0.0

def test_score_livebench_spatial_plain_number():
    gold = _lb_gold("spatial", "3")
    assert score_livebench("I count 3 pieces.", gold) == 1.0

def test_score_livebench_web_of_lies():
    gold = _lb_gold("web_of_lies_v2", "no, yes, yes")
    answer = "Reasoning here.\n\n**no, yes, yes**"
    assert score_livebench(answer, gold) == 1.0
    # Wrong sequence.
    assert score_livebench("**yes, yes, yes**", gold) == 0.0
    # Extra leading yes/no words: the last three count.
    assert score_livebench("Does X lie? yes. So: **no, yes, yes**", gold) == 1.0
    # Too few words.
    assert score_livebench("**no, yes**", gold) == 0.0

def test_score_livebench_zebra_solution_tag():
    gold = _lb_gold("zebra_puzzle", "1, filmmaking, police-officer, journalist")
    answer = "Step by step... <solution>1, filmmaking, police-officer, journalist</solution>"
    assert score_livebench(answer, gold) == 1.0

def test_score_livebench_zebra_wrong_token():
    gold = _lb_gold("zebra_puzzle", "1, filmmaking, police-officer, journalist")
    answer = "<solution>2, filmmaking, police-officer, journalist</solution>"
    assert score_livebench(answer, gold) == 0.0

def test_score_livebench_zebra_last_comma_line():
    gold = _lb_gold("zebra_puzzle", "1, filmmaking")
    answer = "Position 1 likes filmmaking.\n1, filmmaking"
    assert score_livebench(answer, gold) == 1.0

def test_score_livebench_case_insensitive():
    gold = _lb_gold("zebra_puzzle", "1, Filmmaking")
    answer = "<solution>1, FILMMAKING</solution>"
    assert score_livebench(answer, gold) == 1.0

def test_score_livebench_bad_gold():
    assert score_livebench("**3**", "not json") == 0.0

def _livebench_fixture(tmp_path, rows):
    fixture = tmp_path / "livebench.jsonl"
    fixture.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return fixture

def test_load_livebench_from_fixture(tmp_path):
    fixture = _livebench_fixture(
        tmp_path,
        [
            {"question_id": "abc123def456abc123def456", "task": "spatial", "turns": ["Q1"], "ground_truth": "3"},
            {"question_id": "zzz999", "task": "web_of_lies_v2", "turns": ["Q2"], "ground_truth": "no, yes"},
        ],
    )
    tasks = load_livebench(cache_path=str(fixture), download=False)
    assert [t.task_id for t in tasks] == ["livebench-abc123def456abc1", "livebench-zzz999"]
    assert json.loads(tasks[0].gold) == {"task": "spatial", "answer": "3"}
    assert tasks[1].question == "Q2"

def test_load_livebench_task_filter(tmp_path):
    fixture = _livebench_fixture(
        tmp_path,
        [
            {"question_id": "a", "task": "spatial", "turns": ["Q1"], "ground_truth": "3"},
            {"question_id": "b", "task": "zebra_puzzle", "turns": ["Q2"], "ground_truth": "1"},
        ],
    )
    tasks = load_livebench(cache_path=str(fixture), download=False, tasks=["zebra_puzzle"])
    assert len(tasks) == 1
    assert json.loads(tasks[0].gold)["task"] == "zebra_puzzle"

def test_load_livebench_limit(tmp_path):
    fixture = _livebench_fixture(
        tmp_path,
        [
            {"question_id": str(i), "task": "spatial", "turns": [f"Q{i}"], "ground_truth": "1"}
            for i in range(5)
        ],
    )
    tasks = load_livebench(limit=2, cache_path=str(fixture), download=False)
    assert len(tasks) == 2

def test_load_livebench_missing_cache_no_download(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_livebench(cache_path=str(tmp_path / "nope.jsonl"), download=False)
