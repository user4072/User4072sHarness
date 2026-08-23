"""Tests for the FormalMATH-Lite loader and prompt conventions."""

from __future__ import annotations

import json

import pytest

from experiments.benchmarks.formalmath import (
    PROMPT_PREFIX,
    FormalMATHTask,
    clean_completion,
    load_formalmath,
    split_autoformalization,
)

SAMPLE_RECORDS = [
    {
        "source": "blue_prove",
        "refined_statement": "informal math text",
        "theorem_names": "theorem_proving_zh_blue_735",
        "autoformalization": (
            "import Mathlib\n\nopen Real Set\n\n"
            "theorem algebra_569189 (x : ℝ) :\n"
            "  |sqrt (x^2 + x + 1) - sqrt (x^2 - x + 1)| < 1 := by"
        ),
        "compiler_feedback_bool": True,
        "compiler_feedback": "",
        "domain": "algebra",
        "solution": "natural language solution",
    },
    {
        "source": "omni",
        "refined_statement": "another",
        "theorem_names": "omni_1",
        "autoformalization": (
            "import Mathlib\n\ndef my_helper : Nat := 1\n\n"
            "theorem uses_helper : my_helper = 1 := by"
        ),
        "domain": "number theory",
        "solution": "ref",
    },
]


@pytest.fixture()
def cache_file(tmp_path):
    path = tmp_path / "formalmath.json"
    path.write_text(json.dumps(SAMPLE_RECORDS), encoding="utf-8")
    return str(path)


def test_split_context_theorem():
    ctx, stmt = split_autoformalization(
        "import Mathlib\n\nopen Real\n\ntheorem t : 1 = 1 := by"
    )
    assert ctx == "import Mathlib\n\nopen Real\n\n"
    assert stmt == "theorem t : 1 = 1 := by"


def test_split_context_def_fallback():
    ctx, stmt = split_autoformalization("import Mathlib\n\ndef f : Nat := by")
    assert ctx == "import Mathlib\n\n"
    assert stmt == "def f : Nat := by"


def test_split_context_no_declaration():
    ctx, stmt = split_autoformalization("import Mathlib\n")
    assert ctx == ""
    assert stmt == "import Mathlib\n"


def test_load_tasks(cache_file):
    tasks = load_formalmath(cache_path=cache_file)
    assert len(tasks) == 2
    task = tasks[0]
    assert isinstance(task, FormalMATHTask)
    assert task.task_id == "formalmath-0"
    assert task.theorem_name == "theorem_proving_zh_blue_735"
    assert task.context == "import Mathlib\n\nopen Real Set\n\n"
    assert task.statement.startswith("theorem algebra_569189")
    assert task.statement.endswith(":= by")
    assert task.domain == "algebra"
    assert task.source == "blue_prove"
    assert task.reference == "natural language solution"


def test_autoformalization_round_trip(cache_file):
    task = load_formalmath(cache_path=cache_file)[0]
    assert task.autoformalization == SAMPLE_RECORDS[0]["autoformalization"]


def test_prompt_matches_official_format(cache_file):
    task = load_formalmath(cache_path=cache_file)[0]
    assert task.prompt == (
        "\nComplete the following Lean 4 code:\n```lean4\n"
        + SAMPLE_RECORDS[0]["autoformalization"]
    )
    assert PROMPT_PREFIX.endswith("```lean4\n")


def test_limit(cache_file):
    assert len(load_formalmath(limit=1, cache_path=cache_file)) == 1


def test_missing_cache_without_download(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_formalmath(
            cache_path=str(tmp_path / "nope.json"), download=False
        )


def test_clean_completion_strips_fences():
    raw = "  exact Nat.rfl\n```\n\nThis proof uses reflexivity."
    assert clean_completion(raw) == "  exact Nat.rfl\n"


def test_clean_completion_no_fence_keeps_all():
    assert clean_completion("exact Nat.rfl") == "exact Nat.rfl"


def test_def_based_task_keeps_def_in_context(cache_file):
    # Official semantics: split on the first 'theorem'; a preceding 'def'
    # stays in the context (it is needed to state the theorem).
    task = load_formalmath(cache_path=cache_file)[1]
    assert task.context == "import Mathlib\n\ndef my_helper : Nat := 1\n\n"
    assert task.statement.startswith("theorem uses_helper")
