"""Tests for the mock engine's fallibility and uncertainty regimes."""

from __future__ import annotations

import json

import pytest

from ach.inference.mock import MockEngine


def _payload(engine: MockEngine, prompt: str = "What is 2 + 2?") -> dict:
    return json.loads(engine.infer(prompt).text)


def test_correct_answer_reports_zero_uncertainty_when_calibrated():
    engine = MockEngine(solver_error_rate=0.0, uncertainty_mode="calibrated", seed=1)
    payload = _payload(engine)
    assert payload["content"] == "4"
    assert payload["uncertainty"] == 0.0


def test_calibrated_wrong_answer_reports_high_uncertainty():
    engine = MockEngine(solver_error_rate=1.0, uncertainty_mode="calibrated", seed=1)
    payload = _payload(engine)
    assert payload["content"] != "4"
    # Mistake probabilities are 0.3/0.2, so uncertainty is 0.7 or 0.8.
    assert payload["uncertainty"] in (0.7, 0.8)


def test_flat_mode_reports_constant_uncertainty():
    engine = MockEngine(solver_error_rate=0.6, uncertainty_mode="flat", seed=1)
    payload = _payload(engine)
    # Flat report is 0.5 * (1 + error_rate) regardless of the actual draw.
    assert payload["uncertainty"] == pytest.approx(0.8)


def test_difficulty_overrides_error_rate_per_task():
    difficulty = {"2 + 2": 1.0}
    engine = MockEngine(solver_error_rate=0.0, difficulty=difficulty, seed=1)
    assert engine.error_rate_for("What is 2 + 2?") == 1.0
    assert engine.error_rate_for("What is 3 + 3?") == 0.0
    # The hard task is always wrong; the easy task is always right.
    assert _payload(engine, "What is 2 + 2?")["content"] != "4"
    assert _payload(engine, "What is 3 + 3?")["content"] == "6"


def test_task_key_fn():
    assert MockEngine.task_key_fn("What is 17 * 23? Reply.") == "17 * 23"
    assert MockEngine.task_key_fn("no arithmetic here") is None


def test_uncertainty_none_omits_field():
    engine = MockEngine(solver_uncertainty=None, seed=1)
    payload = _payload(engine)
    assert "uncertainty" not in payload


def test_constant_uncertainty_overrides():
    engine = MockEngine(solver_uncertainty=0.25, solver_error_rate=1.0, seed=1)
    payload = _payload(engine)
    assert payload["uncertainty"] == 0.25
    assert payload["content"] != "4"  # error still injected


def test_invalid_uncertainty_mode_rejected():
    with pytest.raises(ValueError):
        MockEngine(uncertainty_mode="optimistic")


def test_critic_flags_wrong_claim():
    engine = MockEngine(seed=1)
    prompt = (
        "You are critic agent x. Independently verify this claim.\n"
        "Original problem: What is 2 + 2?\n"
        "Claim: 5\n"
    )
    payload = _payload(engine, prompt)
    assert payload["verdict"] == "INCORRECT"
    assert payload["correction"] == "4"


def test_critic_accepts_correct_claim():
    engine = MockEngine(seed=1)
    prompt = (
        "You are critic agent x. Independently verify this claim.\n"
        "Original problem: What is 2 + 2?\n"
        "Claim: 4\n"
    )
    payload = _payload(engine, prompt)
    assert payload["verdict"] == "CORRECT"
