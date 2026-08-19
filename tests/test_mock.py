"""Tests for the mock engine's fallibility and uncertainty regimes."""

from __future__ import annotations

import json

from ach.inference.mock import MockEngine


def _payload(engine: MockEngine, prompt: str = "What is 2 + 2?") -> dict:
    return json.loads(engine.infer(prompt).text)


def test_correct_answer_reports_zero_uncertainty_when_calibrated():
    engine = MockEngine(solver_error_rate=0.0, calibrated=True, seed=1)
    payload = _payload(engine)
    assert payload["content"] == "4"
    assert payload["uncertainty"] == 0.0


def test_calibrated_wrong_answer_reports_high_uncertainty():
    engine = MockEngine(solver_error_rate=1.0, calibrated=True, seed=1)
    payload = _payload(engine)
    assert payload["content"] != "4"
    # Mistake probabilities are 0.3/0.2, so uncertainty is 0.7 or 0.8.
    assert payload["uncertainty"] in (0.7, 0.8)


def test_uncertainty_none_omits_field():
    engine = MockEngine(solver_uncertainty=None, seed=1)
    payload = _payload(engine)
    assert "uncertainty" not in payload


def test_constant_uncertainty_overrides():
    engine = MockEngine(solver_uncertainty=0.25, solver_error_rate=1.0, seed=1)
    payload = _payload(engine)
    assert payload["uncertainty"] == 0.25
    assert payload["content"] != "4"  # error still injected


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
