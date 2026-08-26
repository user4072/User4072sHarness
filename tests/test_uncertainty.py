"""Tests for self-consistency uncertainty estimation."""

from __future__ import annotations

import pytest

from ach.core.agent import Agent
from ach.core.types import Decision, DecisionKind, StepStats
from ach.core.uncertainty import (
    SelfConsistencyEstimator,
    trace_disagreement,
    vote_margin,
)
from ach.inference.base import InferenceEngine, InferenceResult


class ScriptedEngine(InferenceEngine):
    """Returns a fixed sequence of answers, one per infer() call."""

    name = "scripted"

    def __init__(self, answers: list[str]):
        self.answers = list(answers)
        self.calls = 0

    def infer(self, prompt, budget=None, response_format=None):
        answer = self.answers[self.calls % len(self.answers)]
        self.calls += 1
        return InferenceResult(text=answer, stats=StepStats(total_tokens=1))


def _agent(engine):
    return Agent(id="a", goal="g", engine=engine)


def test_all_agree_gives_zero_uncertainty():
    engine = ScriptedEngine(['{"action":"ANSWER","content":"42"}'])
    agent = _agent(engine)
    first = Decision(kind=DecisionKind.ANSWER, content="42")
    estimator = SelfConsistencyEstimator(samples=3)
    result = estimator.estimate(agent, first)
    assert result.uncertainty == 0.0
    assert result.consensus == "42"
    assert result.n_samples == 3
    # Two extra samples were taken (samples=3 total, first already given).
    assert len(agent.samples) == 2


def test_disagreement_gives_positive_uncertainty():
    engine = ScriptedEngine(
        ['{"action":"ANSWER","content":"41"}', '{"action":"ANSWER","content":"42"}']
    )
    agent = _agent(engine)
    first = Decision(kind=DecisionKind.ANSWER, content="42")
    estimator = SelfConsistencyEstimator(samples=3)
    result = estimator.estimate(agent, first)
    # answers: 42, 41, 42 -> most common 42 appears 2/3 -> uncertainty 1/3
    assert abs(result.uncertainty - (1.0 - 2.0 / 3.0)) < 1e-9
    assert result.consensus == "42"


def test_consensus_is_majority_vote():
    engine = ScriptedEngine(
        ['{"action":"ANSWER","content":"7"}', '{"action":"ANSWER","content":"7"}']
    )
    agent = _agent(engine)
    first = Decision(kind=DecisionKind.ANSWER, content="9")
    estimator = SelfConsistencyEstimator(samples=3)
    result = estimator.estimate(agent, first)
    # answers: 9, 7, 7 -> majority is 7
    assert result.consensus == "7"
    assert abs(result.uncertainty - (1.0 - 2.0 / 3.0)) < 1e-9


def test_needs_at_least_two_samples():
    with pytest.raises(ValueError):
        SelfConsistencyEstimator(samples=1)


def test_budget_exhaustion_stops_sampling():
    engine = ScriptedEngine(['{"action":"ANSWER","content":"42"}'])
    agent = _agent(engine)
    first = Decision(kind=DecisionKind.ANSWER, content="42")
    estimator = SelfConsistencyEstimator(samples=5)

    allocations = iter([1.0, 0.0, 0.0, 0.0])
    result = estimator.estimate(agent, first, allocate=lambda: next(allocations))
    # Only one extra sample taken before budget hit zero.
    assert len(agent.samples) == 1
    assert result.n_samples == 2
    assert result.uncertainty == 0.0


def test_agreement_reported():
    engine = ScriptedEngine(
        ['{"action":"ANSWER","content":"41"}', '{"action":"ANSWER","content":"42"}']
    )
    agent = _agent(engine)
    first = Decision(kind=DecisionKind.ANSWER, content="42")
    result = SelfConsistencyEstimator(samples=3).estimate(agent, first)
    assert abs(result.agreement - 2.0 / 3.0) < 1e-9


def test_vote_margin():
    assert vote_margin(["4", "4", "4"]) == 1.0
    assert abs(vote_margin(["4", "4", "5"]) - 2.0 / 3.0) < 1e-9
    assert abs(vote_margin(["4", "5", "6"]) - 1.0 / 3.0) < 1e-9
    assert vote_margin([]) == 0.0
    # Empty votes count against the margin.
    assert vote_margin(["", "", "4"]) == 1.0 / 3.0


def test_trace_disagreement_identical_traces():
    traces = ["first add 2 and 2 to get 4", "first add 2 and 2 to get 4"]
    assert trace_disagreement(traces) == 0.0


def test_trace_disagreement_disjoint_traces():
    traces = ["alpha beta gamma", "one two three"]
    assert trace_disagreement(traces) == 1.0


def test_trace_disagreement_partial_overlap():
    traces = ["add 2 and 2", "add 3 and 3"]
    value = trace_disagreement(traces)
    assert value is not None and 0.0 < value < 1.0


def test_trace_disagreement_needs_two_traces():
    assert trace_disagreement(["only one"]) is None
    assert trace_disagreement([]) is None
    # Empty/whitespace traces are dropped.
    assert trace_disagreement(["a b", "", "   "]) is None
