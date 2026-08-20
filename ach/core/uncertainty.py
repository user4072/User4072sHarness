"""Uncertainty estimation that does not trust the model's self-report.

Small local models frequently ignore the structured-output protocol and omit the
``uncertainty`` field. Rather than let the adaptive policy go blind, the Harness
can *measure* uncertainty itself by sampling the solver repeatedly and treating
disagreement among samples as evidence of uncertainty (self-consistency).

This is a runtime-level mechanism: the signal is produced by the Harness, not by
the model, so it works across backends.

The estimator returns both an uncertainty scalar and the majority-vote
``consensus`` answer. The consensus is the whole point of self-consistency: it is
more reliable than any single sample, so the runtime should adopt it when no
critic is spawned.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ach.core.agent import Agent
    from ach.core.types import Decision


def normalize_answer(text: str) -> str:
    """Normalize an answer for comparison: trim, lowercase, collapse whitespace."""
    return " ".join(text.strip().lower().split())


# Backwards-compatible internal alias.
_normalize = normalize_answer


def majority_vote(answers: list[str]) -> str:
    """Return the most common answer by normalized majority vote.

    Ties resolve to the answer that appeared first. Empty input yields "".
    Used by the ensemble escalation to aggregate parallel solvers.
    """
    originals: dict[str, str] = {}
    normalized: list[str] = []
    for answer in answers:
        key = normalize_answer(answer)
        if not key:
            continue
        normalized.append(key)
        originals.setdefault(key, answer.strip())
    if not normalized:
        return ""
    top_key, _count = Counter(normalized).most_common(1)[0]
    return originals[top_key]


def vote_margin(answers: list[str]) -> float:
    """Fraction of votes held by the majority answer (1.0 = unanimous).

    Empty votes count against the margin: a split or silent vote is weak
    evidence. Returns 0.0 when there are no votes at all.
    """
    normalized = [normalize_answer(answer) for answer in answers]
    non_empty = [answer for answer in normalized if answer]
    if not non_empty:
        return 0.0
    _top_key, count = Counter(non_empty).most_common(1)[0]
    return count / len(normalized)


_WORD_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def _tokenize(text: str) -> set[str]:
    """Lowercase word/number tokens of a reasoning trace."""
    return set(_WORD_RE.findall(text.lower()))


def trace_disagreement(traces: list[str]) -> float | None:
    """Uncertainty from disagreement across the model's own reasoning traces.

    Reasoning models expose their chain of thought; when the same prompt
    yields traces that diverge (different intermediate values, different
    paths), the answer is less trustworthy even if the final answers happen
    to agree. The signal is ``1 - mean pairwise Jaccard similarity`` over the
    traces' token sets: 0.0 for identical wording, approaching 1.0 for
    disjoint traces. Returns None when fewer than two non-empty traces exist
    (no signal), so callers can fall back to answer-level disagreement.
    """
    token_sets = [_tokenize(trace) for trace in traces if trace and trace.strip()]
    token_sets = [tokens for tokens in token_sets if tokens]
    if len(token_sets) < 2:
        return None
    similarities: list[float] = []
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            union = len(token_sets[i] | token_sets[j])
            similarities.append(
                len(token_sets[i] & token_sets[j]) / union if union else 0.0
            )
    return 1.0 - sum(similarities) / len(similarities)


@dataclass(slots=True)
class ConsistencyResult:
    """Outcome of a self-consistency measurement."""

    uncertainty: float
    # The original (un-normalized) text of the most common answer, or "".
    consensus: str
    n_samples: int
    # Fraction of samples matching the consensus (1.0 = unanimous).
    agreement: float = 0.0


class SelfConsistencyEstimator:
    """Estimate uncertainty from agreement across repeated solver samples.

    ``uncertainty = 1 - (count of most common answer) / (number of samples)``.

    All samples agreeing yields 0.0 (confident); a perfectly split vote yields a
    value approaching 1.0. The ``consensus`` is the original text of the most
    common answer, so the runtime can adopt a better answer than any single sample.

    Each extra sample spends whatever the caller's ``allocate`` callback grants.
    The adaptive policy grants only its cheap ``probe_cost`` per sample, since a
    probe needs an answer, not reasoning (Sections 17, 20, 29).
    """

    def __init__(self, samples: int = 3):
        if samples < 2:
            raise ValueError("self-consistency needs at least 2 samples")
        self.samples = samples

    def estimate(
        self,
        agent: "Agent",
        first_decision: "Decision",
        budget: float | None = None,
        allocate=None,
    ) -> ConsistencyResult:
        # normalized answer -> first original text seen with that normalization
        originals: dict[str, str] = {}
        normalized: list[str] = []

        def record(content: str) -> None:
            key = normalize_answer(content)
            normalized.append(key)
            originals.setdefault(key, content.strip())

        record(first_decision.content)
        for _ in range(self.samples - 1):
            step_budget = allocate() if allocate is not None else budget
            if step_budget is not None and step_budget <= 0:
                break  # budget exhausted; estimate from samples taken so far
            decision = agent.resample(budget=step_budget)
            record(decision.content)

        non_empty = [a for a in normalized if a]
        if not non_empty:
            return ConsistencyResult(
                uncertainty=1.0, consensus="", n_samples=len(normalized), agreement=0.0
            )

        counts = Counter(non_empty)
        top_key, most_common = counts.most_common(1)[0]
        agreement = most_common / len(normalized)
        return ConsistencyResult(
            uncertainty=1.0 - agreement,
            consensus=originals.get(top_key, ""),
            n_samples=len(normalized),
            agreement=agreement,
        )
