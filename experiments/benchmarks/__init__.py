"""Real benchmark suites for validating the Harness against external models.

Each loader returns a list of :class:`BenchmarkTask` (question plus a gold
answer string). Scoring is numeric where the suite is numeric (GSM8K), using
the standard "extract the final number" convention.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: A number with optional sign, thousands separators, and decimals.
_NUMBER_RE = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class BenchmarkTask:
    """One scored benchmark item."""

    task_id: str
    question: str
    gold: str  # canonical gold answer, normalized (no commas for numbers)


def extract_last_number(text: str) -> str | None:
    """Return the last number in ``text``, normalized (commas stripped).

    The GSM8K evaluation convention: the model's final answer is the last
    number it produced. Handles thousands separators ("1,000" -> "1000")
    and decimals. Returns None when the text contains no number.
    """
    matches = _NUMBER_RE.findall(text)
    if not matches:
        return None
    return matches[-1].replace(",", "")


def numeric_equal(a: str, b: str) -> bool:
    """Compare two normalized numeric strings by float value."""
    try:
        return float(a) == float(b)
    except ValueError:
        return a.strip() == b.strip()


def score_numeric(answer_text: str, gold: str) -> float:
    """1.0 when the last number in the answer equals the gold number."""
    extracted = extract_last_number(answer_text)
    if extracted is None:
        return 0.0
    return 1.0 if numeric_equal(extracted, gold) else 0.0


#: A standalone multiple-choice letter (A-H), case-insensitive.
_CHOICE_RE = re.compile(r"\b([A-Ha-h])\b")


def extract_choice(text: str) -> str | None:
    """Return the last standalone choice letter in ``text``, uppercased.

    Tolerant of the shapes models actually produce: plain letters ("B"),
    sentences ("the answer is B"), and JSON protocol objects
    (``{"action": "ANSWER", "content": "B"}``). Word boundaries keep letters
    inside ordinary words from matching. Returns None when no letter appears.
    """
    matches = _CHOICE_RE.findall(text)
    if not matches:
        return None
    return matches[-1].upper()


def score_choice(answer_text: str, gold: str) -> float:
    """1.0 when the extracted choice letter equals the gold letter."""
    extracted = extract_choice(answer_text)
    if extracted is None:
        return 0.0
    return 1.0 if extracted == gold.strip().upper() else 0.0
