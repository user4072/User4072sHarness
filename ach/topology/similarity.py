"""Similarity-based connectivity (Section 9.2).

A lexical-similarity proxy for the state/goal/memory similarity described in the
spec. Used by later phases to form non-local edges.
"""

from __future__ import annotations

from typing import Any

from ach.memory.retrieval import _tokens, jaccard  # noqa: F401  (re-export)


def similarity(a: Any, b: Any) -> float:
    """Return a similarity score in [0,1] between two states/descriptions."""
    return jaccard(_tokens(a), _tokens(b))
