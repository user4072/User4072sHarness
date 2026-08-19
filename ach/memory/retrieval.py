"""Retrieval strategies over a :class:`MemoryStore`.

The initial version uses lexical overlap (token/Jaccard relevance). This keeps the
Harness dependency-free while still providing a meaningful retrieval signal. A
vector-based backend can replace or augment this module later without touching the
rest of the system.
"""

from __future__ import annotations

import re
from typing import Any

from ach.memory.memory import MemoryStore


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokens(text: Any) -> set[str]:
    if not isinstance(text, str):
        text = str(text)
    return set(t.lower() for t in _TOKEN_RE.findall(text))


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    common = len(a & b)
    union = len(a | b)
    return common / union if union else 0.0


class LexicalRetriever:
    """Retrieve memory entries most lexically similar to a query."""

    def __init__(self, store: MemoryStore):
        self.store = store

    def top_k(self, query: Any, k: int = 5, kind: str | None = None) -> list:
        query_tokens = _tokens(query)
        scored: list[tuple[float, Any]] = []
        for entry in self.store.all():
            if kind is not None and entry.kind != kind:
                continue
            score = jaccard(query_tokens, _tokens(entry.content))
            if score > 0.0:
                scored.append((score, entry))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _, entry in scored[:k]]
