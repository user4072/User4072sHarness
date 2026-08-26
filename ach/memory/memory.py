"""Memory subsystem: a simple store plus retrieval over a vector-free index.

Memory is not a single global text buffer; it exposes typed entries that can be
filtered by kind and relevance to the agent's current context.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Iterable
from typing import Any

from ach.core.types import MemoryEntry


class MemoryStore:
    """A flat, in-process memory store keyed by entry id."""

    def __init__(self) -> None:
        self._entries: dict[str, MemoryEntry] = {}
        # Monotonic counter: len-based ids collide after removals.
        self._counter = itertools.count(1)

    def add(
        self,
        content: Any,
        kind: str = "episodic",
        importance: float = 1.0,
        tags: Iterable[str] = (),
        entry_id: str | None = None,
    ) -> MemoryEntry:
        entry = MemoryEntry(
            id=entry_id or f"m{next(self._counter):04d}",
            content=content,
            kind=kind,
            importance=importance,
            created_at=time.time(),
            access_count=0,
            tags=list(tags),
        )
        self._entries[entry.id] = entry
        return entry

    def get(self, entry_id: str) -> MemoryEntry | None:
        entry = self._entries.get(entry_id)
        if entry is not None:
            entry.access_count += 1
        return entry

    def all(self) -> list[MemoryEntry]:
        return list(self._entries.values())

    def filter(
        self,
        kind: str | None = None,
        tags: Iterable[str] = (),
        min_importance: float | None = None,
    ) -> list[MemoryEntry]:
        tag_set = set(tags)
        result: list[MemoryEntry] = []
        for entry in self._entries.values():
            if kind is not None and entry.kind != kind:
                continue
            if tag_set and not tag_set.intersection(entry.tags):
                continue
            if min_importance is not None and entry.importance < min_importance:
                continue
            result.append(entry)
        return result

    def remove(self, entry_id: str) -> None:
        self._entries.pop(entry_id, None)

    def __len__(self) -> int:
        return len(self._entries)
