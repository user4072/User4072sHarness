"""Memory consolidation: summarization and pruning of the store.

The initial implementation provides simple, deterministic consolidation rules so
the store stays bounded. Future work can replace these with model-driven
summarization or skill extraction.
"""

from __future__ import annotations

from collections import defaultdict

from ach.memory.memory import MemoryStore


def forget_low_value(
    store: MemoryStore,
    *,
    max_entries: int,
    importance_floor: float = 0.0,
    access_floor: int = 0,
) -> list[str]:
    """Remove low-importance, rarely-accessed entries to bound store size.

    Returns the ids of removed entries.
    """
    candidates: list = []
    for entry in store.all():
        if entry.importance <= importance_floor and entry.access_count <= access_floor:
            candidates.append((entry.created_at, entry.id))
    candidates.sort()  # oldest first
    removed = []
    overflow = len(store) - max_entries
    for _, entry_id in candidates:
        if overflow <= 0:
            break
        store.remove(entry_id)
        removed.append(entry_id)
        overflow -= 1
    return removed


def summarize_kinds(store: MemoryStore) -> dict[str, int]:
    """Count entries by kind. Useful as a coarse-grained view of the store."""
    counts: dict[str, int] = defaultdict(int)
    for entry in store.all():
        counts[entry.kind] += 1
    return dict(counts)
