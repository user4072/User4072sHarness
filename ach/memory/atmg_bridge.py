"""Bridge an external memory provider into the ach memory contract.

The Adaptive Cognitive Harness (this package) owns the *will*:
adaptation, orchestration, scheduling.  An external memory system —
e.g. the ATMG temporal memory graph (Associative Temporal Memory
Graph, `E:\\projects\\ATMG`) — owns the *substrate*: how experience
is stored, associated and retrieved.  This module is the seam
between them; it is deliberately dependency-free.

The provider protocol (duck-typed, no imports needed):

    add(content, kind, importance, tags, entry_id) -> MemoryEntry
    get(entry_id) -> MemoryEntry | None
    all() -> list[MemoryEntry]
    filter(kind, tags, min_importance) -> list[MemoryEntry]
    remove(entry_id) -> None
    __len__() -> int

i.e. exactly the MemoryStore surface, with entries shaped like
`ach.core.types.MemoryEntry`.  An ATMG `LiveMemory` (atmg/npc/
memory_runtime.py) satisfies it structurally, so the two projects
compose without either importing the other: the harness passes the
object, the store contract guarantees the behavior.

`ProviderMemoryStore` wraps such a provider for ach consumers that
type-check against MemoryStore; `retrieve_into` is the read-side
helper the runtime currently lacks: it projects a provider query
into an agent's memory_view (the prompt lines) before reason().
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from ach.core.types import MemoryEntry
from ach.memory.memory import MemoryStore


class ProviderMemoryStore(MemoryStore):
    """A MemoryStore facade over an external memory provider.

    Writes forward to the provider (so external memory stays the
    single source of truth); reads snapshot the provider's entries.
    The facade exists so ach consumers that expect a MemoryStore
    (views, pressure policies) work unchanged over external memory.
    """

    def __init__(self, provider: Any) -> None:
        self._provider = provider

    def add(
        self,
        content: Any,
        kind: str = "episodic",
        importance: float = 1.0,
        tags: Iterable[str] = (),
        entry_id: str | None = None,
    ) -> MemoryEntry:
        return _as_entry(self._provider.add(
            content, kind=kind, importance=importance, tags=tags,
            entry_id=entry_id))

    def get(self, entry_id: str) -> MemoryEntry | None:
        return _as_entry(self._provider.get(entry_id))

    def all(self) -> list[MemoryEntry]:
        return [_as_entry(e) for e in self._provider.all()]

    def filter(
        self,
        kind: str | None = None,
        tags: Iterable[str] = (),
        min_importance: float | None = None,
    ) -> list[MemoryEntry]:
        return [_as_entry(e) for e in self._provider.filter(
            kind=kind, tags=tags, min_importance=min_importance)]

    def remove(self, entry_id: str) -> None:
        self._provider.remove(entry_id)

    def __len__(self) -> int:
        return len(self._provider)


def _as_entry(e: Any) -> MemoryEntry:
    """Coerce a provider entry (MemoryEntry or dict) into a
    MemoryEntry, so both shape conventions interoperate."""
    if e is None:
        return None
    if isinstance(e, MemoryEntry):
        return e
    return MemoryEntry(
        id=str(e["id"]),
        content=e["content"],
        kind=e.get("kind", "episodic"),
        importance=float(e.get("importance", 1.0)),
        created_at=float(e.get("created_at", 0.0)),
        access_count=int(e.get("access_count", 0)),
        tags=list(e.get("tags", ())),
    )


def retrieve_into(
    memory_view: list[str],
    query: str,
    provider: Any,
    k: int = 5,
    render: Callable[[Any], str] | None = None,
) -> list[str]:
    """Project a provider retrieval into an agent's memory_view.

    The runtime writes memories but never reads them back into
    prompts; this is the read side.  provider.retrieve(query, k)
    -> list[item] supplies the items; render(item) -> str renders
    each (default: str(item)).  Returns the updated view (also
    mutated in place, matching how the runtime appends state).
    """
    items = provider.retrieve(query, k) if hasattr(provider, "retrieve") else []
    if render is None:
        render = str
    memory_view.extend(render(item) for item in items[:k])
    return memory_view
