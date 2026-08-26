"""Memory architecture and memory pressure (Sections 12-13).

Section 12: memory is not a single global text buffer. It is a distributed,
typed system — each agent receives a *memory view* rather than seeing all
memory. The canonical kinds:

    episodic     specific previous events
    semantic     generalized knowledge
    procedural   reusable skills and procedures
    task         current task state
    structural   successful agent organizations and strategies

Section 13: memory is also a *resource* with a cost. Under pressure the
Harness decides what to retain, what to forget, what to summarize, what to
promote toward a skill, and what to discard — memory pressure analogous to
resource pressure in an operating system.

``MemoryView`` implements the read side (an agent-scoped projection of the
store); ``apply_pressure`` implements the write side (the pressure valve).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from ach.memory.consolidation import forget_low_value
from ach.memory.memory import MemoryStore
from ach.memory.retrieval import LexicalRetriever

#: The five canonical memory kinds of Section 12.
MEMORY_KINDS: tuple[str, ...] = (
    "episodic",
    "semantic",
    "procedural",
    "task",
    "structural",
)


class MemoryView:
    """An agent-scoped projection of a store (Section 12).

    The view hides everything outside its kind/tag filter, so an agent sees
    only the slice of memory relevant to its role. ``relevant(query)``
    returns the top-k lexical matches inside that slice.
    """

    def __init__(
        self,
        store: MemoryStore,
        kinds: Iterable[str] | None = None,
        tags: Iterable[str] = (),
        k: int = 5,
    ):
        self.store = store
        self.kinds = tuple(kinds) if kinds is not None else None
        self.tags = tuple(tags)
        self.k = k

    def entries(self) -> list:
        """All entries visible through this view."""
        visible: list = []
        for kind in self.kinds if self.kinds is not None else (None,):
            visible.extend(self.store.filter(kind=kind, tags=self.tags))
        if self.kinds is None and not self.tags:
            return self.store.all()
        seen: set[str] = set()
        unique: list = []
        for entry in visible:
            if entry.id not in seen:
                seen.add(entry.id)
                unique.append(entry)
        return unique

    def relevant(self, query: str) -> list:
        """Top-k lexical matches inside the view."""
        allowed = {entry.id for entry in self.entries()}
        hits = LexicalRetriever(self.store).top_k(query, k=self.k)
        return [entry for entry in hits if entry.id in allowed]

    def __len__(self) -> int:
        return len(self.entries())


@dataclass(slots=True)
class PressureReport:
    """What the pressure valve did (Section 13)."""

    before: int
    after: int
    forgotten: list[str] = field(default_factory=list)
    summarized_episodes: int = 0
    summary_entry: str | None = None
    promotion_candidates: list[str] = field(default_factory=list)


def apply_pressure(
    store: MemoryStore,
    *,
    max_entries: int,
    promote_access_floor: int = 3,
    summarize_batch: int = 4,
    importance_floor: float = 0.5,
) -> PressureReport:
    """Relieve memory pressure: summarize, then forget, and flag promotions.

    The valve acts in value order, mirroring Section 13's decisions:

    - **promote** — procedural entries accessed at least
      ``promote_access_floor`` times are reported as skill candidates (the
      skill library owns actual promotion; pressure only nominates).
    - **summarize** — while the store is over capacity and at least
      ``summarize_batch`` low-importance episodic entries exist, the oldest
      batch is compressed into one semantic summary entry (information is
      retained, entries are saved).
    - **forget/discard** — remaining overflow is resolved by
      :func:`forget_low_value`: low-importance, rarely-accessed entries go,
      oldest first.

    What survives is **retained**. Returns a :class:`PressureReport`.
    """
    before = len(store)
    report = PressureReport(before=before, after=before)

    # 1. Promote: well-used procedural memory is skill material.
    for entry in store.filter(kind="procedural"):
        if entry.access_count >= promote_access_floor:
            report.promotion_candidates.append(entry.id)

    # 2. Summarize: compress old episodes into one semantic entry.
    while len(store) > max_entries:
        episodes = sorted(
            (
                entry
                for entry in store.filter(kind="episodic")
                if entry.importance < importance_floor
            ),
            key=lambda entry: entry.created_at,
        )
        batch = episodes[:summarize_batch]
        if len(batch) < min(summarize_batch, 2):
            break
        summary = store.add(
            f"summary of {len(batch)} episodes: "
            + "; ".join(str(entry.content)[:40] for entry in batch),
            kind="semantic",
            # Slightly above the floor so the valve's own forget pass does
            # not immediately discard what it just compressed.
            importance=importance_floor + 0.1,
            tags=("summarized",),
        )
        for entry in batch:
            store.remove(entry.id)
        report.summarized_episodes += len(batch)
        report.summary_entry = summary.id

    # 3. Forget/discard: low-value entries until within capacity.
    report.forgotten = forget_low_value(
        store, max_entries=max_entries, importance_floor=importance_floor
    )

    report.after = len(store)
    return report
