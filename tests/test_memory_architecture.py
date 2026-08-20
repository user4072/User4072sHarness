"""Tests for Sections 12-13 memory architecture and memory pressure."""

from __future__ import annotations

from ach.memory.architecture import (
    MEMORY_KINDS,
    MemoryView,
    PressureReport,
    apply_pressure,
)
from ach.memory.memory import MemoryStore


def test_memory_kinds_match_spec():
    assert MEMORY_KINDS == ("episodic", "semantic", "procedural", "task", "structural")


# -- Section 12: memory views ------------------------------------------------


def _store() -> MemoryStore:
    store = MemoryStore()
    store.add("the cat sat on the mat", kind="episodic", tags=("animal",))
    store.add("cats are mammals", kind="semantic", tags=("animal",))
    store.add("to add, combine the numbers", kind="procedural", tags=("math",))
    store.add("current goal is arithmetic", kind="task")
    store.add("solver then critic worked", kind="structural")
    return store


def test_view_all_by_default():
    store = _store()
    view = MemoryView(store)
    assert len(view) == 5


def test_view_filters_by_kind():
    store = _store()
    view = MemoryView(store, kinds=("episodic", "semantic"))
    kinds = {entry.kind for entry in view.entries()}
    assert kinds == {"episodic", "semantic"}
    assert len(view) == 2


def test_view_filters_by_tags():
    store = _store()
    view = MemoryView(store, tags=("animal",))
    assert len(view) == 2
    assert {entry.kind for entry in view.entries()} == {"episodic", "semantic"}


def test_view_relevant_stays_inside_the_slice():
    store = _store()
    view = MemoryView(store, kinds=("semantic",))
    hits = view.relevant("cat mammals")
    assert hits and all(entry.kind == "semantic" for entry in hits)
    # The episodic "cat" entry must not leak into a semantic-only view.
    assert all("mammals" in entry.content for entry in hits)


# -- Section 13: memory pressure --------------------------------------------


def test_pressure_summarizes_old_episodes():
    store = MemoryStore()
    for index in range(6):
        store.add(f"episode {index}", kind="episodic", importance=0.1)
    procedural = store.add("add numbers", kind="procedural", importance=0.9)
    for _ in range(3):
        store.get(procedural.id)  # build access_count

    report = apply_pressure(store, max_entries=3)

    assert isinstance(report, PressureReport)
    assert report.before == 7
    assert report.after == 3
    assert report.summarized_episodes == 6
    assert report.summary_entry is not None
    assert report.promotion_candidates == [procedural.id]
    # The summaries survive; the raw episodes are gone.
    kinds = {entry.kind for entry in store.all()}
    assert "episodic" not in kinds
    assert "semantic" in kinds


def test_pressure_forgets_low_value_entries():
    store = MemoryStore()
    ids = []
    for index in range(5):
        ids.append(store.add(f"fact {index}", kind="semantic", importance=0.1).id)

    report = apply_pressure(store, max_entries=2)

    assert report.summarized_episodes == 0
    assert len(report.forgotten) == 3
    assert report.after == 2
    # Oldest entries are forgotten first.
    assert report.forgotten == ids[:3]


def test_pressure_retains_high_value_entries():
    store = MemoryStore()
    for index in range(4):
        store.add(f"important {index}", kind="semantic", importance=0.9)

    report = apply_pressure(store, max_entries=2)

    # Nothing is cheap enough to summarize or forget: the store stays over
    # capacity rather than discarding valuable memory.
    assert report.forgotten == []
    assert report.summarized_episodes == 0
    assert report.after == 4


def test_pressure_noop_when_within_capacity():
    store = MemoryStore()
    store.add("only one", kind="episodic", importance=0.1)
    report = apply_pressure(store, max_entries=5)
    assert report.before == report.after == 1
    assert report.forgotten == []
    assert report.summarized_episodes == 0
