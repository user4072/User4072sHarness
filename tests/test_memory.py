"""Tests for the memory subsystem."""

from __future__ import annotations

from ach.memory.consolidation import forget_low_value, summarize_kinds
from ach.memory.memory import MemoryStore
from ach.memory.retrieval import LexicalRetriever, jaccard


def test_memory_add_and_get():
    store = MemoryStore()
    entry = store.add("the cat sat on the mat", kind="episodic")
    assert entry.id in {e.id for e in store.all()}
    fetched = store.get(entry.id)
    assert fetched is not None
    assert fetched.content == "the cat sat on the mat"
    assert fetched.access_count == 1


def test_memory_filter_by_kind():
    store = MemoryStore()
    store.add("a", kind="episodic")
    store.add("b", kind="semantic")
    store.add("c", kind="episodic")
    episodic = store.filter(kind="episodic")
    assert len(episodic) == 2


def test_memory_filter_by_tags():
    store = MemoryStore()
    store.add("x", tags=["math"])
    store.add("y", tags=["code"])
    assert len(store.filter(tags=["math"])) == 1


def test_memory_remove():
    store = MemoryStore()
    entry = store.add("x")
    store.remove(entry.id)
    assert len(store) == 0


def test_jaccard():
    assert jaccard({"a", "b"}, {"a", "b"}) == 1.0
    assert jaccard({"a"}, {"b"}) == 0.0
    assert jaccard(set(), set()) == 0.0


def test_retriever_top_k():
    store = MemoryStore()
    store.add("python programming language")
    store.add("java programming language")
    store.add("cooking pasta recipe")
    retriever = LexicalRetriever(store)
    results = retriever.top_k("python programming", k=2)
    assert len(results) >= 1
    assert "python" in str(results[0].content)


def test_forget_low_value_bounds_store():
    store = MemoryStore()
    for i in range(10):
        store.add(f"item {i}", importance=0.0)
    removed = forget_low_value(store, max_entries=5)
    assert len(store) <= 5
    assert len(removed) >= 5


def test_summarize_kinds():
    store = MemoryStore()
    store.add("a", kind="episodic")
    store.add("b", kind="semantic")
    store.add("c", kind="episodic")
    summary = summarize_kinds(store)
    assert summary["episodic"] == 2
    assert summary["semantic"] == 1
