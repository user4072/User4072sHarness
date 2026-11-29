"""Tests for the ATMG provider bridge (ach/memory/atmg_bridge.py).

The bridge is validated against a FAKE provider (dict entries, the
shape an external memory like ATMG's LiveMemory produces) — no ATMG
import is needed; the bridge is dependency-free by design.
"""
from ach.core.types import MemoryEntry
from ach.memory.atmg_bridge import ProviderMemoryStore, retrieve_into


class _FakeProvider:
    """Duck-typed stand-in for an external memory (ATMG LiveMemory
    shape: add/get/all/filter/remove/__len__/retrieve)."""

    def __init__(self):
        self.entries = {}
        self.removed = set()
        self.n = 0

    def add(self, content, kind="episodic", importance=1.0,
            tags=(), entry_id=None):
        self.n += 1
        eid = entry_id or f"e{self.n:03d}"
        self.entries[eid] = {
            "id": eid, "content": content, "kind": kind,
            "importance": importance, "created_at": float(self.n),
            "access_count": 0, "tags": tuple(tags),
        }
        return self.entries[eid]

    def get(self, entry_id):
        if entry_id in self.removed:
            return None
        return self.entries.get(entry_id)

    def all(self):
        return [self.entries[k] for k in self.entries
                if k not in self.removed]

    def filter(self, kind=None, tags=(), min_importance=None):
        out = self.all()
        if kind is not None:
            out = [e for e in out if e["kind"] == kind]
        if tags:
            out = [e for e in out
                   if set(tags) & set(e["tags"])]
        if min_importance is not None:
            out = [e for e in out
                   if e["importance"] >= min_importance]
        return out

    def remove(self, entry_id):
        self.removed.add(entry_id)

    def __len__(self):
        return len(self.entries) - len(self.removed)

    def retrieve(self, query, k=5):
        # a retrieval-shaped stand-in: most important first
        ranked = sorted(self.filter(), key=lambda e: -e["importance"])
        return [e["content"] for e in ranked[:k]]


def _provider():
    p = _FakeProvider()
    p.add("player_gives_food", kind="interaction", importance=1.0,
          tags=("player_gives_food",))
    p.add("the_wind_blows", kind="ambient", importance=0.3)
    p.add("player_heals_npc", kind="interaction", importance=1.0,
          tags=("player_heals_npc",))
    return p


def test_bridge_is_a_memorystore_facade():
    store = ProviderMemoryStore(_provider())
    assert isinstance(store, ProviderMemoryStore)
    assert len(store) == 3
    entries = store.all()
    assert all(isinstance(e, MemoryEntry) for e in entries)
    assert {e.content for e in entries} == {
        "player_gives_food", "the_wind_blows", "player_heals_npc"}


def test_bridge_get_and_filter_forward_to_provider():
    p = _provider()
    store = ProviderMemoryStore(p)
    e = store.get("e001")
    assert isinstance(e, MemoryEntry)
    assert e.content == "player_gives_food"
    assert store.get("e999") is None
    # filter forwards kind/min_importance
    interactions = store.filter(kind="interaction")
    assert len(interactions) == 2
    important = store.filter(min_importance=0.5)
    assert len(important) == 2
    # tags forward too
    tagged = store.filter(tags=("player_heals_npc",))
    assert len(tagged) == 1


def test_bridge_add_returns_entry_and_mutates_provider():
    p = _provider()
    store = ProviderMemoryStore(p)
    entry = store.add("player_greets_npc", kind="interaction")
    assert isinstance(entry, MemoryEntry)
    assert entry.content == "player_greets_npc"
    assert len(p) == 4                      # forwarded, not copied
    assert store.get(entry.id).content == "player_greets_npc"


def test_bridge_remove_shadows_entries():
    p = _provider()
    store = ProviderMemoryStore(p)
    store.remove("e001")
    assert store.get("e001") is None
    assert len(store) == 2
    assert len(store.filter(kind="interaction")) == 1


def test_retrieve_into_projects_provider_items_into_view():
    p = _provider()
    view = ["state: idle"]
    out = retrieve_into(view, "food", p, k=2)
    assert out is view                       # mutated in place
    assert view[0] == "state: idle"
    assert len(view) == 3                    # 1 + 2 projected lines
    assert "player_gives_food" in view      # rendered items


def test_retrieve_into_without_retrieve_is_noop():
    class _NoRetrieve:
        pass

    view = ["state: idle"]
    out = retrieve_into(view, "anything", _NoRetrieve(), k=5)
    assert out == view
