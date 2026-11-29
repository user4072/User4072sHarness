"""Pure memory tests: no Lean execution or soundness assertions."""
import copy
import json

import pytest

from experiments.controller.memory import OrganizationMemory


def test_beta_prior_updates_and_independence():
    memory = OrganizationMemory()
    assert memory.probability("logic", "direct") == 0.5
    memory.observe("logic", "direct", True)
    assert memory.probability("logic", "direct") == pytest.approx(2 / 3)
    memory.observe("logic", "direct", False)
    assert memory.probability("logic", "direct") == 0.5
    assert memory.probability("other", "direct") == 0.5
    with pytest.raises(ValueError):
        memory.observe("logic", "direct", 1)


def test_exact_macros_provenance_dependencies_and_copies():
    memory = OrganizationMemory()
    base = memory.store("", "theorem base : True", "by trivial", "a", "train")
    deps = [base["id"]]
    entry = memory.store("variable (x : Nat)", "theorem t : x = x", "by rfl",
                         "b", "train", dependencies=deps)
    deps.clear()
    assert entry["dependencies"] == [base["id"]]
    assert entry["source_task"] == "b" and entry["split"] == "train"
    assert memory.lookup("variable (x : Nat)", "theorem t : x = x") == entry
    assert memory.lookup("variable (y : Nat)", "theorem t : x = x") is None
    assert memory.lookup("variable (x : Nat)", "theorem u : x = x") is None
    assert memory.lookup("variable (x : Nat)", "theorem t : x = x ") is None
    assert memory.lookup("variable (x : Nat)", "theorem t : x = x", "b") is None
    entry["dependencies"].clear()
    assert memory.lookup("variable (x : Nat)", "theorem t : x = x")["dependencies"]
    # Storing is not verification, even for an obviously invalid proof.
    memory.store("", "False", "not a proof", "c", "test")
    assert memory.lookup("", "False")["proof_text"] == "not a proof"


def test_tactics_repeat_across_tasks_but_exclusion_is_conservative():
    memory = OrganizationMemory()
    memory.record_tactic("ctx", "rfl", "a", "train")
    assert memory.candidates("ctx") == []
    memory.record_tactic("ctx", "rfl", "b", "validation")
    candidate, = memory.candidates("ctx")
    assert candidate["count"] == 2
    assert candidate["dependencies"] == []
    assert candidate["provenance"] == [
        {"source_task": "a", "split": "train", "count": 1},
        {"source_task": "b", "split": "validation", "count": 1},
    ]
    assert memory.candidates("ctx", "a") == []
    assert memory.candidates("other") == []
    candidate["provenance"].clear()
    assert memory.candidates("ctx")[0]["provenance"]


@pytest.mark.parametrize("tactic", ["sorry", "admit", "exact h", "rfl; trivial",
                                      "rfl\ntrivial", "rfl -- comment", "by rfl",
                                      "run_tac dangerous", "simp [foo]", " rfl"])
def test_reject_non_allowlisted_tactics(tactic):
    memory = OrganizationMemory()
    with pytest.raises(ValueError):
        memory.record_tactic("", tactic, "a", "train")
    assert memory.snapshot()["entries"] == []


def test_shared_fifo_bound_and_stable_identifiers():
    memory = OrganizationMemory(max_entries=2, min_repeats=1)
    entry = memory.store("", "True", "by trivial", "a", "train")
    memory.observe("f", "a", True)
    memory.record_tactic("", "rfl", "b", "train")
    assert memory.lookup("", "True") is None
    assert len(memory.snapshot()["entries"]) == 2
    assert memory.store("", "True", "by trivial", "a", "train")["id"] == entry["id"]
    assert memory.probability("f", "a") == 0.5


def test_snapshot_roundtrip_frozen_and_no_aliases():
    memory = OrganizationMemory(min_repeats=1)
    memory.observe("f", "a", True)
    memory.store("", "True", "by trivial", "a", "train")
    memory.record_tactic("", "rfl", "a", "train")
    state = json.loads(json.dumps(memory.snapshot(), allow_nan=False))
    restored = OrganizationMemory.from_snapshot(state)
    assert restored.snapshot() == state
    frozen = OrganizationMemory.from_snapshot(state, frozen=True)
    before = frozen.snapshot()
    frozen.observe("f", "a", False)
    assert frozen.store("", "False", "bad", "b", "test") is None
    frozen.record_tactic("", "rfl", "b", "test")
    assert frozen.lookup("", "True") is not None
    assert frozen.candidates("")
    assert frozen.snapshot() == before
    state["entries"].clear()
    assert restored.snapshot()["entries"]
    assert OrganizationMemory.from_snapshot(before).frozen


@pytest.mark.parametrize("kwargs", [{"max_entries": 0}, {"max_entries": True},
                                     {"max_entries": 4097}, {"min_repeats": 0},
                                     {"min_repeats": 2**31}, {"frozen": 1}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        OrganizationMemory(**kwargs)


def test_reject_invalid_snapshots():
    memory = OrganizationMemory(max_entries=3)
    memory.observe("f", "a", True)
    memory.store("", "True", "by trivial", "a", "train")
    memory.record_tactic("", "rfl", "a", "train")
    state = memory.snapshot()
    mutations = [
        lambda s: s.update(version=99),
        lambda s: s.update(extra=1),
        lambda s: s.update(max_entries=1),
        lambda s: s["entries"].append(copy.deepcopy(s["entries"][0])),
        lambda s: s["entries"][0].update(successes=True),
        lambda s: s["entries"][0].update(failures=-1),
        lambda s: s["entries"][0].update(successes=2**31),
        lambda s: s["entries"][1].update(id="forged"),
        lambda s: s["entries"][1].update(dependencies=[123]),
        lambda s: s["entries"][1].update(proof_text="x" * 65537),
        lambda s: s["entries"][2].update(count=2),
        lambda s: s["entries"][2].update(tactic="sorry"),
        lambda s: s["entries"][2].update(provenance=[]),
    ]
    for mutate in mutations:
        bad = copy.deepcopy(state)
        mutate(bad)
        with pytest.raises(ValueError):
            OrganizationMemory.from_snapshot(bad)


def test_counter_and_provenance_overflow_is_explicit_and_atomic():
    memory = OrganizationMemory(max_entries=1)
    memory.observe("f", "a", True)
    state = memory.snapshot()
    state["entries"][0]["successes"] = 2**31 - 1
    memory = OrganizationMemory.from_snapshot(state)
    with pytest.raises(OverflowError):
        memory.observe("f", "a", True)
    assert memory.snapshot() == state
    memory = OrganizationMemory(max_entries=1)
    memory.record_tactic("", "rfl", "a", "train")
    state = memory.snapshot()
    with pytest.raises(OverflowError):
        memory.record_tactic("", "rfl", "b", "train")
    assert memory.snapshot() == state
    state["entries"][0]["count"] = 2**31 - 1
    state["entries"][0]["provenance"][0]["count"] = 2**31 - 1
    memory = OrganizationMemory.from_snapshot(state)
    with pytest.raises(OverflowError):
        memory.record_tactic("", "rfl", "a", "train")
    assert memory.snapshot() == state
