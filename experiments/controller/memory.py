"""Bounded, untrusted organizational memory, independent of the harness core.

Keys preserve text byte-for-byte (including names, whitespace and comments).
Proof macros and tactic candidates are suggestions, NEVER soundness assertions:
callers must recheck them against the target environment at runtime. Procedural
"compilation" is only deterministic counting of identical allowlisted tactics,
not discovery of generalized skills. The allowlist is not a Lean sandbox.

All three entry kinds share a FIFO max_entries budget; reads and updates do not
refresh insertion order. Text, dependencies, provenance and integer counts also
have explicit bounds. Counter/provenance exhaustion raises OverflowError before
mutation; new keys evict the oldest entry. Dependencies are opaque stable IDs
and may refer to external or evicted entries; no hierarchy is executed here.
"""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy

_MAX_ENTRIES = 4096
_MAX_COUNT = 2**31 - 1
_MAX_TEXT = 65536
# No arguments, comments, sequencing or embedded commands are accepted.
_TACTICS = frozenset({"rfl", "trivial", "assumption", "simp", "simp_all", "aesop",
                      "omega", "ring", "ring_nf", "norm_num", "linarith", "nlinarith",
                      "decide", "tauto", "contradiction"})


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")


def _text(value, name, *, empty=False):
    if type(value) is not str or len(value) > _MAX_TEXT or (not empty and not value.strip()):
        raise ValueError(f"{name} must be bounded text" )
    return value


def _fields(value, names):
    if type(value) is not dict or set(value) != set(names.split()):
        raise ValueError("invalid snapshot fields")


def _identifier(kind, payload):
    encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":"),
                         sort_keys=True).encode("ascii")
    return kind + ":" + hashlib.sha256(encoded).hexdigest()


def _key(entry):
    kind = entry["kind"]
    if kind == "beta":
        return kind, entry["family"], entry["action"]
    return kind, entry["context"], entry["statement" if kind == "macro" else "tactic"]


def _entry_id(entry):
    if entry["kind"] == "macro":
        # Include proof and provenance so replacing a macro never retargets an ID.
        payload = {k: v for k, v in entry.items() if k != "id"}
    else:
        payload = _key(entry)
    return _identifier(entry["kind"], payload)


class OrganizationMemory:
    """JSON-dict entries, defensive copies, and Beta(1, 1) action priors.

    store returns the stored macro (or None when frozen); observe and
    record_tactic return None. Frozen writes are no-ops. lookup excludes the
    macro's source task; candidates conservatively excludes a tactic if ANY
    recorded provenance matches exclude_task. Repeats need not be distinct tasks.
    Split labels are preserved, not automatically filtered: callers must enforce
    train/evaluation policy. Configuration is read-only after construction.
    """

    def __init__(self, max_entries=128, min_repeats=2, frozen=False):
        _integer(max_entries, "max_entries", 1, _MAX_ENTRIES)
        _integer(min_repeats, "min_repeats", 1, _MAX_COUNT)
        if type(frozen) is not bool:
            raise ValueError("frozen must be boolean")
        self._max_entries = max_entries
        self._min_repeats = min_repeats
        self._frozen = frozen
        self._entries = {}

    @property
    def max_entries(self):
        return self._max_entries

    @property
    def min_repeats(self):
        return self._min_repeats

    @property
    def frozen(self):
        return self._frozen

    def _put(self, entry):
        key = _key(entry)
        if key not in self._entries and len(self._entries) == self.max_entries:
            del self._entries[next(iter(self._entries))]
        self._entries[key] = entry

    def probability(self, family, action):
        """Return (successes + 1)/(successes + failures + 2), default 0.5."""
        key = ("beta", _text(family, "family"), _text(action, "action"))
        entry = self._entries.get(key)
        if entry is None:
            return 0.5
        return (entry["successes"] + 1) / (entry["successes"] + entry["failures"] + 2)

    def observe(self, family, action, success):
        if self.frozen:
            return
        _text(family, "family")
        _text(action, "action")
        if type(success) is not bool:
            raise ValueError("success must be boolean")
        entry = dict(self._entries.get(("beta", family, action), {
            "kind": "beta", "family": family, "action": action,
            "successes": 0, "failures": 0,
        }))
        if entry["successes"] + entry["failures"] == _MAX_COUNT:
            raise OverflowError("observation count exhausted")
        entry["successes" if success else "failures"] += 1
        entry["id"] = _entry_id(entry)
        self._put(entry)

    def store(self, context, statement, proof_text, source_task, split, dependencies=None):
        """Replace an exact-key macro; dependencies are opaque stable string IDs."""
        if self.frozen:
            return None
        entry = {"kind": "macro", "context": _text(context, "context", empty=True),
                 "statement": _text(statement, "statement"),
                 "proof_text": _text(proof_text, "proof_text"),
                 "source_task": _text(source_task, "source_task"),
                 "split": _text(split, "split"),
                 "dependencies": [] if dependencies is None else dependencies}
        self._dependencies(entry["dependencies"])
        entry = deepcopy(entry)
        entry["id"] = _entry_id(entry)
        self._put(entry)
        return deepcopy(entry)

    def lookup(self, context, statement, exclude_task=""):
        key = ("macro", _text(context, "context", empty=True), _text(statement, "statement"))
        _text(exclude_task, "exclude_task", empty=True)
        entry = self._entries.get(key)
        if entry is None or (exclude_task and entry["source_task"] == exclude_task):
            return None
        return deepcopy(entry)

    def record_tactic(self, context, tactic, source_task, split):
        if self.frozen:
            return
        _text(context, "context", empty=True)
        _text(tactic, "tactic")
        _text(source_task, "source_task")
        _text(split, "split")
        if tactic not in _TACTICS:
            raise ValueError("tactic must be a single allowlisted command without arguments")
        entry = deepcopy(self._entries.get(("tactic", context, tactic), {
            "kind": "tactic", "context": context, "tactic": tactic,
            "source_task": source_task, "split": split, "dependencies": [],
            "count": 0, "provenance": [],
        }))
        if entry["count"] == _MAX_COUNT:
            raise OverflowError("tactic count exhausted")
        origin = next((p for p in entry["provenance"]
                       if (p["source_task"], p["split"]) == (source_task, split)), None)
        if origin is None:
            if len(entry["provenance"]) == self.max_entries:
                raise OverflowError("tactic provenance exhausted")
            origin = {"source_task": source_task, "split": split, "count": 0}
            entry["provenance"].append(origin)
        origin["count"] += 1
        entry["count"] += 1
        entry["id"] = _entry_id(entry)
        self._put(entry)

    def candidates(self, context, exclude_task=""):
        """Return repeated tactics in FIFO order, never claimed verified."""
        _text(context, "context", empty=True)
        _text(exclude_task, "exclude_task", empty=True)
        return [deepcopy(e) for e in self._entries.values()
                if e["kind"] == "tactic" and e["context"] == context
                and e["count"] >= self.min_repeats
                and not any(p["source_task"] == exclude_task for p in e["provenance"])]

    def snapshot(self):
        """Return detached, versioned JSON primitives, preserving FIFO order."""
        return {"version": 1, "max_entries": self.max_entries,
                "min_repeats": self.min_repeats, "frozen": self.frozen,
                "entries": deepcopy(list(self._entries.values()))}

    @classmethod
    def from_snapshot(cls, state, *, frozen=None):
        """Strict restoration; optional frozen override, no truncation/coercion."""
        _fields(state, "version max_entries min_repeats frozen entries")
        _integer(state["version"], "version", 1, 1)
        memory = cls(state["max_entries"], state["min_repeats"], state["frozen"])
        if frozen is not None:
            if type(frozen) is not bool:
                raise ValueError("frozen must be boolean")
            memory._frozen = frozen
        entries = state["entries"]
        if type(entries) is not list or len(entries) > memory.max_entries:
            raise ValueError("invalid entry capacity")
        for entry in entries:
            memory._validate_entry(entry)
            key = _key(entry)
            if key in memory._entries:
                raise ValueError("duplicate memory key")
            memory._entries[key] = deepcopy(entry)
        return memory

    def _dependencies(self, dependencies):
        if type(dependencies) is not list or len(dependencies) > self.max_entries:
            raise ValueError("invalid dependency capacity")
        for dependency in dependencies:
            _text(dependency, "dependency")
        if len(set(dependencies)) != len(dependencies):
            raise ValueError("duplicate dependency")

    def _validate_entry(self, entry):
        if type(entry) is not dict or type(entry.get("kind")) is not str:
            raise ValueError("invalid entry")
        kind = entry["kind"]
        if kind == "beta":
            _fields(entry, "id kind family action successes failures")
            for name in ("family", "action"):
                _text(entry[name], name)
            for name in ("successes", "failures"):
                _integer(entry[name], name, 0, _MAX_COUNT)
            _integer(entry["successes"] + entry["failures"], "total", 1, _MAX_COUNT)
        elif kind in ("macro", "tactic"):
            common = "id kind context source_task split dependencies "
            _fields(entry, common + ("statement proof_text" if kind == "macro"
                                    else "tactic count provenance"))
            _text(entry["context"], "context", empty=True)
            for name in ("source_task", "split"):
                _text(entry[name], name)
            self._dependencies(entry["dependencies"])
            if kind == "macro":
                _text(entry["statement"], "statement")
                _text(entry["proof_text"], "proof_text")
            else:
                _text(entry["tactic"], "tactic")
                if entry["tactic"] not in _TACTICS or entry["dependencies"]:
                    raise ValueError("invalid tactic")
                _integer(entry["count"], "count", 1, _MAX_COUNT)
                provenance = entry["provenance"]
                if type(provenance) is not list or not 1 <= len(provenance) <= self.max_entries:
                    raise ValueError("invalid provenance capacity")
                seen = set()
                total = 0
                for origin in provenance:
                    _fields(origin, "source_task split count")
                    pair = (_text(origin["source_task"], "source_task"),
                            _text(origin["split"], "split"))
                    if pair in seen:
                        raise ValueError("duplicate provenance")
                    seen.add(pair)
                    _integer(origin["count"], "count", 1, _MAX_COUNT)
                    total += origin["count"]
                first = provenance[0]
                if total != entry["count"] or (first["source_task"], first["split"]) != (
                        entry["source_task"], entry["split"]):
                    raise ValueError("inconsistent provenance")
        else:
            raise ValueError("unknown entry kind")
        if type(entry["id"]) is not str or entry["id"] != _entry_id(entry):
            raise ValueError("invalid stable identifier")
