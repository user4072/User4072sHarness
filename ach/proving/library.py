"""The lemma library: kernel-verified proofs as reusable skills (Sections 14-16).

Skill consolidation in the general harness caches (task, answer) pairs. For
theorem proving there is a strictly stronger form: a cached item is a Lean
declaration block the **kernel has accepted**, so reuse is sound by
construction — every use is re-verified, and a drifted or mis-keyed entry is
rejected and pruned rather than trusted.

Keys are name-independent proposition signatures (`signature_key`), because
FormalMATH statements embed unique theorem names while often restating the
same mathematics across sources.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ach.io_utils import atomic_write
from ach.proving.syntax import signature_key


class LemmaLibrary:
    """Persistent store of verified declaration blocks keyed by proposition."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else None
        self.entries: dict[str, dict[str, Any]] = {}
        if self.path is not None and self.path.exists():
            self.entries = {
                entry["key"]: entry
                for entry in json.loads(self.path.read_text(encoding="utf-8"))
            }

    @staticmethod
    def key_for(context: str, statement: str) -> str | None:
        """Library key: normalized import context + proposition signature."""
        prop = signature_key(statement)
        if prop is None:
            return None
        ctx = " ".join(context.split())
        return f"{ctx}||{prop}"

    def lookup(self, context: str, statement: str) -> dict[str, Any] | None:
        return self.entries.get(self.key_for(context, statement) or "")

    def candidates(
        self,
        context: str,
        statement: str,
        *,
        limit: int = 2,
        threshold: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Entries lexically similar to ``statement`` in the same import context.

        Exact restatements are excluded (that is ``lookup``'s job): this is
        the Section 9.2 similarity channel for the proving domain — a proved
        lemma from an earlier theorem offered as a premise to a new goal. The
        kernel re-validates every composed block, so a bad candidate costs
        kernel time, never soundness.
        """
        from ach.proving.syntax import signature_key

        target = signature_key(statement)
        if target is None or not self.entries:
            return []
        ctx = " ".join(context.split())
        from ach.topology.similarity import similarity

        scored: list[tuple[float, str, dict[str, Any]]] = []
        for entry in self.entries.values():
            if entry["context"] != ctx or entry["key"] == self.key_for(
                context, statement
            ):
                continue
            entry_sig = signature_key(entry["statement"])
            if entry_sig is None or entry_sig == target:
                continue
            score = similarity(entry_sig, target)
            if score > threshold and score > 0.0:
                scored.append((score, entry["key"], entry))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [entry for _score, _key, entry in scored[:limit]]

    def add(
        self,
        context: str,
        statement: str,
        proof_text: str,
        *,
        source_task: str = "",
    ) -> str | None:
        """Store a verified self-contained proof block; returns its key."""
        key = self.key_for(context, statement)
        if key is None:
            return None
        if key in self.entries:
            return key
        self.entries[key] = {
            "key": key,
            "context": " ".join(context.split()),
            "statement": statement.strip(),
            "proof_text": proof_text,
            "source_task": source_task,
            "uses": 0,
            "successes": 0,
        }
        self.save()
        return key

    def record_use(self, key: str, success: bool) -> None:
        entry = self.entries.get(key)
        if entry is None:
            return
        entry["uses"] += 1
        entry["successes"] += int(success)

    def remove(self, key: str) -> None:
        self.entries.pop(key, None)

    def prune(self, *, min_uses: int = 3, min_success_rate: float = 0.5) -> list[str]:
        """Drop entries whose re-verifications keep failing (Section 13/36)."""
        demoted = [
            key
            for key, entry in self.entries.items()
            if entry["uses"] >= min_uses
            and entry["successes"] / entry["uses"] < min_success_rate
        ]
        for key in demoted:
            self.remove(key)
        return demoted

    def save(self) -> None:
        if self.path is None:
            return
        # atomic_write retries through the WinError-5 replace locks that
        # killed the v19 chain; a lock that outlives its window raises.
        atomic_write(
            self.path,
            json.dumps(list(self.entries.values()), ensure_ascii=False, indent=1),
        )
