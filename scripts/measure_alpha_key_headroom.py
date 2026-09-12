"""Measure α-normalization impact on the real miniF2F test set (244 tasks).

Counts, over the actual v19 benchmark inputs:
  - keys produced successfully (vs None),
  - cross-task key collisions under the NEW α keys,
  - cross-task key collisions under the OLD scheme (name-stripped, no α),
to quantify the reuse headroom the Section 9.2 fix opens (H4 was 1 reuse
in 244 theorems).
"""

from __future__ import annotations

import re
import sys
from collections import Counter

sys.path.insert(0, ".")

from experiments.benchmarks.minif2f import load_minif2f  # noqa: E402
from ach.proving.syntax import (  # noqa: E402
    _BODY_SPLIT_RE,
    _DECL_RE,
    _strip_leading_prose,
    alpha_normalize,
)

_DECL = re.compile(r"^\s*(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)")


def old_key(text: str) -> str | None:
    """The pre-α scheme: strip name and body, collapse whitespace."""
    probe = _strip_leading_prose(text)
    match = _DECL.search(probe)
    if match is None:
        return None
    split = _BODY_SPLIT_RE.search(probe, match.end())
    head = probe[: split.start()] if split else probe
    head = head[: match.start(1)] + head[match.end(1):]
    return " ".join(head.split())


def main() -> None:
    tasks = load_minif2f()
    alpha_keys: list[str | None] = []
    old_keys: list[str | None] = []
    for task in tasks:
        # The library is keyed per (context, proposition); v19 used one
        # context for all tasks, so proposition keys alone decide reuse.
        from ach.proving.syntax import signature_key

        alpha_keys.append(signature_key(task.statement))
        old_keys.append(old_key(task.statement))

    alpha_ok = sum(1 for key in alpha_keys if key is not None)
    old_ok = sum(1 for key in old_keys if key is not None)
    print(f"tasks: {len(tasks)}")
    print(f"alpha keys produced: {alpha_ok}, old keys produced: {old_ok}")

    def collisions(keys: list[str | None]) -> tuple[int, list[tuple[str, int]]]:
        counts = Counter(key for key in keys if key is not None)
        dupes = [(key, n) for key, n in counts.items() if n > 1]
        return sum(n - 1 for _key, n in dupes), sorted(
            dupes, key=lambda item: -item[1]
        )

    a_extra, a_dupes = collisions(alpha_keys)
    o_extra, o_dupes = collisions(old_keys)
    print(f"old scheme: {o_extra} redundant cross-task collisions")
    print(f"alpha scheme: {a_extra} redundant cross-task collisions")
    print("\nlargest alpha collision groups:")
    for key, n in a_dupes[:10]:
        names = [
            task.theorem_name
            for task, k in zip(tasks, alpha_keys)
            if k == key
        ]
        print(f"  n={n}: {names[:4]}")
        print(f"    key: {key[:140]}")


if __name__ == "__main__":
    main()
