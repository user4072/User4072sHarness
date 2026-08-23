"""Print a per-baseline summary of every v13 checkpoint under results/.

Discovers ``results/v13_*.json`` automatically, so it picks up the qwen
API runs, the llama3.2:3b local suite, the gemma3:4b reference runs, and
every ``--topology`` run (which adds a ``D: topology`` baseline). For each
checkpoint it prints task coverage, error rows still to retry, and the
accuracy / average cost of each baseline. Pass ``substring`` filters to
narrow the set, e.g. ``python scripts/summarize_checkpoints.py llama topo``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

RESULTS = Path("results")


def load_rows(path: Path) -> list[dict]:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle).get("rows", [])
    except (OSError, json.JSONDecodeError):
        return []


def summarize_file(path: Path) -> None:
    rows = load_rows(path)
    if not rows:
        print(f"== {path.name}: (empty or unreadable)")
        return
    task_ids = {row["task_id"] for row in rows}
    error_ids = {row["task_id"] for row in rows if row.get("error")}
    print(f"== {path.name}: {len(task_ids)} tasks, "
          f"{len(error_ids)} task(s) with errors")
    for baseline in sorted({row["baseline"] for row in rows}):
        clean = [
            row for row in rows
            if row["baseline"] == baseline and not row.get("error")
        ]
        if not clean:
            continue
        acc = sum(row["quality"] for row in clean) / len(clean)
        avg_cost = sum(row.get("cost", 0.0) for row in clean) / len(clean)
        avg_tok = sum(row.get("tokens", 0) for row in clean) / len(clean)
        print(f"   {baseline:<12} n={len(clean):3d} acc={acc:.3f} "
              f"cost={avg_cost:5.2f} tokens={avg_tok:7.0f}")


def main() -> int:
    filters = sys.argv[1:]
    paths = sorted(RESULTS.glob("v13_*.json"))
    if filters:
        paths = [
            p for p in paths
            if all(f.lower() in p.name.lower() for f in filters)
        ]
    if not paths:
        print("no v13_*.json checkpoints matched", file=sys.stderr)
        return 1
    for path in paths:
        summarize_file(path)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
