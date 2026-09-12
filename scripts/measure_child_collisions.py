"""Measure cross-task child-lemma collisions under α-keys (v19 data, no GPU).

The v19 H4 channel is `_try_node_skill`: a planner-proposed child whose
proposition was already proved (and consolidated) during an earlier task is
answered from the library. Root statements in miniF2F-244 are all distinct,
so the only possible hits are between *proposed subgoals* across tasks.

This script replays that channel offline over the v19 full-run checkpoint:
for every DAG child ever proposed, compute the α-normalized key and count
how often a child's key matches a key already proposed/proved by an
earlier task. The count is the upper bound on H4 reuse the Section 9.2
α-key fix can unlock on this dataset.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")

from ach.proving.syntax import signature_key  # noqa: E402

CHECKPOINT = Path(
    "results/v19_minif2f_full_Goedel-Prover-V2-8B.Q8_0.json"
)


def children_of(record: dict) -> list[str]:
    dag = record.get("dag")
    if not dag:
        return []
    nodes = dag.get("nodes", []) if isinstance(dag, dict) else []
    if isinstance(nodes, dict):
        nodes = list(nodes.values())
    out = []
    for node in nodes:
        if isinstance(node, dict) and node.get("id", "root") != "root":
            statement = node.get("statement")
            if statement:
                out.append(statement)
    return out


def main() -> None:
    records = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    clean = [r for r in records if isinstance(r, dict) and "dag" in r]
    print(f"records: {len(records)} (with dag field: {len(clean)})")

    per_task: dict[str, set[str]] = {}
    total_children = 0
    for record in clean:
        kids = children_of(record)
        total_children += len(kids)
        keys = set()
        for statement in kids:
            key = signature_key(statement)
            if key:
                keys.add(key)
        per_task[record.get("task_id", "?")] = keys
    print(f"proposed children total: {total_children}")

    # Cross-task key collisions: a key proposed by >1 task.
    task_by_key: dict[str, list[str]] = {}
    for task, keys in per_task.items():
        for key in keys:
            task_by_key.setdefault(key, []).append(task)
    shared = {k: ts for k, ts in task_by_key.items() if len(set(ts)) > 1}
    print(f"distinct child keys: {len(task_by_key)}")
    print(f"keys appearing in >1 task: {len(shared)}")

    # Order matters in a real run: a hit needs an EARLIER task to have
    # *proved* the child, not merely proposed it. Count also how many of
    # the shared keys were proved by at least one task (status PROVED).
    proved_keys: set[str] = set()
    for record in clean:
        dag = record.get("dag") or {}
        nodes = dag.get("nodes", []) if isinstance(dag, dict) else []
        if isinstance(nodes, dict):
            nodes = list(nodes.values())
        for node in nodes:
            if isinstance(node, dict) and node.get("status") == "PROVED":
                key = signature_key(node.get("statement", ""))
                if key and node.get("id", "root") != "root":
                    proved_keys.add(key)
    reusable = {k: ts for k, ts in shared.items() if k in proved_keys}
    print(f"shared keys that some task PROVED: {len(reusable)}")

    print("\nlargest shared groups (first 10):")
    for key, ts in sorted(reusable.items(), key=lambda item: -len(set(item[1])))[:10]:
        print(f"  tasks={sorted(set(ts))[:4]}")
        print(f"    {key[:150]}")


if __name__ == "__main__":
    main()
