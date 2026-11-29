"""Strict audit of every proved DAG child in the v19 miniF2F run.

The near-miss audit (``v24_lift``) covers the 53 children of the 17
all-children-proved roots.  This script covers the other 39: every child
node the harness marked PROVED, across all 84 decomposed roots, is lifted
into its root's binder context and re-checked with ``autoImplicit false``.
The difference between the harness count and the strict count is the
measure of how much ``autoImplicit`` inflates "children proved".

    python -m experiments.strict_all
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from experiments.benchmarks.minif2f import load_minif2f
from experiments.lift_children import lift, split_head

SKILL_REUSE_CK = Path("results/v19_minif2f_full_Goedel-Prover-V2-8B.Q8_0.json")
OUT = Path("results/v24_strict_all.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--output", default=str(OUT))
    args = parser.parse_args()

    rows = json.loads(SKILL_REUSE_CK.read_text(encoding="utf-8"))
    tasks = {t.theorem_name: t for t in load_minif2f(limit=None)}
    out_path = Path(args.output)
    done: dict[str, dict] = {}
    if out_path.exists():
        done = {r["theorem_name"]: r for r in json.loads(
            out_path.read_text(encoding="utf-8"))}

    items = []
    for r in rows:
        if not r.get("dag"):
            continue
        nodes = r["dag"]["nodes"]
        root = next((n for n in nodes if n["depth"] == 0), None)
        kids = [n for n in nodes if n["depth"] > 0 and n["status"] == "PROVED"]
        if root is None or not kids:
            continue
        items.append((r["theorem_name"], root, kids))
    if args.only:
        items = [x for x in items if x[0] in set(args.only)]
    if args.limit:
        items = items[: args.limit]

    repl_dir, env_dir = default_repl_paths()
    for name, root_node, kids in items:
        if name in done:
            print(f"skip {name}")
            continue
        started = time.time()
        task = tasks[name]
        root = split_head(root_node["statement"])
        if root is None:
            print(f"{name}: unparsable root")
            continue
        # A strict check of an already-elaborated child takes seconds; a
        # longer wait means Lean is looping, so cut it and restart rather
        # than let one pathological goal stall the audit for 300s.
        verifier = LeanReplVerifier(
            repl_dir, env_dir, check_timeout=60, startup_timeout=240)
        try:
            verifier.load_context(task.context)
        except (RuntimeError, OSError) as exc:
            print(f"  {name}: context failed ({exc!r}); skipped")
            continue
        root_strict = verifier.check(
            f"set_option autoImplicit false in\n{root_node['statement']}\n  sorry")
        lifted, dropped = [], []
        for kid in kids:
            item = lift(root, kid["statement"], kid["id"])
            if item is None:
                dropped.append({"id": kid["id"], "why": "unparsable"})
                continue
            res = verifier.check(f"set_option autoImplicit false in\n{item['code']}")
            if res.verified:
                lifted.append({"id": kid["id"], "name": item["name"]})
            else:
                dropped.append({
                    "id": kid["id"],
                    "why": "timeout" if res.timed_out else "strict_fail",
                    "errors": list(res.errors or [])[:1],
                })
        row = {
            "theorem_name": name,
            "root_strict_ok": bool(root_strict.sorries and not root_strict.errors),
            "proved": len(kids), "lifted": len(lifted),
            "dropped": dropped, "seconds": round(time.time() - started, 1),
        }
        done[name] = row
        out_path.write_text(json.dumps(list(done.values()), indent=1,
                                       ensure_ascii=False), encoding="utf-8")
        print(f"{name}: proved={len(kids)} lifted={len(lifted)} "
              f"strict_root={row['root_strict_ok']} ({row['seconds']}s)")
        # A full-Mathlib session costs about a gigabyte; leak one per root
        # and the twelfth REPL cannot start.
        verifier.close()

    rows_out = list(done.values())
    print(f"\n{len(rows_out)} roots, proved {sum(r['proved'] for r in rows_out)}, "
          f"strict-lifted {sum(r['lifted'] for r in rows_out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
