"""v23 offline salvage: fill the holes in already-paid-for FormalMATH drafts.

The v15 FormalMATH-Lite run stored every sampled completion with its kernel
verdict. 39 of 254 samples verified; most of the rest are *drafts* — tactic
blocks that elaborate with ``sorry`` holes or fail at one step. This script
re-checks those drafts through the kernel-guided salvage of
``ach.proving.skeleton`` (deterministic portfolio fills first, hole
extraction second) and reports how many theorems the salvage recovers at
zero additional inference.

    python -m experiments.v23_formalmath_offline
    python -m experiments.v23_formalmath_offline --max-checks 400

Every acceptance is a whole-declaration kernel check, so the study can
only add proofs, never weaken soundness.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from ach.proving.skeleton import fill_skeleton, repair_variants
from experiments.benchmarks.formalmath import load_formalmath


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/v15_formalmath_easy_full.json")
    parser.add_argument("--output", default="results/v23_formalmath_salvage.json")
    parser.add_argument("--max-checks", type=int, default=40)
    parser.add_argument(
        "--theorem-checks", type=int, default=100,
        help="kernel-check budget per theorem across all of its drafts",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--time-budget", type=float, default=0.0,
        help="stop gracefully after this many minutes (0 = no limit)",
    )
    args = parser.parse_args()

    records = json.loads(Path(args.results).read_text(encoding="utf-8"))
    tasks = {t.task_id: t for t in load_formalmath(limit=None)}
    if args.limit > 0:
        records = records[: args.limit]

    repl_dir, env_dir = default_repl_paths()
    verifier = LeanReplVerifier(repl_dir, env_dir, check_timeout=300)
    out_rows: list[dict] = []
    done: set[str] = set()
    out_path = Path(args.output)
    if out_path.exists():
        prior = json.loads(out_path.read_text(encoding="utf-8"))
        out_rows = [r for r in prior if "checks" in r or r.get("baseline")]
        done = {r["task_id"] for r in out_rows}
        print(f"resuming: {len(done)} theorems in {out_path}")
    deadline = (
        time.time() + args.time_budget * 60 if args.time_budget > 0 else None
    )
    by_context: dict[str, list[dict]] = {}
    for record in records:
        task = tasks.get(record["task_id"])
        if task is None:
            print(f"  missing task {record['task_id']} ({record['theorem_name']})")
            continue
        by_context.setdefault(task.context, []).append(record)

    try:
        for context, group in by_context.items():
            if deadline is not None and time.time() >= deadline:
                print("time budget reached; stopping")
                break
            print(f"loading context for {len(group)} theorems")
            verifier.load_context(context)
            # Every kernel check in this context goes through one counter so
            # the per-theorem budget is exact, including the checks spent
            # inside repair_variants.
            spent_box = {"value": 0}

            def chk(code: str, spent_box=spent_box):
                spent_box["value"] += 1
                return verifier.check(code)

            for record in group:
                if deadline is not None and time.time() >= deadline:
                    print("time budget reached; stopping")
                    break
                t0 = time.time()
                task = tasks[record["task_id"]]
                if record["task_id"] in done:
                    continue
                row = {
                    "task_id": record["task_id"],
                    "theorem_name": record["theorem_name"],
                    "baseline": bool(record["first_success"] is not None),
                    "salvaged": False,
                    "samples": [],
                }
                if row["baseline"]:
                    out_rows.append(row)
                    continue
                spent_box["value"] = 0
                error_drafts = 0
                for index, sample in enumerate(record["samples"]):
                    if spent_box["value"] >= args.theorem_checks:
                        # Per-theorem kernel budget: a hopeless draft must
                        # not starve the rest of the corpus. Skipped samples
                        # are recorded, never counted as failures of the
                        # method.
                        row["samples"].append(
                            {"sample": index, "skipped": "check_budget"})
                        continue
                    completion = sample.get("completion", "")
                    if not completion.strip():
                        continue
                    code = task.statement + completion
                    check = chk(code)
                    entry = {
                        "sample": index,
                        "errors": len(check.errors),
                        "sorries": check.sorries,
                        "verified": check.verified,
                    }
                    if not check.verified:
                        best: dict | None = None
                        # Strategy 1: the draft is already a skeleton (sorries,
                        # no errors) — fill its holes directly.
                        if not check.errors and check.sorries:
                            result = fill_skeleton(
                                chk, code,
                                statement=task.statement,
                                max_checks=args.max_checks,
                            )
                            best = {
                                "strategy": "fill",
                                "verified": result.verified,
                                "remaining": result.remaining,
                                "checks": result.checks,
                                "fills": [
                                    {"source": f.source, "tactic": f.tactic[:160]}
                                    for f in result.fills
                                ],
                            }
                        # Strategy 2: failed steps — relax or graft into a
                        # skeleton, then fill. At most two skeletons per
                        # draft (the deepest failed step and the prefix) and
                        # at most two error drafts per theorem.
                        if (
                            (best is None or not best["verified"])
                            and check.errors
                            and error_drafts < 2
                        ):
                            error_drafts += 1
                            for label, skeleton in list(repair_variants(
                                chk, code, max_holes=4
                            ))[:2]:
                                if spent_box["value"] >= args.theorem_checks:
                                    break
                                result = fill_skeleton(
                                    chk, skeleton,
                                    statement=task.statement,
                                    max_checks=args.max_checks,
                                )
                                entry.setdefault("variants", []).append(
                                    {"strategy": label, "verified": result.verified,
                                     "remaining": result.remaining})
                                if best is None or (
                                    result.verified
                                    and not best.get("verified")
                                ):
                                    best = {
                                        "strategy": label,
                                        "verified": result.verified,
                                        "remaining": result.remaining,
                                        "checks": result.checks,
                                        "fills": [
                                            {"source": f.source, "tactic": f.tactic[:160]}
                                            for f in result.fills
                                        ],
                                    }
                                if result.verified:
                                    break
                        if best is not None:
                            entry.update(best)
                    if entry["verified"]:
                        row["salvaged"] = True
                    row["samples"].append(entry)
                    if row["salvaged"]:
                        break  # theorem is proved; later drafts add nothing
                row["checks"] = spent_box["value"]
                out_rows.append(row)
                print(
                    f"  {task.theorem_name}: baseline={int(row['baseline'])} "
                    f"salvaged={int(row['salvaged'])} "
                    f"samples={len(row['samples'])} "
                    f"({time.time() - t0:.0f}s)",
                    flush=True,
                )
                # Incremental checkpoint: a crash or an interrupt must not
                # lose the theorems already paid for.
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(
                    json.dumps(out_rows, ensure_ascii=False, indent=1),
                    encoding="utf-8",
                )
    finally:
        verifier.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(out_rows, ensure_ascii=False, indent=1), encoding="utf-8")
    unsolved = [r for r in out_rows if not r["baseline"]]
    salvaged = [r for r in unsolved if r["salvaged"]]
    print(
        f"\ntheorems {len(out_rows)} | baseline solved "
        f"{sum(1 for r in out_rows if r['baseline'])} | unsolved "
        f"{len(unsolved)} | salvaged {len(salvaged)}"
    )
    print("salvaged:", [r["theorem_name"] for r in salvaged])
    print(f"results: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
