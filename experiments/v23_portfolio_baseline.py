"""A deterministic tactic portfolio as a zero-sample baseline.

For every theorem a frozen prover missed at pass@K, ask whether the same
20-tactic portfolio that finishes drafts (``ach.proving.skeleton``) can
close the bare goal — ``statement + sorry`` — with no model draft at all.
Every acceptance is a whole-declaration kernel check, so this baseline
is sound by construction.

    python -m experiments.v23_portfolio_baseline --bench minif2f
    python -m experiments.v23_portfolio_baseline --bench formalmath \
        --slice easy

Checkpoints after every theorem; resumes from an existing output file.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from ach.io_utils import atomic_write
from ach.proving.skeleton import fill_skeleton


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", choices=["minif2f", "formalmath"],
                        default="minif2f")
    parser.add_argument("--slice", default="easy")
    parser.add_argument("--from-results", default=None,
                        help="results JSON whose unsolved theorems to use")
    parser.add_argument("--max-checks", type=int, default=40)
    parser.add_argument("--all-theorems", action="store_true")
    parser.add_argument("--output", default=None)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.bench == "minif2f":
        from experiments.benchmarks.minif2f import load_minif2f

        tasks = load_minif2f(limit=None)
        results_path = args.from_results or (
            "results/v19_minif2f_full_Goedel-Prover-V2-8B.Q8_0.json")
        out_default = "results/v23_portfolio_minif2f.json"
    else:
        from experiments.benchmarks.formalmath import load_formalmath

        tasks = load_formalmath(limit=None)
        if args.slice == "easy":
            tasks = [t for t in tasks if "Prealgebra" in t.domain]
            results_path = args.from_results or (
                "results/v15_formalmath_easy_full.json")
            out_default = "results/v23_portfolio_formalmath_easy.json"
        else:
            tasks = [t for t in tasks if "Prealgebra" not in t.domain]
            results_path = args.from_results or (
                "results/v15_formalmath_medium40.json")
            out_default = "results/v23_portfolio_formalmath_medium.json"

    selected = list(tasks)
    if Path(results_path).exists() and not args.all_theorems:
        results = json.loads(Path(results_path).read_text(encoding="utf-8"))
        solved = {
            r.get("theorem_name")
            for r in results
            if (r.get("outcomes", {}).get("B")
                or r.get("first_success") is not None)
        }
        # Restrict to the theorems the results file actually covers: a
        # domain filter can match many more tasks than the run sampled,
        # and comparing against a different population would be wrong.
        covered = {r.get("theorem_name") for r in results}
        selected = [
            t for t in selected
            if t.theorem_name in covered and t.theorem_name not in solved
        ]
    if args.limit > 0:
        selected = selected[: args.limit]
    if not selected:
        print("no theorems selected")
        return 1

    out_path = Path(args.output or out_default)
    done: dict[str, dict] = {}
    if out_path.exists():
        done = {r["theorem_name"]: r for r in json.loads(
            out_path.read_text(encoding="utf-8"))}
        print(f"resuming: {len(done)} theorems in {out_path}")

    repl_dir, env_dir = default_repl_paths()
    verifier = LeanReplVerifier(repl_dir, env_dir, check_timeout=300)
    print(f"{len(selected)} unsolved {args.bench} theorems | "
          f"max_checks {args.max_checks}")

    try:
        by_context: dict[str, list] = {}
        for task in selected:
            by_context.setdefault(task.context, []).append(task)
        for context, group in by_context.items():
            print(f"loading context for {len(group)} theorems", flush=True)
            verifier.load_context(context)
            for task in group:
                if task.theorem_name in done and not done[task.theorem_name].get("error"):
                    continue
                t0 = time.time()
                try:
                    code = task.statement + " sorry"
                    result = fill_skeleton(
                        verifier.check, code,
                        statement=task.statement,
                        max_checks=args.max_checks,
                    )
                    record = {
                        "theorem_name": task.theorem_name,
                        "task_id": getattr(task, "task_id", task.theorem_name),
                        "solved": result.verified,
                        "checks": result.checks,
                        "fills": [
                            {"source": f.source, "tactic": f.tactic[:160]}
                            for f in result.fills
                        ],
                        "remaining": result.remaining,
                        "seconds": round(time.time() - t0, 1),
                    }
                except Exception as exc:  # noqa: BLE001 - keep long runs alive
                    record = {
                        "theorem_name": task.theorem_name,
                        "error": str(exc)[:200],
                    }
                done[task.theorem_name] = record
                atomic_write(out_path, json.dumps(
                    list(done.values()), ensure_ascii=False, indent=1))
                print(f"  {task.theorem_name}: "
                      f"{'SOLVED' if record.get('solved') else 'no'} "
                      f"({record.get('checks', 0)} checks, "
                      f"{record.get('seconds', 0)}s)", flush=True)
    finally:
        verifier.close()

    rows = [r for r in done.values() if not r.get("error")]
    solved = [r for r in rows if r["solved"]]
    print(f"\nportfolio proves {len(solved)}/{len(rows)} of the missed "
          f"theorems at zero samples")
    print("solved:", [r["theorem_name"] for r in solved])
    print(f"results: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
