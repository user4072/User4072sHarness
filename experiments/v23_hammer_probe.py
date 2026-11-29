"""How much of the salvage is the draft, and how much is the hammer?

For every theorem the recovery pass proved, this probe asks whether a bare
``sorry`` under the same statement — no model draft at all — is closed by
the same deterministic portfolio.  The difference between the two is the
part of the recovery that the model actually contributed.

    python -m experiments.v23_hammer_probe
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from ach.proving.skeleton import fill_skeleton
from experiments.benchmarks.formalmath import load_formalmath


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salvage", default="results/v23_formalmath_salvage.json")
    parser.add_argument("--output", default="results/v23_hammer_probe.json")
    parser.add_argument("--max-checks", type=int, default=60)
    parser.add_argument(
        "--all-unsolved", action="store_true",
        help="probe every theorem the baseline missed, not only the "
             "salvaged ones (the hammer-only control)",
    )
    args = parser.parse_args()

    salvage = json.loads(Path(args.salvage).read_text(encoding="utf-8"))
    tasks = {t.task_id: t for t in load_formalmath(limit=None)}
    if args.all_unsolved:
        rows = [r for r in salvage if not r.get("baseline")]
    else:
        rows = [r for r in salvage if r.get("salvaged")]
    repl_dir, env_dir = default_repl_paths()

    out: list[dict] = []
    by_context: dict[str, list[dict]] = {}
    for row in rows:
        task = tasks[row["task_id"]]
        by_context.setdefault(task.context, []).append(row)

    for context, group in by_context.items():
        verifier = LeanReplVerifier(repl_dir, env_dir, check_timeout=300)
        try:
            verifier.load_context(context)
            for row in group:
                task = tasks[row["task_id"]]
                bare = task.statement + " sorry"
                result = fill_skeleton(
                    verifier.check, bare,
                    statement=task.statement,
                    max_checks=args.max_checks,
                )
                hit = next(
                    (s for s in row["samples"] if s.get("verified")), {})
                out.append(
                    {
                        "theorem_name": row["theorem_name"],
                        "draft_strategy": hit.get("strategy"),
                        "draft_fills": hit.get("fills"),
                        "draft_checks": hit.get("checks"),
                        "bare_solved": result.verified,
                        "bare_checks": result.checks,
                        "bare_fills": [
                            {"source": f.source, "tactic": f.tactic[:160]}
                            for f in result.fills
                        ],
                    }
                )
                print(f"  {row['theorem_name']}: draft={hit.get('strategy')} "
                      f"bare={int(result.verified)} "
                      f"({result.checks} checks)", flush=True)
        finally:
            verifier.close()

    Path(args.output).write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    bare = sum(1 for r in out if r["bare_solved"])
    print(f"\nbare sorry closed by the same portfolio: {bare}/{len(out)}")
    print(f"results: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
