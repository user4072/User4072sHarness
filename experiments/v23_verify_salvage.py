"""Independent re-verification of the offline salvage rows.

For each salvaged theorem, re-run the deterministic fill on the stored
completion with a *fresh* REPL and check the resulting whole declaration
on a second fresh context load. Prints the proof that was accepted so the
recovery can be inspected, and records the result in
``results/v23_salvage_verify.json``.

    python -m experiments.v23_verify_salvage
    python -m experiments.v23_verify_salvage --names omni_theorem_2732
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from ach.proving.skeleton import fill_skeleton, repair_variants
from experiments.benchmarks.formalmath import load_formalmath


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/v15_formalmath_easy_full.json")
    parser.add_argument("--salvage", default="results/v23_formalmath_salvage.json")
    parser.add_argument("--output", default="results/v23_salvage_verify.json")
    parser.add_argument("--names", nargs="*", default=None)
    parser.add_argument("--max-checks", type=int, default=60)
    args = parser.parse_args()

    records = json.loads(Path(args.results).read_text(encoding="utf-8"))
    salvage = json.loads(Path(args.salvage).read_text(encoding="utf-8"))
    tasks = {t.task_id: t for t in load_formalmath(limit=None)}
    salvaged = [r for r in salvage if r.get("salvaged")]
    if args.names:
        salvaged = [r for r in salvaged if r["theorem_name"] in set(args.names)]
    rep = {r["task_id"]: r for r in records}

    repl_dir, env_dir = default_repl_paths()
    out: list[dict] = []
    for row in salvaged:
        task = tasks[row["task_id"]]
        record = rep[row["task_id"]]
        # Re-derive with a fresh server: the fill must reproduce.
        verifier = LeanReplVerifier(repl_dir, env_dir, check_timeout=300)
        try:
            verifier.load_context(task.context)
            found = None
            for index, sample in enumerate(record["samples"]):
                completion = sample.get("completion", "")
                if not completion.strip():
                    continue
                code = task.statement + completion
                first = verifier.check(code)
                if first.verified:
                    found = {"sample": index, "code": code, "strategy": "direct"}
                    break
                if not first.errors and first.sorries:
                    res = fill_skeleton(
                        verifier.check, code,
                        statement=task.statement, max_checks=args.max_checks,
                    )
                    if res.verified:
                        found = {"sample": index, "code": res.code,
                                 "strategy": "fill"}
                        break
                if first.errors:
                    for label, skeleton in list(repair_variants(
                        verifier.check, code, max_holes=4
                    ))[:2]:
                        res = fill_skeleton(
                            verifier.check, skeleton,
                            statement=task.statement,
                            max_checks=args.max_checks,
                        )
                        if res.verified:
                            found = {"sample": index, "code": res.code,
                                     "strategy": label}
                            break
                    if found:
                        break
            out.append(
                {
                    "theorem_name": row["theorem_name"],
                    "task_id": row["task_id"],
                    "reproduced": found is not None,
                    "strategy": (found or {}).get("strategy"),
                    "sample": (found or {}).get("sample"),
                    "code": (found or {}).get("code", ""),
                }
            )
        finally:
            verifier.close()
        status = "OK" if found else "MISS"
        print(f"  {row['theorem_name']}: {status} "
              f"{(found or {}).get('strategy', '')} "
              f"sample={(found or {}).get('sample')}", flush=True)

    # Second, independent check: a brand-new verifier loads each context and
    # checks the accepted code alone, with no fill machinery involved.
    confirmed = []
    by_context: dict[str, list[dict]] = {}
    for entry in out:
        if not entry["reproduced"]:
            continue
        task = tasks[entry["task_id"]]
        by_context.setdefault(task.context, []).append(entry)
    for context, group in by_context.items():
        verifier = LeanReplVerifier(repl_dir, env_dir, check_timeout=300)
        try:
            verifier.load_context(context)
            for entry in group:
                check = verifier.check(entry["code"])
                entry["independent_check"] = check.verified
                entry["independent_errors"] = len(check.errors)
                confirmed.append(check.verified)
                print(f"  independent {entry['theorem_name']}: "
                      f"{int(check.verified)}", flush=True)
        finally:
            verifier.close()

    Path(args.output).write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nreproduced {sum(1 for e in out if e['reproduced'])}/{len(out)}; "
          f"independently confirmed {sum(confirmed)}/{len(confirmed)}")
    print(f"results: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
