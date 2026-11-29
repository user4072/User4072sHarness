"""Empty-draft control for the 17 composition near-misses.

Before attributing any conversion to composition, the root must fail the
same finishing layer with no draft at all. This runs the floor on each
near-miss (statement + ``sorry``) with the identical 60-check budget.

    python -m experiments.v24_bare_control
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from ach.proving.skeleton import fill_skeleton
from experiments.benchmarks.minif2f import load_minif2f

NEAR = Path("results/v24_composition_nearmisses.json")
OUT = Path("results/v24_bare_control.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--near", default=str(NEAR))
    parser.add_argument("--output", default=str(OUT))
    parser.add_argument("--max-checks", type=int, default=60)
    args = parser.parse_args()

    data = json.loads(Path(args.near).read_text(encoding="utf-8"))
    tasks = {t.theorem_name: t for t in load_minif2f(limit=None)}
    out_path = Path(args.output)
    done: dict[str, dict] = {}
    if out_path.exists():
        done = {r["theorem_name"]: r for r in json.loads(out_path.read_text(encoding="utf-8"))}

    repl_dir, env_dir = default_repl_paths()
    for n in data["near_misses"]:
        name = n["theorem_name"]
        if name in done:
            print(f"skip {name}")
            continue
        task = tasks[name]
        verifier = LeanReplVerifier(repl_dir, env_dir, check_timeout=300)
        verifier.load_context(task.context)
        result = fill_skeleton(
            verifier.check, n["root_statement"] + "\n  sorry",
            statement=n["root_statement"], max_checks=args.max_checks,
        )
        done[name] = {
            "theorem_name": name,
            "floor_verified": bool(result.verified),
            "checks": result.checks,
            "holes": result.initial_holes,
            "code": result.code[:3000] if result.verified else "",
        }
        out_path.write_text(json.dumps(list(done.values()), indent=1, ensure_ascii=False),
                            encoding="utf-8")
        print(f"{name}: floor={done[name]['floor_verified']} checks={result.checks}")

    rows = list(done.values())
    print(f"\n{len(rows)} rows, floor closes "
          f"{sum(1 for r in rows if r['floor_verified'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
