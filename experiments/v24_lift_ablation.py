"""Preamble ablation for every accepted in-scope draw.

The lift arm checks ``preamble + root + body``.  A body that never names a
lifted lemma may still have been helped by the preamble in ways the name
scan cannot see, so re-check every accepted body against the bare root
statement.  If it verifies without the preamble, the conversion is a fresh
sample, not a composition.

    python -m experiments.v24_lift_ablation
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from experiments.benchmarks.minif2f import load_minif2f

LIFT = Path("results/v24_lift.json")
NEAR = Path("results/v24_composition_nearmisses.json")
OUT = Path("results/v24_lift_ablation.json")


def main() -> int:
    rows = json.loads(LIFT.read_text(encoding="utf-8"))
    near = {n["theorem_name"]: n for n in
            json.loads(NEAR.read_text(encoding="utf-8"))["near_misses"]}
    tasks = {t.theorem_name: t for t in load_minif2f(limit=None)}
    repl_dir, env_dir = default_repl_paths()

    out = []
    for row in rows:
        accepted = [s for s in row["samples"] if s.get("verified")]
        if not accepted:
            continue
        name = row["theorem_name"]
        n = near[name]
        task = tasks[name]
        verifier = LeanReplVerifier(
            repl_dir, env_dir, check_timeout=300, startup_timeout=240)
        try:
            verifier.load_context(task.context)
        except (RuntimeError, OSError) as exc:
            print(f"  {name}: context failed ({exc!r}); skipped")
            continue
        for s in accepted:
            started = time.time()
            code = f"{n['root_statement']}\n{s['body']}"
            res = verifier.check(code)
            out.append({
                "theorem_name": name,
                "draw": s["draw"],
                "used": s.get("used") or [],
                "fill": bool(s.get("fill")),
                "without_preamble_verified": bool(res.verified),
                "without_preamble_errors": len(res.errors or []),
                "without_preamble_sorries": int(res.sorries or 0),
                "seconds": round(time.time() - started, 1),
            })
            print(f"{name} draw {s['draw']}: used={s.get('used')} "
                  f"without_preamble={res.verified} errors={len(res.errors or [])} "
                  f"sorries={res.sorries} ({out[-1]['seconds']}s)")
        verifier.close()

    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{len(out)} accepted draws; "
          f"{sum(1 for r in out if r['without_preamble_verified'])} verify "
          f"without the preamble; "
          f"{sum(1 for r in out if r['used'])} cite a lifted lemma")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
