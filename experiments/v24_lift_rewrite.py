"""Proof-term-guided composition: use each lifted lemma as a simp/rw rule.

The zero-draw composer in ``v24_lift_portfolio`` applies a lemma as a
term (``exact``/``simpa using``/``linarith``).  This variant instead
offers the lemma to Lean's rewriter, which is how a proof-term-guided
assembler would consume a proved equation.  Every candidate is checked
against the original root statement with the lifted preamble in scope.

    python -m experiments.v24_lift_rewrite
"""

from __future__ import annotations

import json
from pathlib import Path

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from experiments.benchmarks.minif2f import load_minif2f

LIFT = Path("results/v24_lift.json")
BASE = Path("results/v24_lift_portfolio.json")
OUT = Path("results/v24_lift_rewrite.json")


def main() -> int:
    rows = json.loads(LIFT.read_text(encoding="utf-8"))
    base = {r["theorem_name"]: r for r in json.loads(
        BASE.read_text(encoding="utf-8"))}
    near = {n["theorem_name"]: n for n in json.loads(
        Path("results/v24_composition_nearmisses.json").read_text(
            encoding="utf-8"))["near_misses"]}
    tasks = {t.theorem_name: t for t in load_minif2f(limit=None)}
    repl_dir, env_dir = default_repl_paths()
    out = []
    for row in rows:
        name = row["theorem_name"]
        if not row["children"] or base.get(name, {}).get("verified"):
            out.append({"theorem_name": name, "children": 0, "verified": False,
                        "checks": 0, "skipped": True})
            continue
        task = tasks[name]
        root_stmt = near[name]["root_statement"]
        verifier = LeanReplVerifier(
            repl_dir, env_dir, check_timeout=20, startup_timeout=240)
        try:
            verifier.load_context(task.context)
        except (RuntimeError, OSError) as exc:
            print(f"  {name}: context failed ({exc!r}); skipped")
            continue
        preamble = row["preamble"]
        cands: list[tuple[str, str]] = []
        for c in row["children"]:
            n = c["name"]
            cands.append((f"simp[{n}]", f"  simp [{n}]"))
            cands.append((f"rw[{n}]", f"  rw [{n}]"))
            cands.append((f"norm_num[{n}]", f"  norm_num [{n}]"))
        checks, hit = 0, None
        for label, body in cands:
            checks += 1
            res = verifier.check(f"{preamble}{root_stmt}\n{body}")
            if res.verified:
                hit = {"label": label, "code": f"{preamble}{root_stmt}\n{body}"}
                break
        out.append({"theorem_name": name, "children": len(row["children"]),
                    "verified": bool(hit), "checks": checks, "hit": hit})
        print(f"{name}: {len(row['children'])} lifted, verified={bool(hit)} "
              f"({checks} checks) {hit['label'] if hit else ''}")
        # A full-Mathlib session costs about a gigabyte; leak one per theorem
        # and the twelfth REPL cannot start.
        verifier.close()
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("converted", sum(1 for r in out if r["verified"]), "/", len(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
