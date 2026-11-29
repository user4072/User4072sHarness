"""Deterministic composition over the lifted children (no model draws).

For every lifted child, apply it to the root's own binders (the lifted
lemma takes them as explicit arguments, in source order) and try a small
portfolio of closers.  A hit is a root proved from its proved children
alone --- composition with zero sampling.  Every candidate is checked
against the original root statement.

    python -m experiments.v24_lift_portfolio
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from experiments.benchmarks.minif2f import load_minif2f

LIFT = Path("results/v24_lift.json")
OUT = Path("results/v24_lift_portfolio.json")


def main() -> int:
    rows = json.loads(LIFT.read_text(encoding="utf-8"))
    near = {n["theorem_name"]: n for n in json.loads(
        Path("results/v24_composition_nearmisses.json").read_text(
            encoding="utf-8"))["near_misses"]}
    tasks = {t.theorem_name: t for t in load_minif2f(limit=None)}
    repl_dir, env_dir = default_repl_paths()
    out = []
    for row in rows:
        name = row["theorem_name"]
        if not row["children"]:
            out.append({"theorem_name": name, "children": 0, "verified": False,
                        "checks": 0})
            continue
        task = tasks[name]
        root_stmt = near[name]["root_statement"]
        verifier = LeanReplVerifier(repl_dir, env_dir, check_timeout=20)
        verifier.load_context(task.context)
        preamble = row["preamble"]
        args = [" ".join(c["root_intro"]) for c in row["children"]]
        names = [c["name"] for c in row["children"]]
        cands: list[tuple[str, str]] = []
        for n, a in zip(names, args):
            call = f"{n} {a}".strip()
            cands.append((f"exact:{n}", f"  exact {call}"))
            cands.append((f"simpa:{n}", f"  simpa using {call}"))
            cands.append((f"linarith:{n}", f"  linarith [{call}]"))
            cands.append((f"omega:{n}", f"  omega"))
        cands.append(("simp_all", "  simp_all"))
        checks, hit = 0, None
        for label, body in cands:
            checks += 1
            res = verifier.check(f"{preamble}{root_stmt}\n{body}")
            if res.verified:
                hit = {"label": label, "code": f"{preamble}{root_stmt}\n{body}"}
                break
        out.append({"theorem_name": name, "children": len(names),
                    "verified": bool(hit), "checks": checks,
                    "hit": hit})
        print(f"{name}: {len(names)} lifted, verified={bool(hit)} "
              f"({checks} checks) {hit['label'] if hit else ''}")
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("converted", sum(1 for r in out if r["verified"]), "/", len(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
