"""Audit depth-2 closures: are they compositions or fresh proofs?

For every CLOSED row in results/v24_depth2.json, split the accepted root
block into its preceding declarations (the proved children/grandchildren
offered as deps) and the root declaration.  Then:

* ``cites_premise``: does the root's tactic body name a preceding
  declaration (thm_aux...)?
* ``without_preamble_verified``: re-check root statement + root body in a
  fresh REPL context, so a closure that never needed its premises is
  flagged as a fresh proof, exactly as in the v24 lift ablation.

Writes results/v24_depth2_ablation.json.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from experiments.benchmarks.minif2f import load_minif2f

OUT = Path("results/v24_depth2.json")
ABLATION = Path("results/v24_depth2_ablation.json")
NAME_RE = re.compile(r"^\s*theorem\s+([A-Za-z0-9_'.]+)", re.MULTILINE)


def split_block(code: str, root_name: str) -> tuple[str, str]:
    """Return (preamble, root declaration) for a joined block."""
    starts = [m.start() for m in NAME_RE.finditer(code)]
    if not starts:
        return "", code
    keep = [i for i, pos in enumerate(starts)
            if NAME_RE.match(code, pos).group(1) == root_name]
    if not keep:
        return code[: starts[-1]], code[starts[-1]:]
    index = keep[-1]
    return code[: starts[index]], code[starts[index]:]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(OUT))
    parser.add_argument("--output", default=str(ABLATION))
    parser.add_argument("--check-timeout", type=float, default=300.0)
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    closed = [r for r in data["rows"] if r.get("outcomes", {}).get("D")]
    tasks = {t.theorem_name: t for t in load_minif2f(limit=None)}
    repl_dir, env_dir = default_repl_paths()

    out = []
    if not closed:
        print("no closures to audit")
        Path(args.output).write_text("[]\n", encoding="utf-8")
        return 0

    verifier = LeanReplVerifier(repl_dir, env_dir,
                                check_timeout=args.check_timeout,
                                startup_timeout=600)
    try:
        by_context: dict[str, list] = {}
        for r in closed:
            by_context.setdefault(tasks[r["theorem_name"]].context, []).append(r)
        for context, rows in by_context.items():
            verifier.load_context(context)
            for r in rows:
                task = tasks[r["theorem_name"]]
                nodes = (r.get("dag") or {}).get("nodes", [])
                root = [n for n in nodes if n["id"] == "root"][0]
                code = root.get("proof_text") or ""
                preamble, decl = split_block(code, task.theorem_name)
                names = set(NAME_RE.findall(preamble))
                body = decl.split(":= by", 1)[1] if ":= by" in decl else ""
                cites = sorted(n for n in names
                               if re.search(r"\b" + re.escape(n) + r"\b", body))
                statement = task.statement
                started = time.time()
                res = verifier.check(f"{statement}\n{body}")
                out.append({
                    "theorem_name": r["theorem_name"],
                    "level2_children": sum(1 for n in nodes if n["depth"] >= 2),
                    "premises": sorted(names),
                    "cites_premise": cites,
                    "root_body_chars": len(body),
                    "without_preamble_verified": bool(res.verified),
                    "without_preamble_errors": len(res.errors or []),
                    "seconds": round(time.time() - started, 1),
                })
                print(f"{r['theorem_name']}: premises={len(names)} "
                      f"cites={cites} without_preamble="
                      f"{bool(res.verified)} ({out[-1]['seconds']}s)")
    finally:
        verifier.close()
    Path(args.output).write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                 encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
