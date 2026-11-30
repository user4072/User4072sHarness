"""How much does a bigger hammer raise the finishing floor?

The floor (empty-draft control) is the deterministic tactic portfolio
applied to the bare goal. This probe replays the kernel-only measurement
on the stored best-of-8 misses with an EXTENDED portfolio, to see whether
the thin 2/84 floor on miniF2F is instrument-limited or benchmark-limited.

Every attempt is a whole-declaration kernel check (statement + one
tactic), so a wrong tactic costs only a check. No model is called.

    .venv/Scripts/python.exe -m experiments.floor_expansion_probe
    .venv/Scripts/python.exe -m experiments.floor_expansion_probe --limit 20
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from ach.io_utils import atomic_write
from ach.proving.skeleton import BASE_TACTICS
from experiments.benchmarks.minif2f import load_minif2f

SKILL_REUSE_CK = Path("results/v19_minif2f_full_Goedel-Prover-V2-8B.Q8_0.json")
OUT = Path("results/floor_expansion_probe.json")

#: Candidates the base floor does not try. Kept generic (no theorem-specific
#: simp sets) so the probe measures the instrument, not the benchmark.
EXTENDED_TACTICS: tuple[str, ...] = (
    "push_cast",
    "exact_mod_cast",
    "polyrith",
    "gcongr",
    "aesop",
    "aesop (add safe [constructors])",
    "simp_all?",
    "norm_num1",
)


def misses() -> list[str]:
    records = json.loads(SKILL_REUSE_CK.read_text(encoding="utf-8"))
    return [
        r["theorem_name"] for r in records
        if isinstance(r, dict) and "outcomes" in r and not r["outcomes"].get("B")
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", default=str(OUT))
    parser.add_argument("--check-timeout", type=float, default=120.0)
    args = parser.parse_args()

    names = misses()
    if args.limit > 0:
        names = names[: args.limit]
    tasks = {t.theorem_name: t for t in load_minif2f(limit=None)}
    selected = [tasks[n] for n in names if n in tasks]
    print(f"floor probe: {len(selected)} misses, "
          f"{len(BASE_TACTICS)} base + {len(EXTENDED_TACTICS)} extended tactics")

    out_path = Path(args.output)
    done: dict[str, dict] = {}
    if out_path.exists():
        done = {r["theorem_name"]: r for r in json.loads(out_path.read_text(encoding="utf-8"))}

    repl_dir, env_dir = default_repl_paths()
    verifier = LeanReplVerifier(
        repl_dir, env_dir, check_timeout=args.check_timeout, startup_timeout=600
    )
    try:
        verifier.load_context(selected[0].context if selected else "")
        for task in selected:
            name = task.theorem_name
            row = done.get(name)
            if row is not None:
                print(f"skip {name}")
                continue
            started = time.time()
            base_hit = extended_hit = None
            attempts = 0
            # base portfolio first (the reported floor), then the candidates
            for tactic in (*BASE_TACTICS, *EXTENDED_TACTICS):
                attempts += 1
                code = f"{task.statement}\n  {tactic}"
                result = verifier.check(code)
                if result.verified:
                    if tactic in BASE_TACTICS:
                        base_hit = tactic
                    else:
                        extended_hit = tactic
                    break
            row = {
                "theorem_name": name,
                "domain": task.category,
                "attempts": attempts,
                "base_hit": base_hit,
                "extended_hit": extended_hit,
                "seconds": round(time.time() - started, 1),
            }
            done[name] = row
            atomic_write(out_path, json.dumps(list(done.values()), indent=1,
                                              ensure_ascii=False))
            if base_hit or extended_hit:
                print(f"  {name:<36} base={base_hit} extended={extended_hit}")
    finally:
        verifier.close()

    rows = list(done.values())
    base = [r for r in rows if r["base_hit"]]
    ext = [r for r in rows if r["extended_hit"]]
    print(f"\nrows {len(rows)} | base closes {len(base)} | "
          f"extended-only closes {len(ext)}")
    if ext:
        print("extended-only:", [r["theorem_name"] for r in ext])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
