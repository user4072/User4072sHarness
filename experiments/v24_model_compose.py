"""Composition-aware assembly with the frozen prover on the 17 near-misses.

The v19 harness offered proved children as preceding declarations and spent
four samples per root with no instruction to use them. This arm changes the
composition, not the prover:

  guided   prune vacuous and duplicate children, then ask the model to
           assemble the root from the surviving lemmas (``have``-style),
           telling it to ignore any lemma that does not apply.
  replay   all children, no instruction (re-sampled control).

Every reply is checked as a whole declaration, against the original root
statement. One checkpoint row per draw, rewritten atomically.

    python -m experiments.v24_model_compose --arm guided --k 4
    python -m experiments.v24_model_compose --arm guided --k 4 --only imo_1960_p2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ach.inference.dpsk import DpskProverEngine
from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from ach.io_utils import atomic_write
from ach.proving.harness import PROMPT_PREFIX
from ach.proving.skeleton import (
    fill_skeleton,
    raw_reply_text,
    tolerant_body,
    tolerant_code_block,
)
from ach.proving.syntax import signature_key
from experiments.benchmarks.minif2f import load_minif2f

NEAR = Path("results/v24_composition_nearmisses.json")
GUIDE = (
    "-- The lemmas above are already proved and kernel-checked.\n"
    "-- Prove the final theorem. Reuse a lemma with `have` where it applies.\n"
    "-- If a lemma is irrelevant, ignore it and prove the goal directly.\n"
    "-- Do not restate or reprove the lemmas.\n"
)


def pruned(children: list[dict]) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for child in children:
        if child["vacuous"]:
            continue
        key = signature_key(child["statement"])
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        out.append(child)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("guided", "replay"), default="guided")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default="Goedel-Prover-V2-8B.Q8_0")
    parser.add_argument("--num-predict", type=int, default=4096)
    parser.add_argument("--num-ctx", type=int, default=16384)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--fill", action="store_true",
        help="when an assembly reply leaves holes, run the finishing layer "
             "on the whole declaration (<=60 checks per reply)",
    )
    args = parser.parse_args()

    out_path = Path(args.output or f"results/v24_model_{args.arm}.json")
    data = json.loads(NEAR.read_text(encoding="utf-8"))
    tasks = {t.theorem_name: t for t in load_minif2f(limit=None)}
    done: dict[str, dict] = {}
    if out_path.exists():
        done = {r["theorem_name"]: r for r in json.loads(out_path.read_text(encoding="utf-8"))}

    items = data["near_misses"]
    if args.only:
        items = [n for n in items if n["theorem_name"] in set(args.only)]
    if args.limit:
        items = items[: args.limit]

    engine = DpskProverEngine(
        args.model, timeout=600.0, num_predict=args.num_predict,
        num_ctx=args.num_ctx, keep_alive="60m", connection_retries=3,
    )
    repl_dir, env_dir = default_repl_paths()

    for n in items:
        name = n["theorem_name"]
        row = done.get(name)
        if row and len(row["samples"]) >= args.k:
            print(f"skip {name}")
            continue
        task = tasks[name]
        kids = pruned(n["children"]) if args.arm == "guided" else n["children"]
        preamble = "\n".join(c["statement"] for c in kids)
        guide = GUIDE if args.arm == "guided" else ""
        code = f"{task.context}\n{preamble}\n{guide}{n['root_statement']}"
        prompt = PROMPT_PREFIX + code

        verifier = LeanReplVerifier(
            repl_dir, env_dir, check_timeout=300, startup_timeout=240)
        try:
            verifier.load_context(task.context)
        except (RuntimeError, OSError) as exc:
            # A dead REPL must not cost the remaining theorems: record and move
            # on; the checkpoint keeps what was already verified.
            print(f"  {name}: context failed ({exc!r}); skipped")
            continue
        row = row or {
            "theorem_name": name, "task_id": n["task_id"], "arm": args.arm,
            "children_used": [c["id"] for c in kids],
            "children_dropped": [c["id"] for c in n["children"] if c not in kids],
            "samples": [],
        }
        for index in range(len(row["samples"]), args.k):
            started = time.time()
            try:
                reply = engine.infer(prompt)
                raw = raw_reply_text(reply)
                body = reply.text or ""
                if not body.strip():
                    # The strict splice refused the header; the tolerant
                    # parser takes the body after the last ``:= by`` and the
                    # kernel still checks it against the original statement.
                    body = tolerant_body(tolerant_code_block(raw),
                                         n["root_statement"]) or ""
                tokens = reply.stats.total_tokens
            except Exception as exc:  # a transport failure is a sample failure
                raw, body, tokens = "", "", 0
                print(f"  {name} draw {index + 1}: engine error {exc!r}")
            verified = False
            errors = 0
            sorries = 0
            fill = None
            if body.strip():
                code = n["root_statement"] + "\n" + body
                res = verifier.check(code)
                verified = bool(res.verified)
                errors = len(res.errors or [])
                sorries = int(res.sorries or 0)
                if not verified and args.fill and not res.errors and res.sorries:
                    filled = fill_skeleton(
                        verifier.check, code,
                        statement=n["root_statement"], max_checks=60,
                    )
                    verified = bool(filled.verified)
                    fill = {
                        "holes": filled.initial_holes,
                        "remaining": filled.remaining,
                        "checks": filled.checks,
                        "strategy": [f.source for f in filled.fills],
                        "code": filled.code[:4000] if filled.verified else "",
                    }
            row["samples"].append({
                "draw": index + 1, "verified": verified, "errors": errors,
                "sorries": sorries, "fill": fill,
                "tokens": tokens, "latency_s": round(time.time() - started, 1),
                "body": body[:4000], "raw": raw[:2000],
            })
            done[name] = row
            atomic_write(out_path, json.dumps(list(done.values()), indent=1, ensure_ascii=False))
            print(f"{name} draw {index + 1}: verified={verified} errors={errors} "
                  f"({row['samples'][-1]['latency_s']}s)")
        # A full-Mathlib session costs about a gigabyte; leak one per theorem
        # and the twelfth REPL cannot start.
        verifier.close()

    rows = list(done.values())
    conv = [r["theorem_name"] for r in rows if any(s["verified"] for s in r["samples"])]
    print(f"\n{len(rows)} theorems, {sum(len(r['samples']) for r in rows)} draws, "
          f"converted {len(conv)}: {conv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
