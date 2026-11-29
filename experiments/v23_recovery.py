"""v23 experiment: kernel-guarded sample recovery on miniF2F's hard split.

v19 measured a large protocol loss: of 871 parseable dpskcot code blocks,
only 574 reproduced the declaration header the strict splice anchor
requires, and every other draft was discarded unverified. A draft that
does not echo the header, or that closes the goal and then fails on an
unrelated trailing tactic, can still be a proof. This run measures how
many discarded samples a kernel-guarded recovery salvages, at zero extra
sampling, and how many near-misses a skeleton repair salvages for a few
extra draws.

Protocol (paired with v19 arm B, which solved 160/244):

    strict    the v19 splice: last code block, body after the exact
              header match, whole declaration kernel-checked
    tolerant  body after the last ``:= by`` of the block, spliced into
              the *original* statement and kernel-checked
    prefix    every line-boundary prefix of the body before the first
              kernel error, spliced and checked
    repair    the best two failed drafts are turned into hole skeletons
              (inner-step relaxation and false-step grafting) and filled
              by the deterministic portfolio first, then by model draws

Every arm is accepted only on a whole-declaration kernel check, so no
recovery can make the result unsound. The direct stream is charged and
stopped exactly like arm B (first strict success, up to K draws), which
keeps S and T/P paired sample for sample.

    python -m experiments.v23_recovery --from-v19 results/v19_...json
    python -m experiments.v23_recovery --pilot 3        # quick smoke
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from ach.inference.dpsk import DpskProverEngine, last_declaration
from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from ach.io_utils import atomic_write
from ach.proving.harness import PROMPT_PREFIX
from ach.proving.syntax import signature_key
from ach.proving.skeleton import (
    error_body_line,
    extract_skeleton_body,
    fill_skeleton,
    prefix_bodies,
    raw_reply_text,
    repair_variants,
    tolerant_body,
    tolerant_code_block,
)
from experiments.benchmarks.minif2f import MiniF2FTask, load_minif2f


def _exact_mcnemar(a: int, b: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = a + b
    if n == 0:
        return 1.0
    # P(X >= max(a, b)) under Binomial(n, 1/2), doubled, capped at 1.
    from math import comb

    tail = sum(comb(n, k) for k in range(max(a, b), n + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _body_line_start(statement: str) -> int:
    return statement.count("\n")


def _check_body(check, statement: str, body: str):
    return check(statement + body)


def _prefix_recovery(check, statement: str, body: str, limit: int):
    """Longest prefix that verifies, scanning before the first error line."""
    probe = _check_body(check, statement, body)
    if probe.verified:
        return body, probe
    if not probe.errors:
        # Only ``sorry`` holes remain: no truncation can close the goal,
        # so prefix search would spend checks without a possible payoff.
        return None, probe
    stop = error_body_line(probe.raw, statement + body, _body_line_start(statement))
    for candidate in prefix_bodies(body, stop_line=stop, limit=limit):
        result = check(statement + candidate)
        if result.verified:
            return candidate, result
    return None, probe


def recover_sample(
    check,
    statement: str,
    raw: str,
    strict_text: str,
    *,
    context: str = "",
    prefix_limit: int = 30,
) -> dict:
    """Run tolerant and prefix recovery on one raw draft.

    ``block_compiles`` measures the official whole-block protocol: the
    draft's own declaration is compiled with the import head. A block can
    compile while proving a *different* statement (the model restated the
    goal), which is exactly the unsound acceptance the strict splice
    refuses; the tolerant column resolves the ambiguity soundly.
    """
    block = tolerant_code_block(raw)
    out = {
        "block": block is not None,
        "header": False,
        "strict": False,
        "tolerant": False,
        "prefix": False,
        "block_compiles": False,
        "alpha_same": False,
        "errors": 0,
        "body_chars": 0,
        "body": "",
    }
    if block is None:
        return out
    if re.search(r"^[ \t]*(?:theorem|lemma|example)\b", block, re.MULTILINE):
        out["block_compiles"] = check(context + block).verified
    block_key = signature_key(block)
    out["alpha_same"] = bool(block_key) and block_key == signature_key(statement)
    declaration = last_declaration(statement)
    header_body = tolerant_body(block, declaration)
    out["header"] = bool(strict_text) and header_body is not None
    body = tolerant_body(block)
    if body is None:
        return out
    out["body_chars"] = len(body)
    out["body"] = body[:6000]
    if strict_text.strip():
        strict_result = _check_body(check, statement, strict_text)
        out["strict"] = strict_result.verified
        out["errors"] = len(strict_result.errors)
        if out["strict"]:
            out["tolerant"] = True
            out["prefix"] = True
            return out
    result = _check_body(check, statement, body)
    if result.verified:
        out["tolerant"] = True
        out["prefix"] = True
        out["errors"] = 0
        return out
    out["errors"] = min(out["errors"] or 10**9, len(result.errors))
    recovered, result = _prefix_recovery(check, statement, body, prefix_limit)
    if recovered is not None:
        out["prefix"] = True
        out["errors"] = 0
        out["body"] = recovered[:6000]
    else:
        out["errors"] = min(out["errors"], len(result.errors))
    return out


def _repair_arm(
    check,
    engine,
    task: MiniF2FTask,
    drafts: list[str],
    *,
    max_draws: int,
    on_log=None,
) -> dict:
    """Turn up to two failed drafts into skeletons and fill them."""
    report = {
        "attempts": [],
        "draws": 0,
        "tokens": 0,
        "verified": False,
        "fills": [],
        "checks": 0,
    }
    remaining = max_draws
    tried: set[str] = set()
    for body in drafts[:2]:
        code = task.statement + body
        if code in tried:
            continue
        tried.add(code)
        try:
            variants = repair_variants(check, code)
        except Exception as exc:  # noqa: BLE001 - one draft must not kill the run
            report["attempts"].append({"error": str(exc)[:200]})
            continue
        # A draft that already elaborates with ``sorry`` holes is the most
        # promising kind: the model wrote the whole proof and left the
        # closing steps open, so fill those holes before relaxing anything.
        probe = check(code)
        if not probe.errors and probe.sorries:
            variants = [("fill", code), *variants]
        for label, skeleton in variants:
            if remaining <= 0:
                break

            def on_draw(rem=remaining):
                return rem > 0

            # fill_skeleton charges draws through its own counter; the
            # callback reserves the remaining shared budget.
            draws_before = report["draws"]
            result = fill_skeleton(
                check,
                skeleton,
                engine=engine,
                context=task.context,
                statement=task.statement,
                max_draws=remaining,
                max_checks=60,
                on_draw=on_draw,
            )
            spent = result.draws
            report["draws"] += spent
            report["tokens"] += result.tokens
            report["checks"] += result.checks
            remaining = max(0, remaining - spent)
            report["attempts"].append(
                {
                    "strategy": label,
                    "holes": result.initial_holes,
                    "remaining": result.remaining,
                    "verified": result.verified,
                    "draws": spent,
                    "checks": result.checks,
                    "fills": [
                        {"source": f.source, "tactic": f.tactic[:200]}
                        for f in result.fills
                    ],
                }
            )
            if on_log is not None:
                on_log(label, result)
            if result.verified:
                report["verified"] = True
                report["fills"] = [
                    {"source": f.source, "tactic": f.tactic[:200]}
                    for f in result.fills
                ]
                return report
            if draws_before == report["draws"] and not result.fills:
                break  # this skeleton cannot be filled, try the next draft
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Goedel-Prover-V2-8B.Q8_0")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--from-v19", default=None,
                        help="v19 results JSON; default selects its B-unsolved")
    parser.add_argument("--theorems", default=None,
                        help="optional JSON list of theorem names to run")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--pilot", type=int, default=0,
                        help="run only the first N selected theorems")
    parser.add_argument("--k-direct", type=int, default=8)
    parser.add_argument("--no-early-stop", action="store_true",
                        help="draw all K samples even after the first strict "
                             "success (protocol audit; pass@K unchanged)")
    parser.add_argument("--repair-draws", type=int, default=4)
    parser.add_argument("--prefix-limit", type=int, default=30)
    parser.add_argument("--num-predict", type=int, default=4096)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--check-timeout", type=float, default=300.0)
    parser.add_argument("--output", default="results/v23_recovery.json")
    args = parser.parse_args()

    tasks = {t.theorem_name: t for t in load_minif2f(limit=None)}
    if args.theorems:
        names = json.loads(Path(args.theorems).read_text(encoding="utf-8"))
    elif args.from_v19:
        rows = json.loads(Path(args.from_v19).read_text(encoding="utf-8"))
        names = [r["theorem_name"] for r in rows if not r["outcomes"]["B"]]
    else:
        names = list(tasks)
    if args.limit > 0:
        names = names[: args.limit]
    if args.pilot > 0:
        names = names[: args.pilot]
    selected = [tasks[name] for name in names if name in tasks]
    if not selected:
        print("no theorems selected")
        return 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if out_path.exists():
        done = {r["theorem_name"]: r for r in json.loads(
            out_path.read_text(encoding="utf-8"))}
        print(f"resuming: {len(done)} theorems in {out_path}")

    engine = DpskProverEngine(
        args.model, args.base_url, timeout=args.timeout,
        num_predict=args.num_predict, num_ctx=args.num_ctx,
    )
    repl_dir, env_dir = default_repl_paths()
    verifier = LeanReplVerifier(repl_dir, env_dir, check_timeout=args.check_timeout)
    print(
        f"{len(selected)} theorems | K={args.k_direct} | repair draws "
        f"{args.repair_draws} | num_predict {args.num_predict} | "
        f"num_ctx {args.num_ctx}"
    )

    def save() -> None:
        atomic_write(
            out_path,
            json.dumps(list(done.values()), ensure_ascii=False, indent=1),
        )

    try:
        by_context: dict[str, list[MiniF2FTask]] = {}
        for task in selected:
            by_context.setdefault(task.context, []).append(task)
        for context, group in by_context.items():
            print(f"loading context for {len(group)} theorems")
            verifier.load_context(context)
            for task in group:
                if task.theorem_name in done and not done[task.theorem_name].get("error"):
                    print(f"  skip {task.theorem_name} (done)")
                    continue
                started = time.time()
                record = {
                    "theorem_name": task.theorem_name,
                    "task_id": task.task_id,
                    "category": task.category,
                }
                try:
                    prompt = PROMPT_PREFIX + context + task.statement
                    samples = []
                    strict_ok = tolerant_ok = prefix_ok = False
                    bodies: list[tuple[int, int, str]] = []  # (errors, -len, body)
                    for index in range(args.k_direct):
                        reply = engine.infer(prompt)
                        raw = raw_reply_text(reply)
                        sample = recover_sample(
                            verifier.check, task.statement, raw, reply.text,
                            context=context, prefix_limit=args.prefix_limit,
                        )
                        sample["tokens"] = reply.stats.total_tokens
                        sample["latency_s"] = round(
                            reply.stats.latency_ms / 1000.0, 1)
                        samples.append(sample)
                        strict_ok |= sample["strict"]
                        tolerant_ok |= sample["tolerant"]
                        prefix_ok |= sample["prefix"]
                        if not (sample["strict"] or sample["tolerant"] or sample["prefix"]):
                            if sample["body"]:
                                bodies.append(
                                    (sample["errors"], -sample["body_chars"],
                                     sample["body"])
                                )
                        print(
                            f"    draw {index + 1}: hdr={int(sample['header'])} "
                            f"blk={int(sample['block_compiles'])} "
                            f"strict={int(sample['strict'])} "
                            f"tol={int(sample['tolerant'])} "
                            f"pfx={int(sample['prefix'])} "
                            f"err={sample['errors']} "
                            f"{sample['latency_s']}s"
                        )
                        sys.stdout.flush()
                        if sample["strict"] and not args.no_early_stop:
                            break
                    bodies.sort()
                    repair = {"verified": False, "draws": 0, "tokens": 0,
                              "attempts": [], "fills": []}
                    if not (strict_ok or tolerant_ok or prefix_ok):
                        repair = _repair_arm(
                            verifier.check, engine, task,
                            [body for _e, _l, body in bodies],
                            max_draws=args.repair_draws,
                        )
                    record.update(
                        {
                            "samples": samples,
                            "strict": strict_ok,
                            "tolerant": tolerant_ok,
                            "prefix": prefix_ok,
                            "repair": repair,
                            "final": strict_ok or tolerant_ok or prefix_ok
                            or repair["verified"],
                            "elapsed_s": round(time.time() - started, 1),
                        }
                    )
                except Exception as exc:  # noqa: BLE001 - keep long runs alive
                    record["error"] = str(exc)[:300]
                    print(f"  {task.theorem_name}: ERROR {exc}")
                done[task.theorem_name] = record
                save()
                print(
                    f"  {task.theorem_name}: S={int(record.get('strict', False))} "
                    f"T={int(record.get('tolerant', False))} "
                    f"P={int(record.get('prefix', False))} "
                    f"R={int(record.get('repair', {}).get('verified', False))} "
                    f"({record.get('elapsed_s', 0)}s)"
                )
                sys.stdout.flush()
    finally:
        verifier.close()

    records = [r for r in done.values() if not r.get("error")]
    n = len(records)
    counts = {
        "S": sum(1 for r in records if r["strict"]),
        "T": sum(1 for r in records if r["tolerant"]),
        "P": sum(1 for r in records if r["prefix"]),
        "R": sum(1 for r in records if r["repair"]["verified"]),
        "final": sum(1 for r in records if r["final"]),
    }
    samples = [s for r in records for s in r["samples"]]
    blocks = [s for s in samples if s["block"]]
    discarded = [s for s in blocks if not s["header"]]
    recovered = [s for s in samples if s["tolerant"] and not s["strict"]]
    alpha = [s for s in discarded if s["alpha_same"] and s["block_compiles"]]
    drift = [s for s in blocks if s["block_compiles"] and not s["alpha_same"]]
    print(f"\nv23 recovery over {n} theorems: {counts}")
    print(
        f"draws {len(samples)} | blocks {len(blocks)} | header "
        f"{len(blocks) - len(discarded)} | discarded-header "
        f"{len(discarded)} | recovered {len(recovered)} | "
        f"alpha-restatement {len(alpha)} | drift {len(drift)}"
    )
    t_vs_s = _exact_mcnemar(
        sum(1 for r in records if r["tolerant"] and not r["strict"]),
        sum(1 for r in records if r["strict"] and not r["tolerant"]),
    )
    p_vs_s = _exact_mcnemar(
        sum(1 for r in records if r["prefix"] and not r["strict"]),
        sum(1 for r in records if r["strict"] and not r["prefix"]),
    )
    f_vs_s = _exact_mcnemar(
        sum(1 for r in records if r["final"] and not r["strict"]),
        sum(1 for r in records if r["strict"] and not r["final"]),
    )
    print(f"McNemar tolerant vs strict: p={t_vs_s:.4f}")
    print(f"McNemar prefix   vs strict: p={p_vs_s:.4f}")
    print(f"McNemar final    vs strict: p={f_vs_s:.4f}")
    draws = sum(len(r["samples"]) + r["repair"]["draws"] for r in records)
    print(f"model draws: {draws} "
          f"(direct {sum(len(r['samples']) for r in records)}, "
          f"repair {sum(r['repair']['draws'] for r in records)})")
    print(f"results: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
