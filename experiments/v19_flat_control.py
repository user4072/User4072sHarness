"""Compute-matched flat-continuation control for the proof-DAG runs.

The DAG arm (D) spends extra samples *after* the shared direct prefix:
structural child/assembly windows on some theorems, and nothing on others.
This experiment asks the question the paper's discussion leaves open: with
the same number of extra samples spent flat, would the same theorems be
proved?

Arm E is defined per theorem, against a source v18/v19 checkpoint:

    prefix solved        E inherits the proof; extra budget 0.
    prefix failed        E gets exactly ``samples - direct.n_samples``
                         further direct samples (the DAG's own spend on
                         that theorem), stopping at the first kernel
                         success. The prefix is shared and already paid,
                         so it is not redrawn.

Samples are the paper's cost currency. Planner calls are not matched:
E receives fewer model calls than D whenever D bought plans, which makes
the control conservative for the structural arm. Tokens burned by E's
extra samples are reported next to D's structural sample count.

The control is not a new benchmark run; it is a targeted continuation of
an existing one, so it is reported as such. ``--only-repairs`` restricts
the run to the theorems D actually repaired (the decisive discordant set);
the default spends the full extra budget, including theorems both arms
miss, so total samples match D.

Usage:
    .venv/Scripts/python.exe experiments/v19_flat_control.py \
        results/v19_minif2f_full_Goedel-Prover-V2-8B.Q8_0.json \
        --output results/v19_flat_control.json

    # cheap decisive pilot: only the 5 D-repaired theorems
    .venv/Scripts/python.exe experiments/v19_flat_control.py \
        results/v19_minif2f_full_Goedel-Prover-V2-8B.Q8_0.json \
        --only-repairs --output results/v19_flat_control_repairs.json

    # no model calls: print the per-theorem budgets
    .venv/Scripts/python.exe experiments/v19_flat_control.py \
        results/v19_minif2f_full_Goedel-Prover-V2-8B.Q8_0.json --dry-run
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    # Allow ``python experiments/v19_flat_control.py`` from the repo root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ach.inference.dpsk import DpskProverEngine
from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from ach.proving.harness import PROMPT_PREFIX
from ach.proving.syntax import clean_completion
from experiments.benchmarks.minif2f import DEFAULT_CACHE, MiniF2FTask, load_minif2f


def matched_extra(row: dict) -> int:
    """Extra flat samples E is granted on one theorem.

    The prefix is shared: a theorem the gate already proved needs no
    continuation. Otherwise E receives D's own post-prefix sample count,
    which includes failed structural windows as well as successful ones.
    """
    prefix = int(row["direct"]["n_samples"])
    total = int(row["samples"])
    if prefix < 0 or total < prefix:
        raise ValueError(f"invalid sample counts for {row.get('task_id')!r}")
    if row["outcomes"].get("C"):
        return 0
    return total - prefix


def select_rows(rows: Iterable[dict], *, only_repairs: bool) -> list[dict]:
    """Rows in scope. ``only_repairs`` keeps B-failed, D-solved theorems."""
    selected = list(rows)
    if only_repairs:
        selected = [
            r for r in selected
            if not r["outcomes"].get("B") and r["outcomes"].get("D")
        ]
    return selected


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact binomial p for discordant counts (same as the paper)."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def summarize(rows: list[dict], results: list[dict]) -> dict:
    """D vs E on the selected rows, including the discordant pairs."""
    by_id = {r["task_id"]: r for r in rows}
    both = only_d = only_e = neither = 0
    extra_budget = extra_used = extra_tokens = 0
    for control in results:
        row = by_id[control["task_id"]]
        d = bool(row["outcomes"].get("D"))
        e = bool(control["solved"])
        extra_budget += control["extra_budget"]
        extra_used += control["extra_used"]
        extra_tokens += control["tokens"]
        if d and e:
            both += 1
        elif d:
            only_d += 1
        elif e:
            only_e += 1
        else:
            neither += 1
    return {
        "n": len(results),
        "D": only_d + both,
        "E": only_e + both,
        "both": both,
        "only_D": only_d,
        "only_E": only_e,
        "neither": neither,
        "D_repairs_over_E": sum(
            1 for c in results
            if by_id[c["task_id"]]["outcomes"].get("D") and not c["solved"]
        ),
        "E_repairs_over_D": sum(
            1 for c in results
            if c["solved"] and not by_id[c["task_id"]]["outcomes"].get("D")
        ),
        "mcnemar_p": mcnemar_exact(only_d, only_e),
        "extra_budget": extra_budget,
        "extra_used": extra_used,
        "extra_tokens": extra_tokens,
    }


@contextmanager
def live_backends(args):
    """Construct the frozen model and the Lean REPL; close the REPL on exit."""
    engine = DpskProverEngine(
        args.model,
        args.base_url,
        timeout=args.timeout,
        num_predict=args.num_predict,
        num_ctx=args.num_ctx,
        connection_retries=args.connection_retries,
    )
    repl_dir, env_dir = default_repl_paths()
    verifier = LeanReplVerifier(
        repl_dir, env_dir,
        startup_timeout=args.startup_timeout,
        check_timeout=args.check_timeout,
    )
    try:
        yield engine, verifier
    finally:
        verifier.close()


def _compact(text: str) -> str:
    """Whitespace-insensitive comparison form (checkpoints log a snippet)."""
    return " ".join(text.split())


def run_control(
    rows: list[dict],
    tasks: list[MiniF2FTask],
    args,
    *,
    backends: Callable[[Any], Any] | None = None,
) -> list[dict]:
    """Run arm E on the selected rows; inject ``backends`` for tests."""
    by_id = {task.task_id: task for task in tasks}
    missing = [r["task_id"] for r in rows if r["task_id"] not in by_id]
    if missing:
        raise ValueError(f"source rows missing from the dataset: {missing[:3]}")

    context = backends(args) if backends is not None else live_backends(args)
    results: list[dict] = []
    with context as (engine, verifier):
        pending_contexts: dict[str, int] = {}
        for row in rows:
            if not row["outcomes"].get("C") and matched_extra(row):
                preamble = by_id[row["task_id"]].context
                pending_contexts[preamble] = pending_contexts.get(preamble, 0) + 1
        # The REPL rebuilds a full-Mathlib environment per load, so batch by
        # shared preamble exactly as v19 does instead of reloading per theorem.
        loaded: set[str] = set()
        for index, row in enumerate(rows, 1):
            task = by_id[row["task_id"]]
            # Checkpoints log a truncated display snippet, so compare the
            # normalized snippet as a prefix rather than demanding equality.
            snippet = _compact(row.get("statement", ""))
            if snippet and not _compact(task.statement).startswith(snippet):
                raise ValueError(f"statement drift for {row['task_id']}")
            extra = matched_extra(row)
            verified = bool(row["outcomes"].get("C"))
            used = 0
            tokens = 0
            started = time.time()
            if not verified and extra:
                if task.context not in loaded:
                    print(
                        f"loading context for {pending_contexts[task.context]} theorems",
                        flush=True,
                    )
                    verifier.load_context(task.context)
                    loaded.add(task.context)
                prompt = PROMPT_PREFIX + task.context + task.statement
                for _ in range(extra):
                    result = engine.infer(prompt)
                    used += 1
                    tokens += result.stats.total_tokens
                    if verifier.check(
                        task.statement + clean_completion(result.text)
                    ).verified:
                        verified = True
                        break
            control = {
                "task_id": row["task_id"],
                "theorem_name": row.get("theorem_name", task.theorem_name),
                "prefix_solved": bool(row["outcomes"].get("C")),
                "D": bool(row["outcomes"].get("D")),
                "extra_budget": extra,
                "extra_used": used,
                "tokens": tokens,
                "solved": verified,
                "seconds": round(time.time() - started, 3),
            }
            results.append(control)
            print(
                f"[{index}/{len(rows)}] {row['task_id']} "
                f"{'PREFIX' if control['prefix_solved'] else f'{used}/{extra}'} "
                f"{'proved' if verified else 'failed'} "
                f"({control['seconds']}s)",
                flush=True,
            )
    return results


def load_source(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("source checkpoint must be a non-empty JSON list")
    for row in rows:
        for key in ("task_id", "statement", "outcomes", "direct", "samples"):
            if key not in row:
                raise ValueError(f"source row lacks {key!r}")
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="v18/v19 checkpoint to continue")
    parser.add_argument("--output", default="results/v19_flat_control.json")
    parser.add_argument("--dataset", default=DEFAULT_CACHE)
    parser.add_argument(
        "--only-repairs", action="store_true",
        help="restrict to B-failed, D-solved theorems (the decisive set)",
    )
    parser.add_argument("--model", default="Goedel-Prover-V2-8B.Q8_0")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--startup-timeout", type=float, default=1800.0,
        help="seconds allowed for one full-Mathlib context load (cold cache is slow)",
    )
    parser.add_argument("--check-timeout", type=float, default=300.0)
    parser.add_argument("--num-predict", type=int, default=4096)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--connection-retries", type=int, default=0)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="print the per-theorem budget plan; no model or REPL calls",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source = Path(args.source)
    rows = select_rows(load_source(source), only_repairs=args.only_repairs)
    if not rows:
        raise SystemExit("no rows selected")

    if args.dry_run:
        total = 0
        for row in rows:
            extra = matched_extra(row)
            total += extra
            print(
                f"{row['task_id']:<64} "
                f"prefix={row['direct']['n_samples']:>2} "
                f"D={row['samples']:>2} extra={extra:>2} "
                f"{'D-solved' if row['outcomes'].get('D') else 'D-failed'}"
            )
        print(f"selected {len(rows)} theorems; extra flat samples {total}")
        return 0

    tasks = load_minif2f(cache_path=args.dataset, download=False)
    started = time.time()
    results = run_control(rows, tasks, args)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": str(source),
        "only_repairs": args.only_repairs,
        "model": args.model,
        "budget_rule": "extra = samples - direct.n_samples; prefix inherited",
        "results": results,
        "summary": summarize(rows, results),
        "seconds": round(time.time() - started, 1),
    }
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    summary = payload["summary"]
    print(
        f"E {summary['E']}/{summary['n']} vs D {summary['D']}/{summary['n']} | "
        f"only D {summary['only_D']}, only E {summary['only_E']} | "
        f"extra {summary['extra_used']}/{summary['extra_budget']} samples | "
        f"p = {summary['mcnemar_p']:.4f} | {payload['seconds']}s | {out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
