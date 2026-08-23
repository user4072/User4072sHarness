"""Baseline D for FormalMATH: cross-theorem budget reallocation.

The v15 experiment records, for every theorem, a *shared stream* of up to
K samples with a Lean-kernel verdict per sample. Because every allocation
policy that decides to draw sample ``j`` of a theorem based only on the
verdicts seen so far is a function of that recorded stream, we can
evaluate allocation policies exactly, post-hoc, without regenerating
anything.

Policies compared at the same total sample budget:

  fixed     — best-of-k: every theorem gets budget // N samples
              (the remainder is handed to the first theorems). This is
              what a static harness does: uniform compute per problem.
  adaptive  — round-robin escalation (the topology scheduling idea):
              round 1 gives one sample to every theorem; verified
              theorems retire and their unused budget flows into further
              rounds for the still-unsolved ones. Escalation stops when
              the global budget is exhausted.

The adaptive policy is a strict generalization of fixed-K (with budget
N*K, round-robin reproduces every sample of B), so it can only be >= B.
The interesting question is the iso-compute regime: at budget < N*K the
samples saved on easy theorems buy extra attempts on hard ones.

The per-theorem escalation chain is recorded as a topology-style path:
``solo -> esc2 -> esc3 -> proved`` / ``... -> exhausted`` — in formal
math the Lean kernel *is* the critic, so the state transitions are
verification-gated rather than uncertainty-gated.

Example:

    python -m experiments.formalmath_allocation \
        results/v15_formalmath_easy10.json --budget-k 8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load_records(path: Path) -> list[dict]:
    records = json.loads(path.read_text(encoding="utf-8"))
    # Error rows carry no sample stream and cannot participate.
    return [r for r in records if not r.get("error") and r.get("samples")]


def pass_at_k(records: list[dict], k: int) -> float:
    if not records:
        return 0.0
    solved = sum(
        1 for r in records if any(s["verified"] for s in r["samples"][:k])
    )
    return solved / len(records)


def fixed_allocation(records: list[dict], budget: int) -> tuple[set, int]:
    """Uniform split of ``budget`` samples across theorems.

    Returns ``(solved task_ids, samples spent)``.
    """
    n = len(records)
    if n == 0:
        return set(), 0
    base, extra = divmod(max(0, budget), n)
    solved: set = set()
    spent = 0
    for index, record in enumerate(records):
        allow = base + (1 if index < extra else 0)
        drawn = record["samples"][:allow]
        spent += len(drawn)
        if any(s["verified"] for s in drawn):
            solved.add(record["task_id"])
    return solved, spent


def adaptive_allocation(records: list[dict], budget: int) -> tuple[set, int, dict]:
    """Round-robin escalation under a global sample budget.

    Returns ``(solved task_ids, samples spent, per-theorem path)``.
    """
    streams = {r["task_id"]: [bool(s["verified"]) for s in r["samples"]]
               for r in records}
    order = [r["task_id"] for r in records]
    drawn = {tid: 0 for tid in order}
    solved: set = set()
    spent = 0
    while spent < budget:
        pending = [
            tid for tid in order
            if tid not in solved and drawn[tid] < len(streams[tid])
        ]
        if not pending:
            break
        for tid in pending:
            if spent >= budget:
                break
            if streams[tid][drawn[tid]]:
                solved.add(tid)
            drawn[tid] += 1
            spent += 1
    paths = {}
    for tid in order:
        depth = drawn[tid]
        if depth == 0:
            paths[tid] = "skipped"
            continue
        steps = ["solo"] + [f"esc{i}" for i in range(2, depth + 1)]
        terminal = "proved" if tid in solved else "exhausted"
        paths[tid] = " -> ".join(steps + [terminal])
    return solved, spent, paths


def analyze(records: list[dict], budget_k: int) -> dict:
    """Iso-compute comparison of fixed vs adaptive allocation."""
    n = len(records)
    rows = []
    # Budgets at half-sample resolution across the full envelope.
    budgets = sorted({max(1, round(multiplier * n / 2))
                      for multiplier in range(2, 2 * budget_k + 1)})
    for budget in budgets:
        fixed_solved, fixed_spent = fixed_allocation(records, budget)
        adaptive_solved, adaptive_spent, _ = adaptive_allocation(records, budget)
        rows.append({
            "budget": budget,
            "budget_per_theorem": round(budget / n, 2) if n else 0.0,
            "fixed_rate": round(len(fixed_solved) / n, 4) if n else 0.0,
            "adaptive_rate": round(len(adaptive_solved) / n, 4) if n else 0.0,
            "delta": round((len(adaptive_solved) - len(fixed_solved)) / n, 4)
            if n else 0.0,
            "adaptive_spent": adaptive_spent,
        })
    full_solved, full_spent, full_paths = adaptive_allocation(records, n * budget_k)
    return {
        "theorems": n,
        "budget_k": budget_k,
        "pass_at_1": round(pass_at_k(records, 1), 4),
        "pass_at_k_fixed": round(pass_at_k(records, budget_k), 4),
        "samples_at_full_budget": full_spent,
        "iso_compute": rows,
        "paths_at_full_budget": full_paths,
    }


def render_report(result: dict, source: str) -> str:
    lines = [
        f"# FormalMATH budget reallocation (baseline D) — {source}",
        "",
        f"- theorems: {result['theorems']} (per-theorem envelope K="
        f"{result['budget_k']})",
        f"- pass@1: {result['pass_at_1']:.3f}   pass@K: "
        f"{result['pass_at_k_fixed']:.3f}",
        "",
        "Iso-compute comparison: fixed splits the budget uniformly "
        "(best-of-k); adaptive escalates round-robin and reinvests the "
        "samples easy theorems did not need into the unsolved ones.",
        "",
        "| budget (samples) | per theorem | fixed | adaptive | delta |",
        "|---|---|---|---|---|",
    ]
    for row in result["iso_compute"]:
        lines.append(
            f"| {row['budget']} | {row['budget_per_theorem']:.1f} "
            f"| {row['fixed_rate']:.3f} | {row['adaptive_rate']:.3f} "
            f"| {row['delta']:+.3f} |"
        )
    lines += [
        "",
        "Paths use the verification-gated topology: `solo -> esc2 -> ... "
        "-> proved/exhausted` (the Lean kernel is the critic).",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="v15 results JSON")
    parser.add_argument("--budget-k", type=int, default=8)
    parser.add_argument(
        "--output", default=None,
        help="output JSON (default: <checkpoint stem>_allocation.json)",
    )
    args = parser.parse_args()

    source = Path(args.checkpoint)
    records = load_records(source)
    if not records:
        print(f"no usable records in {source}")
        return 1
    result = analyze(records, args.budget_k)
    out_path = Path(args.output or str(source.with_name(
        source.stem + "_allocation.json")))
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    report = render_report(result, source.name)
    report_path = out_path.with_suffix(".md")
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"results: {out_path}\nreport:  {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
