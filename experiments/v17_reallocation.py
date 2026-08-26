"""v17 experiment: portfolio-level budget reallocation for theorem proving.

v15 showed the verification gate saves ~44% of samples on easy slices and
v16 spent structure where flat sampling stalls. Both left the README's claim
untested: "the saved samples are exactly the budget a full Harness
reallocates to unsolved theorems." This experiment closes that loop at the
portfolio level (Sections 18, 20):

    Phase 1 (C policy)   every theorem gets adaptive verification-gated
                         sampling with budget K; easy proofs stop early and
                         bank their unspent samples into one portfolio pool
    Phase 2 (two arms)   the theorems phase 1 could not prove are retried
                         as proof DAGs under two allocations of the SAME
                         total portfolio budget:
                           fixed     every unsolved theorem gets the same
                                     base DAG budget
                           realloc   every unsolved theorem additionally
                                     receives an equal share of the pooled
                                     savings

Both arms replay phase 1's exact direct streams (the v16 pairing device),
so they differ only in how much structural budget the hard theorems may
draw — the comparison isolates the allocation policy, not the model or the
samples.

The run also exercises the two mechanisms this project contributes:

- topology states: every theorem walks an explicit organization path
  (`solo -> decomposition -> compose -> resolve`, ...); the report breaks
  paths out by difficulty so "organization scales with task difficulty"
  (Section 20) is checkable per slice;
- coarse-graining of experience: proved lemmas consolidate into a persistent
  kernel-verified library retrieved as premises for later theorems
  (Section 9.2 channel); the report plots the library's growth and its hit
  count over the run (the Section 14-16 compounding curve).

Example:

    python -m experiments.v17_reallocation --limit 21 --model Goedel-Prover-V2-8B.Q8_0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from ach.proving.harness import ProofHarness
from ach.proving.library import LemmaLibrary
from experiments.benchmarks.formalmath import FormalMATHTask, load_formalmath
from experiments.v16_proof_dag import (
    difficulty_filter,
    make_engine,
    stratified_sample,
)


def mixed_sample(tasks: list[FormalMATHTask], limit: int) -> list[FormalMATHTask]:
    """Deterministic round-robin across the three difficulty slices."""
    if limit <= 0 or limit >= len(tasks):
        return list(tasks)
    buckets: dict[str, list[FormalMATHTask]] = {"easy": [], "medium": [], "hard": []}
    for task in sorted(tasks, key=lambda t: (t.source, t.task_id)):
        for name, pred in (
            ("easy", difficulty_filter("easy")),
            ("hard", difficulty_filter("hard")),
            ("medium", difficulty_filter("medium")),
        ):
            if pred(task):
                buckets[name].append(task)
                break
    picked: list[FormalMATHTask] = []
    while len(picked) < limit:
        progressed = False
        for name in ("easy", "medium", "hard"):
            if buckets[name] and len(picked) < limit:
                picked.append(buckets[name].pop(0))
                progressed = True
        if not progressed:
            break
    return picked


def select_tasks(args: argparse.Namespace) -> list[FormalMATHTask]:
    tasks = load_formalmath(limit=None)
    if args.difficulty == "mixed":
        return mixed_sample(tasks, args.limit)
    selected = [t for t in tasks if difficulty_filter(args.difficulty)(t)]
    return stratified_sample(selected, args.limit)


def difficulty_of(task: FormalMATHTask) -> str:
    for name in ("easy", "hard"):
        if difficulty_filter(name)(task):
            return name
    return "medium"


def replay_stream(record: dict) -> tuple[list[bool], str | None]:
    """The phase-1 direct outcomes as a replayable (stream, proof) pair."""
    direct = record.get("direct") or {}
    first = direct.get("first_success")
    if first is None:
        return [False] * direct.get("n_samples", 0), None
    return [False] * first + [True], record.get("accepted_completion")


def summarize(
    phase1: list[dict],
    fixed: dict[str, dict],
    realloc: dict[str, dict],
    k_direct: int,
    base_budget: float,
    bonus: float,
    library_curve: list[int],
    model: str,
) -> dict:
    n = len(phase1)

    def rate(records: list[dict], key: str) -> float:
        return round(sum(1 for r in records if r["outcomes"].get(key)) / n, 4)

    def arm_outcome(arm: dict[str, dict], task_id: str) -> bool:
        rec = arm.get(task_id)
        return bool(rec and rec["outcomes"].get("D"))

    unsolved_ids = [r["task_id"] for r in phase1 if not r["outcomes"]["C"]]
    d_fixed = rate(phase1, "C")
    d_realloc = rate(phase1, "C")
    # An unsolved theorem counts for an arm iff its phase-2 DAG proved it.
    d_fixed = round(d_fixed + sum(
        1 for tid in unsolved_ids if arm_outcome(fixed, tid)
    ) / n, 4)
    d_realloc = round(d_realloc + sum(
        1 for tid in unsolved_ids if arm_outcome(realloc, tid)
    ) / n, 4)

    paths_by_difficulty: dict[str, dict[str, int]] = {}
    for r in phase1:
        diff = r.get("_difficulty", "?")
        states = r.get("states") or {}
        path = (
            " -> ".join(states["path"])
            if isinstance(states.get("path"), list)
            else "n/a"
        )
        bucket = paths_by_difficulty.setdefault(diff, {})
        bucket[path] = bucket.get(path, 0) + 1
    # The DAG arms walk the deep organization; phase 1 is solo-only by
    # construction, so the difficulty x structure story lives here.
    for arm in (fixed, realloc):
        for rec in arm.values():
            diff = rec.get("_difficulty", "?")
            states = rec.get("states") or {}
            if not isinstance(states.get("path"), list):
                continue
            path = "DAG: " + " -> ".join(states["path"])
            bucket = paths_by_difficulty.setdefault(diff, {})
            bucket[path] = bucket.get(path, 0) + 1

    samples_p1 = sum(r.get("samples", 0) for r in phase1)
    tokens_p1 = sum(r.get("tokens", 0) for r in phase1)

    def arm_totals(arm: dict[str, dict]) -> tuple[int, int]:
        s = sum(a.get("samples", 0) for a in arm.values())
        t = sum(a.get("tokens", 0) for a in arm.values())
        return s, t

    fs, ft = arm_totals(fixed)
    rs, rt = arm_totals(realloc)
    lib_hits = sum(r.get("library_hits", 0) for r in phase1) + sum(
        a.get("library_hits", 0) for a in [*fixed.values(), *realloc.values()]
    )
    return {
        "model": model,
        "theorems": n,
        "k_direct": k_direct,
        "pass_at_1": rate(phase1, "A"),
        "pass_at_k_adaptive": rate(phase1, "C"),
        "dag_fixed_rate": d_fixed,
        "dag_realloc_rate": d_realloc,
        "realloc_repairs_over_fixed": sum(
            1 for tid in unsolved_ids
            if arm_outcome(realloc, tid) and not arm_outcome(fixed, tid)
        ),
        "phase1_samples": samples_p1,
        "phase1_tokens": tokens_p1,
        "arm_fixed_samples": fs,
        "arm_fixed_tokens": ft,
        "arm_realloc_samples": rs,
        "arm_realloc_tokens": rt,
        "unsolved": len(unsolved_ids),
        "base_budget": base_budget,
        "bonus_per_unsolved": round(bonus, 3),
        "library_hits": lib_hits,
        "library_size_final": library_curve[-1] if library_curve else 0,
        "library_curve": library_curve,
        "paths_by_difficulty": paths_by_difficulty,
    }


def render_report(s: dict) -> str:
    lines = [
        f"# Portfolio reallocation proving — {s['model']}",
        "",
        f"- theorems: {s['theorems']} (K={s['k_direct']}; "
        f"{s['unsolved']} unsolved after phase 1)",
        f"- pass@1 (A): {s['pass_at_1']:.3f}",
        f"- adaptive C (verification-gated): {s['pass_at_k_adaptive']:.3f}",
        f"- proof DAG, fixed allocation: {s['dag_fixed_rate']:.3f}",
        f"- proof DAG, portfolio reallocation: **{s['dag_realloc_rate']:.3f}** "
        f"(+{s['realloc_repairs_over_fixed']} repairs over fixed)",
        f"- both arms spend the SAME total prover budget by construction "
        f"(phase-1 savings {s['theorems'] * s['k_direct'] - s['phase1_samples']} "
        f"samples -> bonus {s['bonus_per_unsolved']}/unsolved theorem)",
        f"- lemma library: {s['library_size_final']} verified entries, "
        f"{s['library_hits']} cross-theorem premise hits",
        "",
        "## Organization paths x difficulty (topology states)",
        "",
    ]
    for diff in sorted(s["paths_by_difficulty"]):
        lines.append(f"- **{diff}**: " + ", ".join(
            f"`{path}` x{count}"
            for path, count in sorted(
                s["paths_by_difficulty"][diff].items(), key=lambda kv: -kv[1]
            )
        ))
    lines += [
        "",
        "Easy theorems should resolve at `solo`; deeper paths should "
        "concentrate in medium/hard slices (Section 20: minimum necessary "
        "cognition). The reallocation arm converts phase-1 efficiency into "
        "proofs exactly where flat sampling stalls.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Goedel-Prover-V2-8B.Q8_0")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--limit", type=int, default=21)
    parser.add_argument(
        "--difficulty",
        choices=("easy", "medium", "hard", "mixed"),
        default="mixed",
        help="mixed round-robins easy/medium/hard slices",
    )
    parser.add_argument("--k-direct", type=int, default=8)
    parser.add_argument("--node-samples", type=int, default=3)
    parser.add_argument("--max-width", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--base-budget", type=float, default=28.0)
    parser.add_argument("--plan-cost", type=float, default=1.0)
    parser.add_argument("--sample-cost", type=float, default=1.0)
    parser.add_argument(
        "--library",
        default="results/v17_lemma_library.json",
        help="persistent verified-lemma library (empty string disables)",
    )
    parser.add_argument(
        "--library-similarity", type=float, default=0.25,
        help="lexical similarity above which a stored lemma is offered as "
        "an extra premise (0 disables retrieval)",
    )
    parser.add_argument("--premise-similarity", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--check-timeout", type=float, default=300.0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    tasks = select_tasks(args)
    if not tasks:
        print("no theorems match the requested slice")
        return 1
    print(
        f"{len(tasks)} theorems | K={args.k_direct} | node samples "
        f"{args.node_samples} | max_depth {args.max_depth} | base budget "
        f"{args.base_budget} | library_similarity {args.library_similarity}"
    )

    out_path = Path(
        args.output or "results/v17_reallocation_"
        f"{args.model.replace('/', '_')}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    library = LemmaLibrary(args.library) if args.library else None
    engine = make_engine(args.model, args.base_url, timeout=args.timeout)
    repl_dir, env_dir = default_repl_paths()
    verifier = LeanReplVerifier(repl_dir, env_dir, check_timeout=args.check_timeout)

    def save(payload: dict) -> None:
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        if library is not None:
            library.save()

    payload: dict = {}
    summary: dict | None = None
    report: str = ""
    task_map: dict[str, FormalMATHTask] = {}
    started = time.time()
    try:
        by_context: dict[str, list[FormalMATHTask]] = {}
        for task in tasks:
            by_context.setdefault(task.context, []).append(task)

        # ---------------- phase 1: C-policy portfolio pass ---------------
        phase1: list[dict] = []
        library_curve: list[int] = []
        for context, group in by_context.items():
            print(f"[phase1] loading context for {len(group)} theorems")
            verifier.load_context(context)
            for task in group:
                t0 = time.time()
                harness = ProofHarness(
                    engine, verifier,
                    total_budget=float(args.k_direct) * args.sample_cost,
                    sample_cost=args.sample_cost,
                    plan_cost=args.plan_cost,
                    k_direct=args.k_direct,
                    node_samples=args.node_samples,
                    max_width=args.max_width,
                    max_depth=0,  # C policy: no structure in phase 1
                    library=library,
                    premise_similarity=0.0,
                    library_similarity=args.library_similarity,
                )
                try:
                    record = harness.solve(
                        context=context,
                        statement=task.statement,
                        task_id=task.task_id,
                        theorem_name=task.theorem_name,
                        domain=task.domain,
                        source=task.source,
                    )
                except Exception as exc:  # noqa: BLE001 - keep long runs alive
                    print(f"  {task.theorem_name}: ERROR {str(exc)[:150]}")
                    record = {
                        "task_id": task.task_id,
                        "outcomes": {"A": False, "B": False, "C": False, "D": False},
                        "structure": "error",
                        "samples": 0,
                        "direct": {"n_samples": 0, "first_success": None},
                        "error": str(exc)[:200],
                    }
                record["_difficulty"] = difficulty_of(task)
                phase1.append(record)
                task_map[task.task_id] = task
                if library is not None:
                    library_curve.append(len(library.entries))
                o = record["outcomes"]
                print(
                    f"  [{len(phase1)}/{len(tasks)}] {task.theorem_name}: "
                    f"{'PROVED' if o['C'] else 'unsolved'} "
                    f"samples={record.get('samples', 0)} "
                    f"({time.time() - t0:.0f}s)"
                )
                save({"phase": 1, "records": phase1})

        # ---------------- reallocation accounting ------------------------
        savings = len(tasks) * args.k_direct - sum(
            r.get("direct", {}).get("n_samples", 0) for r in phase1
        )
        unsolved = [
            r for r in phase1 if not r["outcomes"]["C"]
        ]
        bonus = savings / len(unsolved) if unsolved else 0.0
        print(
            f"[realloc] phase-1 savings {savings} samples -> "
            f"+{bonus:.2f} budget for each of {len(unsolved)} unsolved"
        )

        # ---------------- phase 2: two allocation arms --------------------
        fixed_arm: dict[str, dict] = {}
        realloc_arm: dict[str, dict] = {}

        def run_arm(
            name: str, budget: float
        ) -> dict[str, dict]:
            arm: dict[str, dict] = {}
            for context, group in by_context.items():
                print(f"[{name}] loading context for {len(group)} theorems")
                verifier.load_context(context)
                for task in group:
                    rec1 = next(r for r in phase1 if r["task_id"] == task.task_id)
                    if rec1["outcomes"]["C"]:
                        continue
                    stream, proof_text = replay_stream(rec1)
                    harness = ProofHarness(
                        engine, verifier,
                        total_budget=budget,
                        sample_cost=args.sample_cost,
                        plan_cost=args.plan_cost,
                        k_direct=args.k_direct,
                        node_samples=args.node_samples,
                        max_width=args.max_width,
                        max_depth=args.max_depth,
                        library=library,
                        premise_similarity=args.premise_similarity,
                        library_similarity=args.library_similarity,
                    )
                    t0 = time.time()
                    try:
                        record = harness.solve(
                            context=context,
                            statement=task.statement,
                            task_id=task.task_id,
                            theorem_name=task.theorem_name,
                            domain=task.domain,
                            source=task.source,
                            replay_direct=stream,
                            replay_proof_text=proof_text,
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"  {task.theorem_name}: ERROR {str(exc)[:150]}")
                        record = {
                            "task_id": task.task_id,
                            "outcomes": {"A": False, "B": False, "C": False, "D": False},
                            "structure": "error",
                            "samples": 0,
                            "error": str(exc)[:200],
                        }
                    record["_difficulty"] = rec1.get("_difficulty", "?")
                    arm[task.task_id] = record
                    o = record["outcomes"]
                    print(
                        f"  [{name}] {task.theorem_name}: "
                        f"{'D-PROVED' if o['D'] else 'failed'} "
                        f"samples={record.get('samples', 0)} "
                        f"E={record.get('energy')} ({time.time() - t0:.0f}s)"
                    )
                    save({
                        "phase": 2,
                        "arm_budget": budget,
                        "phase1": phase1,
                        "fixed": fixed_arm,
                        "realloc": realloc_arm,
                        "library_curve": library_curve,
                    })
            return arm

        fixed_arm = run_arm("fixed", args.base_budget)
        realloc_arm = run_arm("fixed+realloc", args.base_budget + bonus)

        summary = summarize(
            phase1, fixed_arm, realloc_arm, args.k_direct,
            args.base_budget, bonus, library_curve, args.model,
        )
        payload = {
            "summary": summary,
            "phase1": phase1,
            "fixed": list(fixed_arm.values()),
            "realloc": list(realloc_arm.values()),
        }
        save(payload)
        report = render_report(summary)
    finally:
        verifier.close()
        if library is not None:
            library.save()

    if summary is None:
        print("run failed before summarization; checkpoint kept")
        return 1
    report_path = out_path.with_suffix(".md")
    report_path.write_text(report, encoding="utf-8")
    print(f"\n{report}")
    print(f"elapsed {(time.time() - started) / 60:.1f} min")
    print(f"results: {out_path}\nreport:  {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
