"""experiment: the three vision-gap mechanisms on miniF2F.

On top of the v19 machinery (skill reuse + error feedback) this run wires the
three bridges from ``HARNESS_SPEC.md`` that v19 left out:

    #1 Section 9.2 similarity channels
                              proved nodes and library entries may be
                              offered as extra premises to similar open
                              goals (``--premise-similarity`` within the
                              DAG, ``--library-similarity`` across
                              theorems). Kernel-checked, never assumed;
                              every within-DAG offer is counted
                              (``premise_offers``) so a null arm can tell a
                              silent channel from a useless one.
    #2 Section 19 energy controller
                              the allocator estimates per-sample success
                              from a Beta prior updated by every kernel
                              verdict (run counts persist across theorems)
                              and refuses any structural purchase whose
                              marginal energy is not negative
                              (``--energy-allocator``). The direct phase
                              (arms A/B/C) is observed, never gated.
    #3 informed depth-2 decomposition
                              ``--max-depth 2`` (the v20 default): failed
                              children may be split once more, with the
                              ancestor chain and proved siblings shown to
                              the planner and children forced strictly
                              smaller than their parent.
                              ``--adaptive-depth`` drops the fixed cap
                              entirely: depth becomes adaptive, bounded only
                              by the strictly-smaller rule, the shared budget,
                              and (with ``--energy-allocator``) energy
                              refusals — chains descend until a trivial
                              (kernel-proved) state stops them.

WARNING: v20 libraries are keyed by alpha-normalized proposition signatures
(``ach.proving.syntax.signature_key`` renames bound variables to ``v0,
v1, ...``). v19 library files use the old raw keys — never point ``--library``
at a v19 file: every lookup would silently miss. The allocator's
cross-theorem estimate (run-level success counts) resumes from the
counters sidecar after a crash; per-node penalties are per-theorem and
are not carried over.

Protocol arms (each vs the frozen v19 baseline at the same K):

    python -m experiments.vision_gaps --limit 100            # all gaps
    python -m experiments.vision_gaps --limit 100 --no-energy-allocator
    python -m experiments.vision_gaps --limit 100 --premise-similarity 0
    python -m experiments.vision_gaps --limit 100 --library ''
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ach.inference.dpsk import DpskProverEngine, reset_counters
from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from ach.inference.llm import OllamaEngine
from ach.io_utils import atomic_write
from ach.proving.allocator import EnergyAllocator
from ach.proving.decomposer import LemmaProposer
from ach.proving.harness import ProofHarness
from ach.proving.library import LemmaLibrary
from experiments.benchmarks.minif2f import (
    MiniF2FTask,
    load_minif2f,
    stratified_sample,
)
from experiments.proof_dag import summarize


def _allocator_stats(alloc_report: object) -> dict[str, object] | None:
    """Aggregate one theorem's allocator report into counter deltas."""
    if not isinstance(alloc_report, dict):
        return None
    decisions = alloc_report.get("decisions") or []
    return {
        "decisions": len(decisions),
        "refused_decompose": sum(
            1
            for d in decisions
            if d["action"] == "prune"
            and (
                "decompose" in d["margins"]
                or "decompose" in d.get("excluded_budget", [])
            )
        ),
        "refused_sample": sum(
            1
            for d in decisions
            if d["action"] == "prune"
            and (
                "sample" in d["margins"]
                or "sample" in d.get("excluded_budget", [])
            )
        ),
        "successes": alloc_report.get("successes", 0),
        "failures": alloc_report.get("failures", 0),
        "p_hat": alloc_report.get("p_hat", None),
    }


def render_report(
    summary: dict,
    model: str,
    counters: dict[str, object],
    elapsed_min: float,
    *,
    premise_similarity: float,
    library_similarity: float,
    energy_allocator: bool,
    max_depth: int | None,
    error_feedback: bool,
    library_on: bool,
) -> str:
    lines = [
        f"# miniF2F (test split) v20 gaps — {model}",
        "",
        f"- theorems: {summary['theorems']} (K={summary['k_direct']} "
        "direct samples)",
        f"- pass@1 (A): {summary['pass_at_1']:.3f}",
        f"- pass@K fixed best-of-K (B): {summary['pass_at_k_fixed']:.3f}",
        f"- pass@K verification-gated (C): {summary['pass_at_k_adaptive']:.3f}",
        f"- proof DAG (D): {summary['pass_at_dag']:.3f} "
        f"({summary['dag_repairs']} repairs over B)",
        f"- decomposed: {summary['decomposed']} theorems "
        f"(avg size {summary['avg_dag_size']}, avg depth "
        f"{summary['avg_dag_depth']})",
        f"- planning calls: {summary['plan_calls']}; lemma merges: "
        f"{summary['merges']}; library hits: {summary['library_hits']}",
        f"- avg samples/theorem: direct {summary['avg_samples_direct']} vs "
        f"total {summary['avg_samples_total']} "
        f"(overhead vs fixed {summary['sample_overhead_vs_fixed']:+.2f})",
        f"- avg tokens/theorem (D): {summary['avg_tokens_total']:.0f}",
        f"- avg energy E=C+U+R+S: {summary['avg_energy']}",
        f"- depth cap: "
        f"{'ADAPTIVE (none)' if max_depth is None else max_depth} "
        "(gap #3 informed splits "
        "with strictly-smaller children)",
        f"- deepest node reached: {counters.get('max_depth_reached', 0)}",
        f"- mechanisms: skill reuse "
        f"{'ON' if library_on else 'OFF (ablation)'}; error feedback "
        f"{'ON' if error_feedback else 'OFF (ablation)'}",
        f"- elapsed: {elapsed_min:.1f} min",
        "",
        "gap mechanisms:",
        f"- #1 premise channel: threshold {premise_similarity} "
        f"({counters.get('premise_offers', 0)} within-DAG offers)",
        f"- #1 library channel: threshold {library_similarity} "
        f"({counters.get('library_hits', 0)} cross-theorem hits)",
        f"- #2 energy allocator: "
        f"{'ON' if energy_allocator else 'OFF (fixed policy)'}",
    ]
    if energy_allocator:
        lines += [
            f"  - allocator decisions: {counters.get('allocator_decisions', 0)}"
            f" (decompose refusals {counters.get('allocator_refused_decompose', 0)},"
            f" sample refusals {counters.get('allocator_refused_sample', 0)})",
            f"  - run-level estimate: {counters.get('allocator_successes', 0)} "
            f"verified / {counters.get('allocator_failures', 0)} rejected "
            f"-> final p-hat {counters.get('allocator_p_hat', None)}",
        ]
    lines += [
        "",
        "dpskcot protocol telemetry (splice vs official whole-block):",
        f"- completion calls: {counters.get('prove_calls', 0)}; "
        f"parseable code block: {counters.get('block_found', 0)}; "
        f"statement header reproduced: "
        f"{counters.get('header_found', 0)}; replies with extra "
        f"declarations: {counters.get('multi_decl', 0)}",
        "",
    ]
    if summary.get("common_paths"):
        paths = ", ".join(
            f"`{path}` x{count}" for path, count in summary["common_paths"]
        )
        lines.append(f"- walked organization paths: {paths}")
        lines.append("")
    lines.append(
        "D replays B's exact direct stream before adding structure, so it\n"
        "cannot regress on outcomes; every gap mechanism is charged and\n"
        "counted (premise offers, library hits, allocator refusals), so a\n"
        "null arm is attributable rather than ambiguous."
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Goedel-Prover-V2-8B.Q8_0")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument(
        "--limit", type=int, default=0,
        help="max theorems to run; 0 means the whole 244-problem split",
    )
    parser.add_argument(
        "--stratify", action="store_true",
        help="round-robin across problem families (pilot protocol; the "
        "full run uses the fixed dataset order so cross-theorem learning "
        "follows deployment order)",
    )
    parser.add_argument("--k-direct", type=int, default=8)
    parser.add_argument("--node-samples", type=int, default=4)
    parser.add_argument("--max-width", type=int, default=4)
    parser.add_argument(
        "--max-depth", type=int, default=2,
        help="gap #3: 2 allows one informed replan of a failed child "
        "(v19 ran at 1)",
    )
    parser.add_argument(
        "--adaptive-depth", dest="adaptive_depth",
        action=argparse.BooleanOptionalAction, default=False,
        help="gap #3: drop the fixed depth cap entirely — depth becomes "
        "adaptive, bounded only by strictly-smaller children, the budget, "
        "and (with --energy-allocator) energy refusals. Without the "
        "allocator this arm is the greedy ablation.",
    )
    parser.add_argument("--budget", type=float, default=24.0)
    parser.add_argument(
        "--premise-similarity", type=float, default=0.0,
        help="gap #1 within-DAG channel: Jaccard threshold over "
        "alpha-normalized proposition keys above which a proved sibling's "
        "block is offered as an extra premise (0 disables)",
    )
    parser.add_argument(
        "--library-similarity", type=float, default=0.0,
        help="gap #1 cross-theorem channel: same threshold for library "
        "entries offered to open goals (0 disables)",
    )
    parser.add_argument(
        "--energy-allocator", dest="energy_allocator",
        action=argparse.BooleanOptionalAction, default=False,
        help="gap #2: gate every structural purchase on negative marginal "
        "energy (Section 19 as the controller); off reproduces the fixed "
        "v19 policy",
    )
    parser.add_argument(
        "--library",
        default="results/v20_lemma_library.json",
        help="persistent verified-lemma library; MUST be a v20 file "
        "(alpha-normalized keys) — never a v19 library. Empty string "
        "disables reuse.",
    )
    parser.add_argument(
        "--no-library", action="store_true",
        help="disable the lemma library (same as --library '')",
    )
    parser.add_argument(
        "--error-feedback", dest="error_feedback",
        action=argparse.BooleanOptionalAction, default=True,
        help="verifier-error digest in node prompts from the 2nd sample on",
    )
    parser.add_argument(
        "--num-predict", type=int, default=4096,
        help="output token cap per chat sample",
    )
    parser.add_argument(
        "--num-ctx", type=int, default=8192,
        help="context window for prompt + plan + proof",
    )
    parser.add_argument(
        "--planner-predict", type=int, default=4096,
        help="raw-completion token cap for the lemma planner",
    )
    parser.add_argument(
        "--planner-tries", type=int, default=3,
        help="planner draws per stalled theorem; every draw is charged",
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--check-timeout", type=float, default=300.0)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--resume-from", default=None,
        help="seed the checkpoint from another results file",
    )
    args = parser.parse_args()

    tasks = load_minif2f(limit=None)
    if args.stratify:
        selected = stratified_sample(tasks, args.limit)
    elif args.limit > 0:
        selected = tasks[: args.limit]
    else:
        selected = list(tasks)
    if not selected:
        print("no miniF2F tasks selected")
        return 1
    if args.no_library:
        args.library = ""
    harness_depth = None if args.adaptive_depth else args.max_depth
    if args.adaptive_depth and not args.energy_allocator:
        print(
            "WARNING: --adaptive-depth without --energy-allocator runs the "
            "greedy ablation — depth is bounded only by strictly-smaller "
            "children and the budget, not by energy."
        )
    print(
        f"{len(selected)} miniF2F theorems | K={args.k_direct} | node "
        f"samples {args.node_samples} | max_width {args.max_width} | "
        f"max_depth "
        f"{'ADAPTIVE' if harness_depth is None else harness_depth} | "
        f"budget {args.budget} | "
        f"model={args.model} | num_predict {args.num_predict} | "
        f"num_ctx {args.num_ctx} | premise thr {args.premise_similarity} | "
        f"library thr {args.library_similarity} | allocator "
        f"{'ON' if args.energy_allocator else 'OFF'} | skill reuse "
        f"{'ON' if args.library else 'OFF'} | feedback "
        f"{'ON' if args.error_feedback else 'OFF'}"
    )

    out_path = Path(
        args.output
        or f"results/v20_minif2f_gaps_{args.model.replace('/', '_')}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if args.resume_from and Path(args.resume_from).exists():
        seeded = json.loads(Path(args.resume_from).read_text("utf-8"))
        done = {r["task_id"]: r for r in seeded}
        print(f"seeding from {args.resume_from}: {len(done)} theorems")
    if out_path.exists():
        done.update(
            {r["task_id"]: r for r in json.loads(out_path.read_text("utf-8"))}
        )
        print(f"resuming: {len(done)} theorems already in {out_path}")

    library = LemmaLibrary(args.library) if args.library else None
    engine = DpskProverEngine(
        args.model,
        args.base_url,
        timeout=args.timeout,
        num_predict=args.num_predict,
        num_ctx=args.num_ctx,
    )
    repl_dir, env_dir = default_repl_paths()
    verifier = LeanReplVerifier(repl_dir, env_dir, check_timeout=args.check_timeout)
    # One allocator for the whole run: run-level counts persist across
    # theorems (the estimate self-organizes over the task distribution).
    allocator = (
        EnergyAllocator(value=args.budget) if args.energy_allocator else None
    )

    def make_harness() -> ProofHarness:
        planner_engine = OllamaEngine(
            model=args.model,
            base_url=args.base_url,
            response_format=None,
            num_predict=args.planner_predict,
            timeout=args.timeout,
            extra_payload={"template": "{{ .Prompt }}", "keep_alive": "60m"},
            temperature=1.0,
            top_p=0.95,
            # no stop list: the parser drops sorry bodies, and stopping at
            # 'sorry' truncated degenerate planner draws to nothing
            stop=None,
        )
        return ProofHarness(
            engine,
            verifier,
            total_budget=args.budget,
            k_direct=args.k_direct,
            node_samples=args.node_samples,
            max_width=args.max_width,
            max_depth=harness_depth,
            library=library,
            proposer=LemmaProposer(
                planner_engine, max_width=args.max_width,
                tries=args.planner_tries,
            ),
            premise_similarity=args.premise_similarity,
            library_similarity=args.library_similarity,
            error_feedback=args.error_feedback,
            allocator=allocator,
        )

    def save_checkpoint() -> None:
        # Atomic write (tmp + replace with lock retry): a crash or power cut
        # mid-write must never truncate a checkpoint the next run resumes
        # from. A lock that outlives the retry window raises on purpose.
        atomic_write(
            out_path,
            json.dumps(list(done.values()), ensure_ascii=False, indent=1),
        )

    counters: dict[str, object] = {}
    counters_path = out_path.with_name(out_path.stem + ".counters.json")
    if counters_path.exists():
        # Resume the telemetry too: engine counters are engine-internal, so
        # a crashed run's numbers survive only through this sidecar.
        counters = json.loads(counters_path.read_text(encoding="utf-8"))
        print(f"resuming telemetry: {len(counters)} counters from "
              f"{counters_path}")
    growth = counters.get("library_growth") or {}
    if library is not None and isinstance(growth, list):
        growth = {entry["task_id"]: entry for entry in growth}
    if allocator is not None and counters.get("allocator_successes"):
        # Resume the cross-theorem estimate: the sidecar snapshots the
        # allocator's run-level counts after every theorem, so a restarted
        # run continues the self-organization instead of re-learning p-hat
        # from zero. Per-node penalties are per-theorem by design and are
        # not carried over.
        allocator.successes = int(counters["allocator_successes"])
        allocator.failures = int(counters["allocator_failures"])

    def update_telemetry(record: dict) -> None:
        if library is not None:
            growth[record["task_id"]] = {
                "task_id": record["task_id"],
                "size": len(library.entries),
                "skill_reuses": record.get("skill_reuses", 0),
                "feedback_uses": record.get("feedback_uses", 0),
            }
            counters["library_size"] = len(library.entries)
        counters["skill_reuses"] = (
            counters.get("skill_reuses", 0) + record.get("skill_reuses", 0)
        )
        counters["feedback_uses"] = (
            counters.get("feedback_uses", 0) + record.get("feedback_uses", 0)
        )
        counters["premise_offers"] = (
            counters.get("premise_offers", 0) + record.get("premise_offers", 0)
        )
        counters["library_hits"] = (
            counters.get("library_hits", 0) + record.get("library_hits", 0)
        )
        dag = record.get("dag")
        if dag and dag.get("nodes"):
            counters["max_depth_reached"] = max(
                counters.get("max_depth_reached", 0),
                max(n.get("depth", 0) for n in dag["nodes"]),
            )
        counters["library_growth"] = growth
        stats = _allocator_stats(record.get("allocator"))
        if stats is not None:
            counters["allocator_decisions"] = (
                counters.get("allocator_decisions", 0) + stats["decisions"]
            )
            counters["allocator_refused_decompose"] = (
                counters.get("allocator_refused_decompose", 0)
                + stats["refused_decompose"]
            )
            counters["allocator_refused_sample"] = (
                counters.get("allocator_refused_sample", 0)
                + stats["refused_sample"]
            )
            # Run-level snapshots (the allocator persists across theorems,
            # so these are overwritten, not accumulated).
            counters["allocator_successes"] = stats["successes"]
            counters["allocator_failures"] = stats["failures"]
            counters["allocator_p_hat"] = stats["p_hat"]

    started = time.time()
    try:
        by_context: dict[str, list[MiniF2FTask]] = {}
        for task in selected:
            by_context.setdefault(task.context, []).append(task)
        for context, group in by_context.items():
            print(f"loading context for {len(group)} theorems")
            verifier.load_context(context)
            for task in group:
                existing = done.get(task.task_id)
                if existing is not None and not existing.get("error"):
                    print(f"  skip {task.theorem_name} (done)")
                    continue
                t0 = time.time()
                try:
                    harness = make_harness()
                    record = harness.solve(
                        context=context,
                        statement=task.statement,
                        task_id=task.task_id,
                        theorem_name=task.theorem_name,
                        domain=task.category,
                        source=task.category,
                    )
                except Exception as exc:  # noqa: BLE001 - keep long runs alive
                    print(f"  {task.theorem_name}: ERROR {str(exc)[:150]}")
                    record = {
                        "task_id": task.task_id,
                        "theorem_name": task.theorem_name,
                        "domain": task.category,
                        "source": task.category,
                        "outcomes": {"A": False, "B": False, "C": False, "D": False},
                        "structure": "error",
                        "samples": 0,
                        "tokens": 0,
                        "error": str(exc)[:200],
                    }
                done[task.task_id] = record
                fresh = reset_counters(engine)
                for key, value in fresh.items():
                    counters[key] = counters.get(key, 0) + value
                update_telemetry(record)
                try:
                    atomic_write(counters_path, json.dumps(counters))
                except PermissionError as exc:
                    # Telemetry self-heals: the in-memory dict is the source
                    # of truth and the next theorem rewrites the file.
                    print(f"  counters save deferred: {exc}")
                save_checkpoint()
                if library is not None:
                    try:
                        library.save()
                    except PermissionError as exc:
                        print(f"  library save deferred: {exc}")
                outcome = record["outcomes"]
                verdict = (
                    "SKILL"
                    if record.get("skill_hit")
                    else "PROVED"
                    if outcome["D"]
                    else "failed"
                )
                dag_note = ""
                if record.get("dag") and len(record["dag"]["nodes"]) > 1:
                    dag_note = (
                        f" dag={len(record['dag']['nodes'])}nodes"
                        f"/d{max(n['depth'] for n in record['dag']['nodes'])}"
                    )
                mech_note = ""
                mechanisms = (
                    record.get("skill_reuses", 0),
                    record.get("feedback_uses", 0),
                    record.get("premise_offers", 0),
                )
                if any(mechanisms):
                    mech_note = (
                        f" reuse={mechanisms[0]} fb={mechanisms[1]}"
                        f" prem={mechanisms[2]}"
                    )
                alloc_note = ""
                alloc_report = record.get("allocator")
                if isinstance(alloc_report, dict) and alloc_report["decisions"]:
                    refusals = sum(
                        1 for d in alloc_report["decisions"] if d["action"] == "prune"
                    )
                    alloc_note = f" alloc[{len(alloc_report['decisions'])}d/{refusals}r]"
                states = record.get("states") or {}
                path_note = ""
                if isinstance(states.get("path"), list):
                    path_note = " path: " + " -> ".join(states["path"])
                print(
                    f"  {task.theorem_name}: {verdict} "
                    f"A={outcome['A']:d} B/C={outcome['C']:d} D={outcome['D']:d} "
                    f"samples={record.get('samples', 0)} "
                    f"tok={record.get('tokens', 0)} "
                    f"({time.time() - t0:.0f}s){dag_note}{mech_note}"
                    f"{alloc_note}{path_note}"
                )
                sys.stdout.flush()
    finally:
        verifier.close()
        if library is not None:
            try:
                library.save()
            except PermissionError as exc:
                print(f"  WARNING: final library save failed: {exc}")

    records = list(done.values())
    summary = summarize(records, args.k_direct)
    elapsed = (time.time() - started) / 60
    report = render_report(
        summary,
        args.model,
        counters,
        elapsed,
        premise_similarity=args.premise_similarity,
        library_similarity=args.library_similarity,
        energy_allocator=args.energy_allocator,
        max_depth=harness_depth,
        error_feedback=args.error_feedback,
        library_on=bool(args.library),
    )
    out_path.with_suffix(".md").write_text(report, encoding="utf-8")
    print(f"\n{report}")
    print(f"elapsed {elapsed:.1f} min")
    print(f"results: {out_path}\nreport:  {out_path.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
