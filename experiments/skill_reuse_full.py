"""experiment: cross-theorem skill reuse + verifier-error feedback.

Two mechanisms on top of the v18 retry planner, run at miniF2F-244 scale
(design: ``docs/skill_reuse_design.md``):

    A  node-level skill reuse   a subgoal whose proposition matches a
                                lemma proved during an *earlier theorem*
                                is answered from the library (re-verified
                                by the kernel, charged ``skill_cost``)
                                instead of being re-sampled
    B  verifier-error feedback from a structural node's second sample on,
                                a digest of the kernel's previous
                                rejections rides the prompt as a Lean
                                comment; the direct phase (arms A/B/C)
                                never sees it, so the paired B-vs-D
                                stream invariant is preserved

Both mechanisms ship with their own ablation arms (``--library ''`` /
``--no-error-feedback``); every run starts from a fresh lemma library so
cross-theorem learning accumulates *within* the run only. The fixed
miniF2F order is the deployment-honest protocol — a harness that
accumulates as it works; the counters sidecar records the growth curve
explicitly (per-theorem ``library_size``, cumulative reuses and feedback
injections), and per-record ``skill_sources`` enables reuse-distance
analysis.

Example (the three protocol arms):

    python -m experiments.skill_reuse_full                       # 244, both on
    python -m experiments.skill_reuse_full --limit 100 --library ''
    python -m experiments.skill_reuse_full --limit 100 --no-error-feedback \
        --library results/v19_lemma_library_nofb.json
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
from ach.proving.decomposer import LemmaProposer
from ach.proving.harness import ProofHarness
from ach.proving.library import LemmaLibrary
from experiments.benchmarks.minif2f import (
    MiniF2FTask,
    load_minif2f,
    stratified_sample,
)
from experiments.proof_dag import summarize


def render_report(
    summary: dict,
    model: str,
    counters: dict[str, int],
    elapsed_min: float,
    *,
    error_feedback: bool,
    library_on: bool,
) -> str:
    lines = [
        f"# miniF2F (test split) v19 harness — {model}",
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
        f"- mechanisms: skill reuse "
        f"{'ON' if library_on else 'OFF (ablation)'}; error feedback "
        f"{'ON' if error_feedback else 'OFF (ablation)'}",
        f"- elapsed: {elapsed_min:.1f} min",
        "",
    ]
    for key, label in (
        ("skill_reuses", "node-level skill reuses"),
        ("feedback_uses", "error-digest injections"),
    ):
        total = counters.get(key, 0)
        lines.append(f"- {label}: {total}")
    growth = counters.get("library_growth") or {}
    entries = list(growth.values()) if library_on else []
    if entries:
        lines.append(
            f"- lemma library growth: {entries[0]['size']} entries after the "
            f"first theorem -> {entries[-1]['size']} after the last"
        )
    lines += [
        "",
        "dpskcot protocol telemetry (splice vs official whole-block):",
        f"- completion calls: {counters.get('prove_calls', 0)}; "
        f"parseable code block: {counters.get('block_found', 0)}; "
        f"statement header reproduced: "
        f"{counters.get('header_found', 0)}; replies with extra "
        f"declarations: {counters.get('multi_decl', 0)}",
        f"- planner passthrough calls on the chat engine: "
        f"{counters.get('planner_calls', 0)} (0 after the dual-engine fix: "
        "the planner runs on the raw-completion engine; harness-level "
        "plan_calls above is the live count)",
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
        "cannot regress on outcomes; the mechanisms live only in the\n"
        "structural phase, and both are charged (skill_cost per reuse,\n"
        "prompt tokens per digest)."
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
    parser.add_argument("--max-depth", type=int, default=1)
    parser.add_argument("--budget", type=float, default=24.0)
    parser.add_argument(
        "--library",
        default="results/v19_lemma_library.json",
        help="persistent verified-lemma library (empty string disables "
        "reuse — the v19-nolib ablation)",
    )
    parser.add_argument(
        "--no-library", action="store_true",
        help="disable the lemma library (same as --library ''; a real "
        "flag so chain scripts never pass an empty-string argument "
        "through Start-Process, which PowerShell 5.1 rejects)",
    )
    parser.add_argument(
        "--error-feedback", dest="error_feedback",
        action=argparse.BooleanOptionalAction, default=True,
        help="verifier-error digest in node prompts from the 2nd sample "
        "on (--no-error-feedback is the v19-nofb ablation)",
    )
    parser.add_argument(
        "--num-predict", type=int, default=4096,
        help="output token cap per chat sample (paper caps round 1 at 30k)",
    )
    parser.add_argument(
        "--num-ctx", type=int, default=8192,
        help="context window for prompt + plan + proof",
    )
    parser.add_argument(
        "--planner-predict", type=int, default=4096,
        help="raw-completion token cap for the lemma planner (2048 cut "
        "miniF2F tactic bodies mid-generation in probing)",
    )
    parser.add_argument(
        "--planner-tries", type=int, default=3,
        help="planner draws per stalled theorem; a single raw draw "
        "stochastically degenerates into sorry-regurgitation, so the "
        "proposer re-draws until one parses (every draw charged)",
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--check-timeout", type=float, default=300.0)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--resume-from", default=None,
        help="seed the checkpoint from another v19 results file",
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
    print(
        f"{len(selected)} miniF2F theorems | K={args.k_direct} | node "
        f"samples {args.node_samples} | max_width {args.max_width} | "
        f"max_depth {args.max_depth} | budget {args.budget} | "
        f"model={args.model} | num_predict {args.num_predict} | "
        f"num_ctx {args.num_ctx} | skill reuse "
        f"{'ON' if args.library else 'OFF'} | feedback "
        f"{'ON' if args.error_feedback else 'OFF'}"
    )

    out_path = Path(
        args.output
        or f"results/v19_minif2f_full_{args.model.replace('/', '_')}.json"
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

    def make_harness() -> ProofHarness:
        # Two engines, one frozen model: official dpskcot chat for proof
        # samples; raw-completion prefill for the planner (the v16-proven
        # protocol — the chat model answers planning prompts with prose
        # essays, never parseable lemmas). The stop rule aborts a draw the
        # moment it degenerates into the sorry-regurgitation prior.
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
            max_depth=args.max_depth,
            library=library,
            proposer=LemmaProposer(
                planner_engine, max_width=args.max_width,
                tries=args.planner_tries,
            ),
            error_feedback=args.error_feedback,
        )

    def save_checkpoint() -> None:
        # Atomic write (tmp + replace with lock retry): a crash or power
        # cut mid-write must never truncate a checkpoint the next run
        # resumes from. Same discipline as LemmaLibrary.save. A lock that
        # outlives the retry window raises on purpose: a run that cannot
        # checkpoint must stop spending, and the chain aborts loudly.
        atomic_write(
            out_path,
            json.dumps(list(done.values()), ensure_ascii=False, indent=1),
        )

    counters: dict[str, object] = {}
    counters_path = out_path.with_name(out_path.stem + ".counters.json")
    if counters_path.exists():
        # Resume the protocol telemetry too: the dpskcot counters are
        # engine-internal, so a crashed run's numbers survive only through
        # this sidecar (written after every theorem).
        counters = json.loads(counters_path.read_text(encoding="utf-8"))
        print(f"resuming telemetry: {len(counters)} counters from "
              f"{counters_path}")
    growth = counters.get("library_growth") or {}
    if library is not None:
        # Keyed by task_id so resume is idempotent: a re-run theorem
        # upserts its entry instead of appending a duplicate.
        growth = {
            entry["task_id"]: entry
            for entry in growth.values()
        } if isinstance(growth, list) else growth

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
        counters["library_growth"] = growth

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
                    # Telemetry self-heals: the in-memory dict is the
                    # source of truth and the next theorem rewrites the
                    # whole file, so deferring is logged, never fatal.
                    print(f"  counters save deferred: {exc}")
                save_checkpoint()
                if library is not None:
                    try:
                        library.save()
                    except PermissionError as exc:
                        # Entries stay in memory and every save rewrites
                        # the full file, so this at most stales the
                        # on-disk library until the next theorem saves.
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
                if record.get("skill_reuses") or record.get("feedback_uses"):
                    mech_note = (
                        f" reuse={record.get('skill_reuses', 0)}"
                        f" fb={record.get('feedback_uses', 0)}"
                    )
                states = record.get("states") or {}
                path_note = ""
                if isinstance(states.get("path"), list):
                    path_note = " path: " + " -> ".join(states["path"])
                print(
                    f"  {task.theorem_name}: {verdict} "
                    f"A={outcome['A']:d} B/C={outcome['C']:d} D={outcome['D']:d} "
                    f"samples={record.get('samples', 0)} "
                    f"tok={record.get('tokens', 0)} "
                    f"({time.time() - t0:.0f}s){dag_note}{mech_note}{path_note}"
                )
                sys.stdout.flush()
    finally:
        verifier.close()
        if library is not None:
            try:
                library.save()
            except PermissionError as exc:
                # Records and telemetry are already checkpointed, so the
                # run is complete; only library entries learned since
                # the last successful save are lost from disk.
                print(f"  WARNING: final library save failed: {exc}")

    records = list(done.values())
    summary = summarize(records, args.k_direct)
    elapsed = (time.time() - started) / 60
    report = render_report(
        summary, args.model, counters, elapsed,
        error_feedback=args.error_feedback, library_on=bool(args.library),
    )
    out_path.with_suffix(".md").write_text(report, encoding="utf-8")
    print(f"\n{report}")
    print(f"elapsed {elapsed:.1f} min")
    print(f"results: {out_path}\nreport:  {out_path.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
