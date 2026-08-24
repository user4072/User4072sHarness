"""v16 experiment: theorem proving as a verification-gated proof DAG.

The FormalMATH benchmark asks a model to complete Lean4 theorems; a candidate
is correct iff the kernel accepts it. v15 showed the flat part of the story
(verification-gated sampling matches best-of-K at fewer samples). This
experiment adds the structure the Harness exists for (Adaptive_Cognitive_Harness.md
Sections 7, 21, 32, 33): when flat sampling fails, the engine proposes
auxiliary lemmas, each becomes a DAG node that must be kernel-proved on its
own, and the root is composed against its proved children.

Baselines share one frozen prover model and one budget pool per theorem:

    A  pass@1          first direct sample only
    B  pass@K fixed    always draw K direct samples
    C  adaptive        stop at the first kernel-verified direct sample
    D  proof DAG       C, plus lemma decomposition on failure under an
                       explicit extra budget (planning calls + per-node
                       samples are all charged to the same pool)

D can never regress against B by construction (it replays the same direct
stream before structuring), so the scientific question is the Section 20
hypothesis: does the *extra* structure buy proofs on the slice where flat
sampling stalls, at what sample/token overhead, and does DAG depth track
difficulty?

Example:

    python -m experiments.v16_proof_dag --limit 10 --model Goedel-Prover-V2-8B.Q8_0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from ach.inference.llm import OllamaEngine
from ach.proving.harness import ProofHarness
from ach.proving.library import LemmaLibrary
from experiments.benchmarks.formalmath import (
    FormalMATHTask,
    load_formalmath,
)


def make_engine(model: str, base_url: str, *, timeout: float) -> OllamaEngine:
    """Raw-completion prover engine with the official sampling parameters.

    Same configuration as v15: identity chat template restores raw completion
    mode for code-completion GGUFs; temperature 1.0 / top-p 0.95 match the
    official FormalMATH pipeline; ``keep_alive`` holds the model in VRAM
    across kernel checks between samples.
    """
    return OllamaEngine(
        model=model,
        base_url=base_url,
        response_format=None,  # proofs are code, not JSON
        num_predict=2048,
        timeout=timeout,
        extra_payload={"template": "{{ .Prompt }}", "keep_alive": "60m"},
        temperature=1.0,
        top_p=0.95,
    )


def difficulty_filter(name: str):
    """Predicate selecting one difficulty slice of FormalMATH-Lite."""
    if name == "easy":
        return lambda t: "Prealgebra" in t.domain
    if name == "hard":
        return lambda t: t.source in ("aime", "hardmath")
    if name == "medium":
        return lambda t: (
            "Prealgebra" not in t.domain and t.source not in ("aime", "hardmath")
        )
    raise ValueError(f"unknown difficulty slice: {name!r}")


def stratified_sample(tasks: list[FormalMATHTask], limit: int) -> list[FormalMATHTask]:
    """Deterministic round-robin across sources (same scheme as v15 medium)."""
    if limit <= 0 or limit >= len(tasks):
        return list(tasks)
    by_source: dict[str, list[FormalMATHTask]] = {}
    for task in sorted(tasks, key=lambda t: (t.source, t.task_id)):
        by_source.setdefault(task.source, []).append(task)
    picked: list[FormalMATHTask] = []
    queues = {s: list(q) for s, q in by_source.items()}
    while len(picked) < limit:
        progressed = False
        for source in sorted(queues):
            if queues[source] and len(picked) < limit:
                picked.append(queues[source].pop(0))
                progressed = True
        if not progressed:
            break
    return picked


def _dag_stats(record: dict) -> dict | None:
    dag = record.get("dag")
    if not dag or len(dag.get("nodes", [])) <= 1:
        return None
    depths = [n.get("depth", 0) for n in dag["nodes"]]
    proved = sum(1 for n in dag["nodes"] if n.get("status") == "PROVED")
    return {
        "size": len(dag["nodes"]),
        "max_depth": max(depths),
        "proved_nodes": proved,
    }


def summarize(records: list[dict], k_direct: int) -> dict:
    n = len(records)
    if n == 0:
        return {"theorems": 0}

    def rate(key: str) -> float:
        return round(sum(1 for r in records if r["outcomes"].get(key)) / n, 4)

    direct_samples = sum(r.get("direct", {}).get("n_samples", 0) for r in records)
    total_samples = sum(r.get("samples", 0) for r in records)
    dag_records = [r for r in records if _dag_stats(r)]
    errors = sum(1 for r in records if r.get("error"))
    energies = [r["energy"] for r in records if isinstance(r.get("energy"), (int, float))]
    path_counts: dict[str, int] = {}
    for r in records:
        states = r.get("states") or {}
        if isinstance(states.get("path"), list):
            pattern = " -> ".join(states["path"])
            path_counts[pattern] = path_counts.get(pattern, 0) + 1
    common_paths = sorted(path_counts.items(), key=lambda kv: -kv[1])[:3]
    return {
        "theorems": n,
        "errors": errors,
        "k_direct": k_direct,
        "pass_at_1": rate("A"),
        "pass_at_k_fixed": rate("B"),
        "pass_at_k_adaptive": rate("C"),
        "pass_at_dag": rate("D"),
        "dag_repairs": sum(
            1 for r in records if not r["outcomes"].get("B") and r["outcomes"].get("D")
        ),
        "decomposed": len(dag_records),
        "avg_dag_size": round(
            sum(_dag_stats(r)["size"] for r in dag_records) / len(dag_records), 2
        )
        if dag_records
        else 0.0,
        "avg_dag_depth": round(
            sum(_dag_stats(r)["max_depth"] for r in dag_records) / len(dag_records), 2
        )
        if dag_records
        else 0.0,
        "plan_calls": sum(r.get("plan_calls", 0) for r in records),
        "merges": sum(r.get("merges", 0) for r in records),
        "library_hits": sum(r.get("library_hits", 0) for r in records),
        "avg_samples_direct": round(direct_samples / n, 3),
        "avg_samples_total": round(total_samples / n, 3),
        "sample_overhead_vs_fixed": round(
            (total_samples - n * k_direct) / n, 3
        ),
        "avg_tokens_total": round(sum(r.get("tokens", 0) for r in records) / n, 1),
        "avg_energy": round(sum(energies) / len(energies), 3) if energies else None,
        "common_paths": [[p, c] for p, c in common_paths],
    }


def render_report(summary: dict, model: str, k_direct: int) -> str:
    lines = [
        f"# Proof-DAG theorem proving — {model}",
        "",
        f"- theorems: {summary['theorems']} (K={k_direct} direct samples)",
        f"- pass@1 (A): {summary['pass_at_1']:.3f}",
        f"- pass@K fixed best-of-K (B): {summary['pass_at_k_fixed']:.3f}",
        f"- pass@K verification-gated (C): {summary['pass_at_k_adaptive']:.3f}",
        f"- proof DAG (D): {summary['pass_at_dag']:.3f} "
        f"({summary['dag_repairs']} repairs over B)",
        f"- decomposed: {summary['decomposed']} theorems "
        f"(avg size {summary['avg_dag_size']}, avg depth {summary['avg_dag_depth']})",
        f"- planning calls: {summary['plan_calls']}; lemma merges: "
        f"{summary['merges']}; library hits: {summary['library_hits']}",
        f"- avg samples/theorem: direct {summary['avg_samples_direct']} vs "
        f"total {summary['avg_samples_total']} "
        f"(overhead vs fixed {summary['sample_overhead_vs_fixed']:+.2f})",
        f"- avg tokens/theorem (D): {summary['avg_tokens_total']:.0f}",
        f"- avg energy E=C+U+R+S: {summary['avg_energy']}",
    ]
    if summary.get("common_paths"):
        paths = ", ".join(
            f"`{path}` x{count}" for path, count in summary["common_paths"]
        )
        lines.append(f"- walked organization paths: {paths}")
    lines += [
        "",
        "D replays B's exact direct stream before adding structure, so it "
        "cannot regress on outcomes; the question is whether the explicit "
        "structural budget buys proofs where flat sampling stalls, and "
        "whether DAG depth tracks difficulty (Section 20).",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Goedel-Prover-V2-8B.Q8_0")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument(
        "--limit", type=int, default=10,
        help="max theorems to run; 0 means all theorems in the slice",
    )
    parser.add_argument(
        "--difficulty",
        choices=("easy", "medium", "hard"),
        default=None,
        help="run a difficulty slice (easy=Prealgebra domains, "
        "hard=aime/hardmath sources, medium=the rest); medium is sampled "
        "round-robin across sources",
    )
    parser.add_argument(
        "--all-contexts", action="store_true",
        help="do not filter by import context",
    )
    parser.add_argument("--k-direct", type=int, default=8)
    parser.add_argument("--node-samples", type=int, default=4)
    parser.add_argument("--max-width", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=1)
    parser.add_argument("--budget", type=float, default=24.0)
    parser.add_argument(
        "--premise-similarity",
        type=float,
        default=0.0,
        help="offer proved lemmas as extra premises to open goals whose "
        "proposition is lexically similar (0 disables; each extra premise "
        "is re-elaborated on every kernel check)",
    )
    parser.add_argument(
        "--library",
        default="results/v16_lemma_library.json",
        help="persistent verified-lemma library (empty string disables reuse)",
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--check-timeout", type=float, default=300.0)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--resume-from", default=None,
        help="seed the checkpoint from another v16 results file",
    )
    parser.add_argument(
        "--contexts", default="import Mathlib\\n\\n",
        help="comma-separated import contexts to include",
    )
    parser.add_argument("--domain-contains", default=None)
    parser.add_argument("--source", default=None)
    args = parser.parse_args()

    contexts = [c.replace("\\n", "\n") for c in args.contexts.split(",")]
    tasks = load_formalmath(limit=None)
    if args.difficulty:
        selected = [t for t in tasks if difficulty_filter(args.difficulty)(t)]
        if args.difficulty == "medium":
            selected = stratified_sample(selected, args.limit)
        elif args.limit > 0:
            selected = selected[: args.limit]
    else:
        selected = tasks if args.all_contexts else [
            t for t in tasks if t.context in contexts
        ]
        if args.domain_contains:
            selected = [t for t in selected if args.domain_contains in t.domain]
        if args.source:
            selected = [t for t in selected if t.source == args.source]
        if args.limit > 0:
            selected = selected[: args.limit]
    if not selected:
        print("no theorems match the requested contexts")
        return 1
    print(
        f"{len(selected)} theorems | K={args.k_direct} | node samples "
        f"{args.node_samples} | max_width {args.max_width} | max_depth "
        f"{args.max_depth} | budget {args.budget} | model={args.model}"
    )

    out_path = Path(
        args.output or f"results/v16_proofdag_{args.model.replace('/', '_')}.json"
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
    engine = make_engine(args.model, args.base_url, timeout=args.timeout)
    repl_dir, env_dir = default_repl_paths()
    verifier = LeanReplVerifier(repl_dir, env_dir, check_timeout=args.check_timeout)

    def make_harness() -> ProofHarness:
        return ProofHarness(
            engine,
            verifier,
            total_budget=args.budget,
            k_direct=args.k_direct,
            node_samples=args.node_samples,
            max_width=args.max_width,
            max_depth=args.max_depth,
            library=library,
            premise_similarity=args.premise_similarity,
        )

    def save_checkpoint() -> None:
        out_path.write_text(
            json.dumps(list(done.values()), ensure_ascii=False, indent=1),
            encoding="utf-8",
        )

    started = time.time()
    try:
        # Group by import context so each expensive Mathlib environment load
        # is amortized over every theorem that shares it.
        by_context: dict[str, list[FormalMATHTask]] = {}
        for task in selected:
            by_context.setdefault(task.context, []).append(task)

        for context, group in by_context.items():
            print(f"loading context for {len(group)} theorems: {context!r}")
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
                        domain=task.domain,
                        source=task.source,
                    )
                except Exception as exc:  # noqa: BLE001 - keep long runs alive
                    print(f"  {task.theorem_name}: ERROR {str(exc)[:150]}")
                    record = {
                        "task_id": task.task_id,
                        "theorem_name": task.theorem_name,
                        "domain": task.domain,
                        "source": task.source,
                        "outcomes": {"A": False, "B": False, "C": False, "D": False},
                        "structure": "error",
                        "samples": 0,
                        "tokens": 0,
                        "error": str(exc)[:200],
                    }
                done[task.task_id] = record
                save_checkpoint()
                if library is not None:
                    library.save()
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
                states = record.get("states") or {}
                path_note = ""
                if isinstance(states.get("path"), list):
                    path_note = " path: " + " -> ".join(states["path"])
                print(
                    f"  {task.theorem_name}: {verdict} "
                    f"A={outcome['A']:d} B/C={outcome['C']:d} D={outcome['D']:d} "
                    f"samples={record.get('samples', 0)} "
                    f"E={record.get('energy')} "
                    f"({time.time() - t0:.0f}s){dag_note}{path_note}"
                )
    finally:
        verifier.close()
        if library is not None:
            library.save()

    records = list(done.values())
    summary = summarize(records, args.k_direct)
    report = render_report(summary, args.model, args.k_direct)
    report_path = out_path.with_suffix(".md")
    report_path.write_text(report, encoding="utf-8")
    print(f"\n{report}")
    print(f"elapsed {(time.time() - started) / 60:.1f} min")
    print(f"results: {out_path}\nreport:  {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
