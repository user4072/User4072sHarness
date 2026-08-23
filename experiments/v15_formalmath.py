"""Phase 15 experiment: verification-gated adaptive proving on FormalMATH.

The FormalMATH benchmark asks a model to complete Lean4 theorems; a
candidate is correct iff the Lean4 kernel accepts it. That makes the
verifier a *perfect, free critic* — no LLM judge, no hallucination — which
is the cleanest possible setting for the Harness:

    A: pass@1     — one sample, verified once
    B: fixed      — best-of-K: always draw K samples, verify all of them
    C: adaptive   — verification-gated: draw one sample, verify it, stop
                    the moment the kernel accepts; only failing theorems
                    spend more of the budget

All three modes share the *same* sample stream per theorem (one generation
loop, each sample verified as it arrives), so the comparison is perfectly
paired: A uses sample 0, B uses samples 0..K-1, C stops at the first
verified sample. The headline metric is proofs found per sample drawn —
C should match B's pass rate while spending far fewer samples on the
theorems it solves, and the saved budget is what a full Harness would
reallocate to the hard theorems.

Generation uses a local Ollama prover model in raw completion mode with
the official FormalMATH prompt and sampling parameters (temperature 1.0,
top_p 0.95, 2048 tokens). Verification uses the pinned
leanprover-community/repl + Mathlib environment in ``lean_env/``.

Example:

    python -m experiments.v15_formalmath --limit 10 --budget-k 8 \
        --model Goedel-Prover-V2-8B.Q8_0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from ach.inference.llm import OllamaEngine
from experiments.benchmarks.formalmath import (
    FormalMATHTask,
    clean_completion,
    load_formalmath,
)


def make_engine(model: str, base_url: str, *, timeout: float) -> OllamaEngine:
    """Raw-completion prover engine with the official sampling parameters.

    Prover GGUFs (e.g. Goedel-Prover-V2) ship with a chat template, which
    turns code-completion prompts into chat messages and elicits markdown
    prose instead of tactics. Overriding the template with the identity
    ``{{ .Prompt }}`` restores the raw completion mode the official
    FormalMATH pipeline uses (vLLM, no template). ``keep_alive`` holds the
    model in VRAM across the verification gaps between samples.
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


def generate_sample(engine: OllamaEngine, task: FormalMATHTask) -> dict:
    """Draw one completion and post-process it the official way."""
    result = engine.infer(task.prompt)
    completion = clean_completion(result.text)
    return {
        "completion": completion,
        "tokens": result.stats.total_tokens,
        "latency_ms": round(result.stats.latency_ms, 1),
    }


def difficulty_filter(name: str):
    """Predicate selecting one difficulty slice of FormalMATH-Lite.

    The dataset has no explicit difficulty label, so slices are defined by
    domain/source, which are strong difficulty proxies:

      easy   — Prealgebra domains (the slice Goedel-Prover solves well)
      hard   — competition sources (aime, hardmath)
      medium — everything else (algebra, word problems, calculus, ...)
    """
    if name == "easy":
        return lambda t: "Prealgebra" in t.domain
    if name == "hard":
        return lambda t: t.source in ("aime", "hardmath")
    if name == "medium":
        return lambda t: (
            "Prealgebra" not in t.domain and t.source not in ("aime", "hardmath")
        )
    raise ValueError(f"unknown difficulty slice: {name!r}")


def stratified_sample(
    tasks: list[FormalMATHTask], limit: int
) -> list[FormalMATHTask]:
    """Deterministic round-robin across sources.

    Keeps the sampled slice representative of the source mix instead of
    taking the first ``limit`` rows (which would over-represent whichever
    source comes first in the dataset).
    """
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


def run_theorem(
    engine: OllamaEngine,
    verifier: LeanReplVerifier,
    task: FormalMATHTask,
    budget_k: int,
) -> dict:
    """Generate up to ``budget_k`` samples, verifying each as it arrives.

    Returns the per-sample records plus the derived A/B/C outcomes.
    """
    samples: list[dict] = []
    first_success: int | None = None
    for index in range(budget_k):
        sample = generate_sample(engine, task)
        check = verifier.check(task.statement + sample["completion"])
        sample.update(
            {
                "verified": check.verified,
                "timed_out": check.timed_out,
                "errors": check.errors[:3],
                "sorries": check.sorries,
            }
        )
        samples.append(sample)
        if check.verified:
            first_success = index
            break  # the adaptive policy stops spending here
    solved = first_success is not None
    return {
        "task_id": task.task_id,
        "theorem_name": task.theorem_name,
        "domain": task.domain,
        "source": task.source,
        "samples": samples,
        "n_samples": len(samples),
        "first_success": first_success,
        "outcomes": {
            "A": samples[0]["verified"],
            "B": solved,
            # C draws exactly the samples recorded here: it stops early on
            # success, and on failure it exhausts the budget like B.
            "C": solved,
        },
        "tokens": sum(s["tokens"] for s in samples),
    }


def summarize(records: list[dict], budget_k: int) -> dict:
    n = len(records)
    if n == 0:
        return {"theorems": 0}

    def rate(mode: str) -> float:
        return sum(1 for r in records if r["outcomes"][mode]) / n

    # Samples each policy would have spent on this theorem set.
    samples_b = n * budget_k
    samples_c = sum(r["n_samples"] for r in records)
    total_tokens = sum(r["tokens"] for r in records)
    # B's extra samples are never drawn (C stops early), so B's token cost
    # is extrapolated from the per-sample mean of the shared stream.
    per_sample_tokens = total_tokens / samples_c if samples_c else 0.0
    return {
        "theorems": n,
        "errors": sum(1 for r in records if r.get("error")),
        "budget_k": budget_k,
        "pass_at_1": round(rate("A"), 4),
        "pass_at_k_fixed": round(rate("B"), 4),
        "pass_at_k_adaptive": round(rate("C"), 4),
        "avg_samples_fixed": round(samples_b / n, 3),
        "avg_samples_adaptive": round(samples_c / n, 3),
        "sample_savings": round(1.0 - samples_c / samples_b, 4),
        "avg_tokens_fixed_est": round(per_sample_tokens * budget_k, 1),
        "avg_tokens_adaptive": round(total_tokens / n, 1),
    }


def render_report(summary: dict, model: str) -> str:
    lines = [
        f"# FormalMATH verification-gated proving — {model}",
        "",
        f"- theorems: {summary['theorems']} (budget K={summary['budget_k']})",
        f"- pass@1 (A): {summary['pass_at_1']:.3f}",
        f"- pass@K fixed best-of-K (B): {summary['pass_at_k_fixed']:.3f}",
        f"- pass@K verification-gated (C): {summary['pass_at_k_adaptive']:.3f}",
        f"- avg samples/theorem: fixed {summary['avg_samples_fixed']:.2f} "
        f"vs adaptive {summary['avg_samples_adaptive']:.2f} "
        f"(savings {summary['sample_savings']:.1%})",
        f"- avg tokens/theorem: fixed ~{summary['avg_tokens_fixed_est']:.0f} "
        f"(extrapolated) vs adaptive {summary['avg_tokens_adaptive']:.0f}",
        "",
        "A/B/C share the same sample stream per theorem (paired comparison): "
        "C matches B's pass rate while stopping at the first kernel-verified "
        "proof; the saved samples are the budget a full Harness reallocates "
        "to unsolved theorems.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Goedel-Prover-V2-8B.Q8_0")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="max theorems to run; 0 means all theorems in the slice",
    )
    parser.add_argument(
        "--difficulty",
        choices=("easy", "medium", "hard"),
        default=None,
        help="run a difficulty slice (easy=Prealgebra domains, "
        "hard=aime/hardmath sources, medium=the rest); implies "
        "--all-contexts. medium is sampled round-robin across sources.",
    )
    parser.add_argument(
        "--all-contexts",
        action="store_true",
        help="do not filter by import context (load every distinct "
        "context into the REPL, amortized by grouping)",
    )
    parser.add_argument("--budget-k", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--check-timeout", type=float, default=300.0)
    parser.add_argument(
        "--output",
        default=None,
        help="checkpoint JSON (default: results/v15_formalmath_<model>.json)",
    )
    parser.add_argument(
        "--resume-from",
        default=None,
        help="seed the checkpoint from another v15 results file (records "
        "already proved there are reused, not regenerated)",
    )
    parser.add_argument(
        "--contexts",
        default="import Mathlib\n\n",
        help="comma-separated import contexts to include (default: the "
        "plain Mathlib context only, which covers most Lite theorems)",
    )
    parser.add_argument(
        "--domain-contains",
        default=None,
        help="keep only theorems whose domain contains this substring "
        "(e.g. 'Prealgebra' for the easier slice)",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="keep only theorems from this source (omni, blue_prove, ...)",
    )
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
    print(f"{len(selected)} theorems, budget K={args.budget_k}, model={args.model}")

    out_path = Path(
        args.output or f"results/v15_formalmath_{args.model.replace('/', '_')}.json"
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

    engine = make_engine(args.model, args.base_url, timeout=args.timeout)
    repl_dir, env_dir = default_repl_paths()
    verifier = LeanReplVerifier(
        repl_dir, env_dir, check_timeout=args.check_timeout
    )

    # Group by context so each (expensive) Mathlib environment load is
    # amortized over every theorem that shares it.
    by_context: dict[str, list[FormalMATHTask]] = {}
    for task in selected:
        by_context.setdefault(task.context, []).append(task)

    started = time.time()
    try:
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
                    record = run_theorem(engine, verifier, task, args.budget_k)
                except Exception as exc:  # noqa: BLE001 - keep long runs alive
                    print(f"  {task.theorem_name}: ERROR {str(exc)[:150]}")
                    record = {
                        "task_id": task.task_id,
                        "theorem_name": task.theorem_name,
                        "domain": task.domain,
                        "source": task.source,
                        "samples": [],
                        "n_samples": 0,
                        "first_success": None,
                        "outcomes": {"A": False, "B": False, "C": False},
                        "tokens": 0,
                        "error": str(exc)[:200],
                    }
                done[task.task_id] = record
                out_path.write_text(
                    json.dumps(list(done.values()), ensure_ascii=False, indent=1),
                    encoding="utf-8",
                )
                print(
                    f"  {task.theorem_name}: "
                    f"{'PROVED' if record['outcomes']['C'] else 'failed'} "
                    f"samples={record['n_samples']} "
                    f"({time.time() - t0:.0f}s)"
                )
    finally:
        verifier.close()

    records = list(done.values())
    summary = summarize(records, args.budget_k)
    report = render_report(summary, args.model)
    report_path = out_path.with_suffix(".md")
    report_path.write_text(report, encoding="utf-8")
    print(f"\n{report}")
    print(f"elapsed {(time.time() - started) / 60:.1f} min")
    print(f"results: {out_path}\nreport:  {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
