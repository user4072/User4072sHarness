"""Phase 13 experiment: validate the Harness on a real benchmark via an
external model API.

Runs the GSM8K test split (or a subset of it) against any hosted or
self-served model and compares:

    A: one-shot   — a single raw completion, scored by last-number match
    B: fixed      — (optional, --include-fixed) verify every answer with a
                    critic, regardless of uncertainty
    C: adaptive   — the Harness: uncertainty-gated critics/ensembles,
                    self-consistency probes, budget accounting
    D: topology   — (optional, --topology) the adaptive policy run through
                    the topology state machine: named states, adaptive
                    transitions, budget guard, critic-doubt climb

Scoring is the standard GSM8K convention: the model's answer is the last
number it produced, compared numerically to the gold answer.

Backends: ``--engine openai`` (default) talks to any OpenAI-compatible
endpoint with the API key read from an environment variable (OPENAI_API_KEY
by default, never hardcoded); ``--engine ollama`` talks to a local Ollama
server and needs no key. Examples:

    # OpenAI
    python -m experiments.v13_external_benchmark --model gpt-4o-mini --limit 25

    # OpenRouter
    python -m experiments.v13_external_benchmark --model openai/gpt-4o-mini \
        --base-url https://openrouter.ai/api/v1 --limit 25

    # A local vLLM / LM Studio / llama.cpp server (no key needed there:
    # set the named variable to any non-empty value)
    python -m experiments.v13_external_benchmark --model llama-3.1-8b \
        --base-url http://localhost:8000/v1 --limit 25

    # Local Ollama (no API key)
    python -m experiments.v13_external_benchmark --engine ollama \
        --model llama3.2:3b --limit 10

Each run saves JSON plus a Markdown report (summary table, paired
repair/break analysis vs one-shot, per-task detail) to ``results/``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from ach.core.runtime import AdaptivePolicy, Runtime
from ach.core.task import make_task
from ach.core.uncertainty import SelfConsistencyEstimator
from ach.inference.base import InferenceEngine
from ach.inference.llm import OllamaEngine
from ach.inference.openai_compat import OpenAICompatEngine
from experiments.benchmarks import BenchmarkTask, score_choice, score_numeric
from experiments.benchmarks.bfcl import load_bfcl, score_tool_call
from experiments.benchmarks.gsm8k import load_gsm8k
from experiments.benchmarks.livebench import load_livebench, score_livebench
from experiments.benchmarks.mmlu import load_mmlu
from experiments.benchmarks.report import paired_analysis, render_markdown

# Per-benchmark answer protocol: what the model must emit and how it is scored.
BENCHMARK_CONFIG = {
    "gsm8k": {
        "prompt_suffix": " Answer with just the final number.",
        "score": score_numeric,
    },
    "mmlu": {
        "prompt_suffix": " Answer with just the letter of the correct choice.",
        "score": score_choice,
    },
    "bfcl": {
        "prompt_suffix": (
            " Respond with the single function call as JSON:"
            ' {"name": "<function name>", "arguments": {"<param>": <value>}}.'
        ),
        "score": score_tool_call,
    },
    "livebench": {
        # LiveBench prompts already state the required answer format.
        "prompt_suffix": "",
        "score": score_livebench,
    },
}

# Set in main() from BENCHMARK_CONFIG for the chosen benchmark.
PROMPT_SUFFIX = ""


def run_one_shot(engine: InferenceEngine, task: BenchmarkTask, score) -> dict:
    result = engine.infer(task.question + PROMPT_SUFFIX)
    return {
        "baseline": "A: one-shot",
        "answer": result.text.strip(),
        "quality": score(result.text, task.gold),
        "cost": result.stats.cost,
        "tokens": result.stats.total_tokens,
        "latency_ms": result.stats.latency_ms,
        "steps": 1,
        "critics": 0,
        "resamples": 0,
    }


def run_harness(
    engine: InferenceEngine,
    task: BenchmarkTask,
    *,
    name: str,
    policy: AdaptivePolicy | None,
    budget: float,
    score,
    topology_states: bool = False,
    topology_climb: bool = False,
) -> dict:
    runtime = Runtime(
        engine,
        budget=budget,
        policy=policy,
        topology_states=topology_states,
        topology_climb=topology_climb,
    )
    started = time.perf_counter()
    outcome = runtime.run(make_task(task.question + PROMPT_SUFFIX, budget=budget), max_steps=20)
    latency_ms = (time.perf_counter() - started) * 1000.0
    answer = (outcome.get("answer") or "").strip()
    row = {
        "baseline": name,
        "answer": answer,
        "quality": score(answer, task.gold),
        "cost": outcome.get("budget_spent", 0.0),
        "tokens": outcome.get("total_tokens", 0),
        "latency_ms": latency_ms,
        "steps": outcome.get("steps", 0),
        "critics": outcome.get("critics_spawned", 0),
        "resamples": outcome.get("resamples", 0),
        "task_state": outcome.get("task_state"),
    }
    topology = outcome.get("topology")
    if topology:
        row["topology_path"] = " -> ".join(topology["path"])
        row["topology_level"] = topology["level"]
        row["budget_guarded"] = topology["budget_guarded"]
    return row


def _error_row(name: str, exc: Exception) -> dict:
    """Row for a baseline whose requests failed after all engine retries."""
    return {
        "baseline": name,
        "answer": "",
        "quality": 0.0,
        "cost": 0.0,
        "tokens": 0,
        "latency_ms": 0.0,
        "steps": 0,
        "critics": 0,
        "resamples": 0,
        "error": str(exc)[:300],
    }


def summarize(rows: list[dict]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for name in sorted({row["baseline"] for row in rows}):
        subset = [row for row in rows if row["baseline"] == name]
        n = len(subset)
        quality = sum(row["quality"] for row in subset)
        cost = sum(row["cost"] for row in subset)
        summary[name] = {
            "tasks": n,
            "accuracy": quality / n if n else 0.0,
            "solved": quality,
            "total_cost": cost,
            "avg_cost": cost / n if n else 0.0,
            "avg_tokens": sum(row["tokens"] for row in subset) / n if n else 0.0,
            "efficiency": quality / cost if cost > 0 else float("inf"),
        }
    return summary


def split_resume(resumed_rows: list[dict], retry_errors: bool) -> tuple[list[dict], set]:
    """Split checkpoint rows into rows to keep and completed task ids.

    With ``retry_errors``, every task that produced an endpoint-error row is
    dropped entirely (all its baselines) so the task is re-run from scratch;
    transient 503s then do not cost the run permanent zero rows.
    """
    if retry_errors:
        bad = {row["task_id"] for row in resumed_rows if row.get("error")}
        kept = [row for row in resumed_rows if row["task_id"] not in bad]
    else:
        kept = list(resumed_rows)
    return kept, {row["task_id"] for row in kept}

def main() -> None:
    # Long runs write to redirected log files; on Windows that stream uses
    # the locale codepage, and one exotic benchmark character (e.g. U+2261)
    # would otherwise raise UnicodeEncodeError and kill the whole run.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="ACH vs real benchmarks through an external model API"
    )
    parser.add_argument("--model", required=True, help="model name on the endpoint")
    parser.add_argument(
        "--engine",
        choices=["openai", "ollama"],
        default="openai",
        help="backend kind: any OpenAI-compatible endpoint, or a local Ollama server",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="endpoint override (defaults: openai https://api.openai.com/v1, "
        "ollama http://localhost:11434)",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="environment variable holding the API key (default OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--benchmark",
        choices=["gsm8k", "mmlu", "bfcl", "livebench"],
        default="gsm8k",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=25,
        help="number of benchmark tasks to run "
        "(default 25; GSM8K has 1319, BFCL simple has 400)",
    )
    parser.add_argument("--budget", type=float, default=50.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument(
        "--include-fixed",
        action="store_true",
        help="also run the always-verify fixed pipeline (doubles API spend)",
    )
    parser.add_argument(
        "--cache-path",
        default=None,
        help="benchmark cache file (default data/<benchmark>_test.jsonl)",
    )
    parser.add_argument(
        "--subjects",
        default=None,
        help="comma-separated names to restrict to "
        "(MMLU subjects, LiveBench tasks such as spatial,web_of_lies_v2,zebra_puzzle)",
    )
    parser.add_argument(
        "--reasoning-uncertainty",
        action="store_true",
        help="also treat disagreement across the model's reasoning traces as an "
        "uncertainty signal (needs a backend that exposes reasoning_content)",
    )
    parser.add_argument(
        "--stratify",
        action="store_true",
        help="livebench only: sample tasks proportionally across subtasks "
        "(zebra_puzzle/spatial/web_of_lies_v2) instead of taking the first "
        "N cache rows, which would test only the hardest subtask",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="per-request generation cap passed to the engine (default 1024)",
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=0.0,
        help="minimum seconds between API requests (e.g. 6.0 for a 10 req/min quota)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="retries for 429/5xx responses with exponential backoff (default 5)",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="resume a previous run from its saved JSON (skips completed tasks, "
        "updates the same file in place)",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="on resume, re-run tasks whose rows include an endpoint error",
    )
    parser.add_argument(
        "--topology",
        action="store_true",
        help="add a fourth baseline D that runs the adaptive policy through "
        "the topology state machine (named states, budget guard, "
        "critic-doubt climb); each D row records the walked path",
    )
    parser.add_argument(
        "--save-path",
        default=None,
        help="explicit output path for the JSON results (default: timestamped "
        "file in results/)",
    )
    args = parser.parse_args()

    global PROMPT_SUFFIX
    PROMPT_SUFFIX = BENCHMARK_CONFIG[args.benchmark]["prompt_suffix"]
    score = BENCHMARK_CONFIG[args.benchmark]["score"]

    if args.benchmark == "gsm8k":
        cache = args.cache_path or os.path.join("data", "gsm8k_test.jsonl")
        tasks = load_gsm8k(limit=args.limit, cache_path=cache)
    elif args.benchmark == "mmlu":
        cache = args.cache_path or os.path.join("data", "mmlu_test.jsonl")
        subjects = (
            [s.strip() for s in args.subjects.split(",") if s.strip()]
            if args.subjects
            else None
        )
        tasks = load_mmlu(limit=args.limit, cache_path=cache, subjects=subjects)
    elif args.benchmark == "bfcl":
        cache = args.cache_path or os.path.join("data", "bfcl_v3_simple.jsonl")
        tasks = load_bfcl(limit=args.limit, cache_path=cache)
    elif args.benchmark == "livebench":
        cache = args.cache_path or os.path.join("data", "livebench_reasoning.jsonl")
        task_filter = (
            [s.strip() for s in args.subjects.split(",") if s.strip()]
            if args.subjects
            else None
        )
        tasks = load_livebench(
            limit=args.limit,
            cache_path=cache,
            tasks=task_filter,
            stratify=args.stratify,
        )
    else:  # pragma: no cover - argparse restricts the choice
        raise ValueError(f"unknown benchmark: {args.benchmark}")

    resumed_rows: list[dict] = []
    resumed_elapsed = 0.0
    if args.resume:
        resume_data = json.loads(Path(args.resume).read_text(encoding="utf-8"))
        resumed_rows, done = split_resume(
            resume_data.get("rows", []), args.retry_errors
        )
        resumed_elapsed = float(resume_data.get("elapsed_s", 0.0))
        remaining = [task for task in tasks if task.task_id not in done]
        print(
            f"Resuming {args.resume}: {len(done)} tasks already done, "
            f"{len(remaining)} of {len(tasks)} remaining."
        )
        tasks = remaining

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    if args.save_path:
        out_path = Path(args.save_path)
    elif args.resume:
        out_path = Path(args.resume)
    else:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        safe_model = args.model.replace("/", "_").replace(":", "_")
        out_path = results_dir / f"v13_{args.benchmark}_{safe_model}_{stamp}.json"

    if args.engine == "openai":
        engine = OpenAICompatEngine(
            model=args.model,
            base_url=args.base_url or "https://api.openai.com/v1",
            env_var=args.api_key_env,
            response_format="json",
            max_retries=args.max_retries,
            min_interval=args.min_interval,
            max_tokens=args.max_tokens,
            # Reasoning models can think for minutes before the first byte;
            # timeouts are retried, but a longer leash wastes fewer retries.
            timeout=300.0,
        )
    else:
        engine = OllamaEngine(
            model=args.model,
            base_url=args.base_url or "http://localhost:11434",
            # No format constraint: small local models emit empty `{}` when
            # Ollama's json constraint fights a "just the number" prompt.
            # Scoring extracts answers tolerantly from free text.
            response_format=None,
            num_predict=args.max_tokens,
        )
    estimator = SelfConsistencyEstimator(samples=args.samples)
    fixed_policy = AdaptivePolicy(always_spawn=True)
    adaptive_policy = AdaptivePolicy(
        uncertainty_threshold=args.threshold,
        estimator=estimator,
        reasoning_uncertainty=args.reasoning_uncertainty,
    )

    print(
        f"Benchmark: {args.benchmark} ({len(tasks)} tasks to run)  |  model: {args.model}  |  "
        f"engine: {engine.name}  |  endpoint: {engine.base_url}  |  "
        f"budget/task: {args.budget}"
    )
    print("=" * 100)

    rows: list[dict] = list(resumed_rows)
    started = time.perf_counter()

    def save_state(elapsed: float) -> None:
        """Checkpoint JSON + Markdown report so a killed run loses nothing."""
        meta = {
            "benchmark": args.benchmark,
            "model": args.model,
            "engine": engine.name,
            "base_url": engine.base_url,
            "tasks": len({row["task_id"] for row in rows}),
            "budget": args.budget,
            "threshold": args.threshold,
            "samples": args.samples,
            "elapsed_s": round(elapsed, 1),
        }
        out_path.write_text(
            json.dumps(
                {
                    **meta,
                    "summary": summarize(rows),
                    "paired": paired_analysis(rows),
                    "rows": rows,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        out_path.with_suffix(".md").write_text(
            render_markdown(meta, summarize(rows), paired_analysis(rows), rows),
            encoding="utf-8",
        )
    try:
        for index, task in enumerate(tasks, start=1):
            print(f"\n[{index}/{len(tasks)}] {task.question[:70]}...  (gold {task.gold})")
            try:
                a = run_one_shot(engine, task, score)
            except Exception as exc:  # noqa: BLE001 - keep a long run alive
                print(f"  A: one-shot  FAILED: {str(exc)[:100]}")
                a = _error_row("A: one-shot", exc)
            runs = [a]
            if args.include_fixed:
                try:
                    runs.append(
                        run_harness(
                            engine,
                            task,
                            name="B: fixed",
                            policy=fixed_policy,
                            budget=args.budget,
                            score=score,
                        )
                    )
                except Exception as exc:  # noqa: BLE001 - keep a long run alive
                    print(f"  B: fixed     FAILED: {str(exc)[:100]}")
                    runs.append(_error_row("B: fixed", exc))
            try:
                runs.append(
                    run_harness(
                        engine,
                        task,
                        name="C: adaptive",
                        policy=adaptive_policy,
                        budget=args.budget,
                        score=score,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - keep a long run alive
                print(f"  C: adaptive  FAILED: {str(exc)[:100]}")
                runs.append(_error_row("C: adaptive", exc))
            if args.topology:
                try:
                    runs.append(
                        run_harness(
                            engine,
                            task,
                            name="D: topology",
                            policy=adaptive_policy,
                            budget=args.budget,
                            score=score,
                            topology_states=True,
                            topology_climb=True,
                        )
                    )
                except Exception as exc:  # noqa: BLE001 - keep a long run alive
                    print(f"  D: topology  FAILED: {str(exc)[:100]}")
                    runs.append(_error_row("D: topology", exc))
            for row in runs:
                row["task_id"] = task.task_id
                row["gold"] = task.gold
                rows.append(row)
                path_note = (
                    f"  path: {row['topology_path']}"
                    if row.get("topology_path")
                    else ""
                )
                print(
                    f"  {row['baseline']:<12} q={row['quality']:.0f} "
                    f"cost={row['cost']:6.2f} tokens={row['tokens']:6d} "
                    f"critics={row['critics']} resamples={row['resamples']}  "
                    f"answer: {row['answer'][:60]!r}{path_note}"
                )
            save_state(time.perf_counter() - started + resumed_elapsed)
    except KeyboardInterrupt:
        print("\nInterrupted - saving partial results.")

    elapsed = time.perf_counter() - started + resumed_elapsed
    summary = summarize(rows)
    analysis = paired_analysis(rows)

    print("\n" + "=" * 100)
    n_tasks = len({row["task_id"] for row in rows})
    print(f"Summary ({n_tasks} tasks, {elapsed:.0f}s wall)")
    print(
        f"  {'baseline':<14} {'accuracy':>9} {'solved':>7} {'avg cost':>9} "
        f"{'avg tokens':>11} {'efficiency':>11}"
    )
    for name, stats in summary.items():
        print(
            f"  {name:<14} {stats['accuracy']:9.3f} {stats['solved']:7.1f} "
            f"{stats['avg_cost']:9.2f} {stats['avg_tokens']:11.0f} "
            f"{stats['efficiency']:11.3f}"
        )
    for name, stats in analysis.items():
        print(
            f"  vs one-shot: {name} fixed {stats['fixed']:.0f} errors, "
            f"broke {stats['broke']:.0f} successes "
            f"(repair {stats['repair_rate']:.2f}, regression "
            f"{stats['regression_rate']:.2f}, acc {stats['accuracy_delta']:+.3f}, "
            f"cost {stats['cost_delta']:+.2f}/task)"
        )

    save_state(elapsed)
    print(f"\nResults saved to {out_path}")
    print(f"Report saved to {out_path.with_suffix('.md')}")


if __name__ == "__main__":
    main()
