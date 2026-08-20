"""Phase 10 experiment: model independence.

The same Harness — same runtime, same adaptive policy, same prompts — runs
unchanged across multiple inference backends. The LLM is one interchangeable
engine; the architecture lives in the Harness.

For every backend spec (``mock``, ``ollama:<model>``), the experiment runs
the v0 comparison:

    A. One-shot LLM
    B. Fixed pipeline (solver + critic, always)
    C. Adaptive Harness (critic only when measured uncertainty is high, with
       self-consistency fallback when the model ignores the uncertainty
       protocol)

and reports per-backend quality, cost, tokens, latency, and how often the
Harness intervened. Small local models frequently ignore the structured
protocol; the point is that the Harness degrades gracefully on all of them.

Run against the local Ollama models:

    python -m experiments.v9_model_independence \
        --models ollama:llama3.2:3b,ollama:gemma3:4b --tasks 4
"""

from __future__ import annotations

import argparse

from ach.core.runtime import AdaptivePolicy
from ach.core.uncertainty import SelfConsistencyEstimator
from ach.inference.registry import create_engine
from experiments.v0_benchmark import TASKS, RunResult, run_harness, run_one_shot


def main() -> None:
    parser = argparse.ArgumentParser(description="ACH Phase 10 model-independence experiment")
    parser.add_argument(
        "--models",
        default="ollama:llama3.2:3b,ollama:gemma3:4b",
        help="comma-separated engine specs (mock, ollama:<model>, openai:<model>)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="endpoint override for all backends (defaults: ollama "
        "http://localhost:11434, openai https://api.openai.com/v1)",
    )
    parser.add_argument("--budget", type=float, default=50.0)
    parser.add_argument("--tasks", type=int, default=len(TASKS))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()

    specs = [spec.strip() for spec in args.models.split(",") if spec.strip()]
    tasks = TASKS[: args.tasks]
    estimator = SelfConsistencyEstimator(samples=args.samples)
    fixed_policy = AdaptivePolicy(always_spawn=True)
    adaptive_policy = AdaptivePolicy(uncertainty_threshold=args.threshold, estimator=estimator)

    print(f"Backends: {', '.join(specs)}  |  tasks: {len(tasks)}  |  threshold: {args.threshold}")
    print("=" * 112)

    summaries: list[tuple[str, float, float, int, int, int, float, float]] = []
    for spec in specs:
        engine = create_engine(spec, base_url=args.base_url)
        print(f"\n### Backend: {spec} ({engine.name})")
        rows: list[RunResult] = []
        for goal, expected in tasks:
            a = run_one_shot(engine, goal, expected)
            b = run_harness(engine, goal, expected, name="B: fixed", policy=fixed_policy, budget=args.budget)
            c = run_harness(engine, goal, expected, name="C: adaptive", policy=adaptive_policy, budget=args.budget)
            rows.extend([a, b, c])
            print(f"  task: {goal[:48]}  expected={expected}")
            for r in (a, b, c):
                print(
                    f"    {r.name:<12} q={r.quality:.0f} cost={r.cost:5.2f} "
                    f"tokens={r.tokens:6d} critics={r.critics_spawned} "
                    f"resamples={r.resamples} {r.latency_ms:9.0f}ms"
                )

        for name in ("A: one-shot", "B: fixed", "C: adaptive"):
            subset = [r for r in rows if r.name == name]
            quality = sum(r.quality for r in subset)
            cost = sum(r.cost for r in subset)
            tokens = sum(r.tokens for r in subset)
            critics = sum(r.critics_spawned for r in subset)
            resamples = sum(r.resamples for r in subset)
            latency = sum(r.latency_ms for r in subset)
            efficiency = quality / cost if cost else float("inf")
            summaries.append((spec, name, quality, cost, critics, resamples, latency, efficiency))

    print("\n" + "=" * 112)
    print("Summary (same Harness, different engines)")
    print(
        f"  {'backend':<28} {'baseline':<12} {'quality':>8} {'cost':>7} "
        f"{'critics':>8} {'resamp':>7} {'latency_s':>10} {'efficiency':>11}"
    )
    for spec, name, quality, cost, critics, resamples, latency, efficiency in summaries:
        print(
            f"  {spec:<28} {name:<12} {quality:8.2f} {cost:7.2f} "
            f"{critics:8d} {resamples:7d} {latency / 1000.0:10.1f} {efficiency:11.3f}"
        )


if __name__ == "__main__":
    main()
