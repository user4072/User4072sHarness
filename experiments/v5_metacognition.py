"""Phase 6 experiment: metacognition adapts the escalation policy (Section 28).

The Harness evaluates its own behavior and adjusts. The setup deliberately
breaks the model's uncertainty signal: in ``flat`` mode the solver reports a
constant uncertainty per task type (0.55 on easy tasks, 0.925 on hard ones),
so a single global threshold cannot be right for both.

Phase A (observe): run the task stream with threshold 0.5. Every answer is
escalated to a critic; on easy tasks that verification is mostly wasted.

Phase B (adapt): the MetaMonitor suggests a threshold between the two
regimes, and the same stream runs again with it. Easy tasks stop paying for
verification; hard tasks keep it.

The expectation: equal-or-near quality at lower cost, i.e. higher efficiency,
discovered by the runtime itself rather than hand-tuned.

Run offline:

    python -m experiments.v5_metacognition --engine mock
"""

from __future__ import annotations

import argparse

from ach.core.metacognition import MetaMonitor
from ach.core.runtime import AdaptivePolicy, Runtime
from ach.core.task import make_task
from ach.inference.base import InferenceEngine
from ach.inference.llm import OllamaEngine
from ach.inference.mock import MockEngine
from experiments.v0_benchmark import TASKS, build_difficulty, score


def build_engine(
    kind: str, model: str, base_url: str, error_rate: float, difficulty: dict[str, float]
) -> InferenceEngine:
    if kind == "mock":
        # Flat reports are miscalibrated by construction: constant per task
        # type, independent of the actual answer.
        return MockEngine(
            fixed_cost=1.0,
            solver_error_rate=error_rate,
            difficulty=difficulty,
            uncertainty_mode="flat",
            seed=42,
        )
    if kind == "ollama":
        return OllamaEngine(model=model, base_url=base_url, response_format="json")
    raise ValueError(f"unknown engine kind: {kind}")


def run_stream(
    args,
    tasks,
    difficulty,
    threshold: float,
    monitor: MetaMonitor | None,
    label: str,
) -> tuple[float, float]:
    """Run every task at ``threshold``; return (quality, cost)."""
    total_quality = 0.0
    total_cost = 0.0
    print(f"\n--- {label} (threshold={threshold:.2f}) ---")
    for goal, expected in tasks:
        engine = build_engine(args.engine, args.model, args.base_url, args.difficulty, difficulty)
        policy = AdaptivePolicy(uncertainty_threshold=threshold)
        runtime = Runtime(engine, budget=args.budget, policy=policy)
        outcome = runtime.run(make_task(goal, budget=args.budget), max_steps=20)
        answer = (outcome.get("answer") or "").strip()
        quality = score(answer, expected)
        cost = outcome.get("budget_spent", 0.0)
        total_quality += quality
        total_cost += cost
        if monitor is not None:
            monitor.record_run(outcome, quality)
        escalations = len(outcome.get("escalations", []))
        print(
            f"  q={quality:.0f} cost={cost:5.2f} critics={escalations}  {goal[:52]}"
        )
    return total_quality, total_cost


def main() -> None:
    parser = argparse.ArgumentParser(description="ACH Phase 6 metacognition experiment")
    parser.add_argument("--engine", choices=["mock", "ollama"], default="mock")
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--budget", type=float, default=50.0)
    parser.add_argument("--tasks", type=int, default=len(TASKS))
    parser.add_argument("--difficulty", type=float, default=0.1,
                        help="easy-task error rate")
    parser.add_argument("--hard", type=float, default=0.85,
                        help="hard-task error rate")
    parser.add_argument("--hard-every", type=int, default=3)
    parser.add_argument("--start-threshold", type=float, default=0.5)
    args = parser.parse_args()

    tasks = TASKS[: args.tasks]
    difficulty = build_difficulty(tasks, args.hard, args.hard_every)

    print(
        f"Engine: {build_engine(args.engine, args.model, args.base_url, args.difficulty, difficulty).name}  |  "
        f"flat (miscalibrated) uncertainty  |  easy={args.difficulty} hard={args.hard}  |  "
        f"hard tasks: {len(difficulty)}"
    )
    print("=" * 92)

    monitor = MetaMonitor()
    quality_a, cost_a = run_stream(
        args, tasks, difficulty, args.start_threshold, monitor, "Phase A: observe"
    )

    report = monitor.report(current_threshold=args.start_threshold)
    print("\nMeta report:")
    print(
        f"  tasks={report.tasks} quality={report.quality:.2f} cost={report.cost:.2f} "
        f"efficiency={report.efficiency:.3f}"
    )
    print(
        f"  escalations={report.escalations} useful={report.useful} "
        f"wasted={report.wasted}"
    )
    print(f"  recommendation: {report.recommendation}")

    adapted = report.suggested_threshold
    if adapted is None:
        print("\nNo adjustment suggested; stopping.")
        return

    quality_b, cost_b = run_stream(args, tasks, difficulty, adapted, None, "Phase B: adapt")

    eff_a = quality_a / cost_a if cost_a else float("inf")
    eff_b = quality_b / cost_b if cost_b else float("inf")
    print("\n" + "=" * 92)
    print("Summary")
    print(f"  {'phase':<22} {'quality':>8} {'cost':>8} {'efficiency':>11}")
    print(f"  {'A: observe (0.50)':<22} {quality_a:8.2f} {cost_a:8.2f} {eff_a:11.3f}")
    print(f"  {f'B: adapt ({adapted:.2f})':<22} {quality_b:8.2f} {cost_b:8.2f} {eff_b:11.3f}")


if __name__ == "__main__":
    main()
