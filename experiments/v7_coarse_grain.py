"""Phase 8 experiment: coarse-graining (Sections 22-23).

After a multi-agent run, the connected components of the agent graph are
compressed into higher-level agents: each cluster's majority answer becomes a
meta-agent that carries the merged result in its state. With two or more
levels, clusters whose summaries are similar merge again into higher-level
abstractions — the micro -> meso -> macro ladder of Sections 22-23. The
population of local agents is thereby re-described as a smaller hierarchy of
abstractions.

The experiment runs both escalation mechanisms with coarse-graining enabled
and reports the structure that emerges: how many clusters form at each level,
the compression ratio (agents per cluster), and each cluster's summary.

Run offline:

    python -m experiments.v7_coarse_grain --engine mock
    python -m experiments.v7_coarse_grain --engine mock --levels 2
"""

from __future__ import annotations

import argparse

from ach.core.runtime import AdaptivePolicy, Runtime
from ach.core.task import make_task
from ach.core.uncertainty import SelfConsistencyEstimator
from ach.inference.base import InferenceEngine
from ach.inference.llm import OllamaEngine
from ach.inference.mock import MockEngine
from experiments.v0_benchmark import TASKS, build_difficulty, score


def build_engine(
    kind: str, model: str, base_url: str, error_rate: float, difficulty: dict[str, float]
) -> InferenceEngine:
    if kind == "mock":
        return MockEngine(
            fixed_cost=1.0,
            solver_error_rate=error_rate,
            difficulty=difficulty,
            uncertainty_mode="calibrated",
            seed=42,
        )
    if kind == "ollama":
        return OllamaEngine(model=model, base_url=base_url, response_format="json")
    raise ValueError(f"unknown engine kind: {kind}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ACH Phase 8 coarse-graining experiment")
    parser.add_argument("--engine", choices=["mock", "ollama"], default="mock")
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--budget", type=float, default=50.0)
    parser.add_argument("--tasks", type=int, default=len(TASKS))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--ensemble-size", type=int, default=3)
    parser.add_argument("--difficulty", type=float, default=0.3)
    parser.add_argument("--hard", type=float, default=0.85)
    parser.add_argument("--hard-every", type=int, default=3)
    parser.add_argument(
        "--levels",
        type=int,
        default=1,
        help="coarse-graining hierarchy depth: 1 = connected components only, "
        "2+ also merges similar clusters into higher-level abstractions",
    )
    args = parser.parse_args()

    tasks = TASKS[: args.tasks]
    difficulty = build_difficulty(tasks, args.hard, args.hard_every)

    def fresh_engine() -> InferenceEngine:
        return build_engine(args.engine, args.model, args.base_url, args.difficulty, difficulty)

    estimator = SelfConsistencyEstimator(samples=3)
    policies = {
        "ensemble": AdaptivePolicy(
            uncertainty_threshold=args.threshold,
            estimator=estimator,
            escalation="ensemble",
            ensemble_size=args.ensemble_size,
        ),
        "critic": AdaptivePolicy(
            uncertainty_threshold=args.threshold, estimator=estimator
        ),
    }

    print(
        f"Engine: {fresh_engine().name}  |  threshold: {args.threshold}  |  "
        f"ensemble size: {args.ensemble_size}  |  levels: {args.levels}  |  "
        f"difficulty: easy={args.difficulty} hard={args.hard}"
    )
    print("=" * 100)

    totals = {
        name: {"agents": 0, "clusters": 0, "levels": 0, "quality": 0.0}
        for name in policies
    }
    for goal, expected in tasks:
        print(f"\nTask: {goal}   (expected: {expected})")
        for name, policy in policies.items():
            runtime = Runtime(
                fresh_engine(),
                budget=args.budget,
                policy=policy,
                coarse_grain=args.levels,
            )
            outcome = runtime.run(make_task(goal, budget=args.budget), max_steps=20)
            answer = (outcome.get("answer") or "").strip()
            quality = score(answer, expected)
            clusters = outcome.get("clusters", [])
            levels = outcome.get("levels", [])
            totals[name]["agents"] += outcome.get("num_agents", 0)
            totals[name]["clusters"] += len(clusters)
            totals[name]["levels"] += len(levels)
            totals[name]["quality"] += quality
            print(
                f"  {name:<10} q={quality:.0f} agents={outcome.get('num_agents', 0)} "
                f"clusters={len(clusters)} levels={len(levels)} "
                f"compression={outcome.get('compression', 0.0):.2f}"
            )
            for cluster in clusters:
                if len(cluster["members"]) > 1:
                    print(
                        f"      {cluster['id']}: {len(cluster['members'])} members "
                        f"-> summary {cluster['summary']!r} "
                        f"(rep: {cluster['representative']})"
                    )
            for level_index, level in enumerate(levels[1:], start=1):
                for cluster in level:
                    if len(cluster["members"]) > 1:
                        print(
                            f"      L{level_index} {cluster['id']}: merges "
                            f"{cluster['members']} -> {cluster['summary']!r}"
                        )

    print("\n" + "=" * 100)
    print("Summary")
    print(
        f"  {'escalation':<12} {'quality':>8} {'agents':>8} {'clusters':>9} "
        f"{'levels':>7} {'agents/cluster':>15}"
    )
    for name, stats in totals.items():
        ratio = stats["agents"] / stats["clusters"] if stats["clusters"] else 0.0
        print(
            f"  {name:<12} {stats['quality']:8.2f} {stats['agents']:8d} "
            f"{stats['clusters']:9d} {stats['levels']:7d} {ratio:15.2f}"
        )


if __name__ == "__main__":
    main()
