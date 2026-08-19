"""Phase 3 experiment: dynamic topology is a consequence of computation.

Demonstrates Sections 8-11: the agent graph is not fixed in advance but is
rewired from live agent state.

- Similarity edges (Section 9.2): agents whose goals/answers overlap gain a
  direct edge; the edge is pruned when they drift apart.
- Local communication (Section 9.1): when a critic overturns a claim, the
  correction is broadcast along the graph to the solver's neighbors.
- Diversity (Section 11): the spread of latest answers across agents.

The experiment runs the adaptive policy with both escalation mechanisms
(ensemble and critic) and topology rewiring on/off, and reports the structure
that emerges: similarity edges formed, rewires, correction broadcasts, and
answer diversity. Ensemble runs show similarity edges forming between
parallel solvers; critic runs show corrections broadcast along the graph.

Run offline with the deterministic mock engine:

    python -m experiments.v2_topology --engine mock
"""

from __future__ import annotations

import argparse
import time
from typing import Any

from ach.core.runtime import AdaptivePolicy, Runtime
from ach.core.task import make_task
from ach.core.uncertainty import SelfConsistencyEstimator
from ach.inference.base import InferenceEngine
from ach.inference.llm import OllamaEngine
from ach.inference.mock import MockEngine
from experiments.v0_benchmark import TASKS, RunResult, build_difficulty, score


def run_topology(
    engine: InferenceEngine,
    goal: str,
    expected: str | None,
    *,
    name: str,
    policy: AdaptivePolicy,
    budget: float,
    rewire_every: int,
    shortcut_probability: float,
) -> RunResult:
    task = make_task(goal, budget=budget)
    runtime = Runtime(
        engine,
        budget=budget,
        policy=policy,
        rewire_every=rewire_every,
        shortcut_probability=shortcut_probability,
    )
    started = time.perf_counter()
    outcome = runtime.run(task, max_steps=20)
    latency_ms = (time.perf_counter() - started) * 1000.0
    answer = (outcome.get("answer") or "").strip()
    result = RunResult(
        name=name,
        task=goal,
        answer=answer,
        quality=score(answer, expected),
        cost=outcome.get("budget_spent", 0.0),
        tokens=outcome.get("total_tokens", 0),
        latency_ms=latency_ms,
        steps=outcome.get("steps", 0),
        num_agents=outcome.get("num_agents", 0),
        critics_spawned=outcome.get("critics_spawned", 0),
        critic_overrides=outcome.get("critic_overrides", 0),
        ensemble_spawned=outcome.get("ensemble_spawned", 0),
        resamples=outcome.get("resamples", 0),
    )
    result.extra = {
        "edges": outcome.get("edges", 0),
        "rewires": outcome.get("rewires", 0),
        "broadcasts": outcome.get("broadcasts", 0),
        "diversity": outcome.get("diversity", 0.0),
        "task_state": outcome.get("task_state"),
    }
    return result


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
    parser = argparse.ArgumentParser(description="ACH Phase 3 dynamic-topology experiment")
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
    parser.add_argument("--shortcut", type=float, default=0.05,
                        help="probability of a random exploratory shortcut per rewire")
    args = parser.parse_args()

    tasks = TASKS[: args.tasks]
    difficulty = build_difficulty(tasks, args.hard, args.hard_every)

    def fresh_engine() -> InferenceEngine:
        return build_engine(args.engine, args.model, args.base_url, args.difficulty, difficulty)

    estimator = SelfConsistencyEstimator(samples=3)
    policies = {
        "ens": AdaptivePolicy(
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
        f"Engine: {fresh_engine().name}  |  budget/task: {args.budget}  |  "
        f"threshold: {args.threshold}  |  ensemble size: {args.ensemble_size}  |  "
        f"shortcut p: {args.shortcut}"
    )
    print(f"Difficulty: easy={args.difficulty} hard={args.hard} (hard tasks: {len(difficulty)})")
    print("=" * 112)

    configs: dict[str, tuple[str, int]] = {
        "ens/topo-off": ("ens", 0),
        "ens/topo-on": ("ens", 1),
        "critic/topo-off": ("critic", 0),
        "critic/topo-on": ("critic", 1),
    }
    rows: dict[str, list[RunResult]] = {name: [] for name in configs}

    for goal, expected in tasks:
        print(f"\nTask: {goal}   (expected: {expected})")
        for name, (policy_name, rewire_every) in configs.items():
            result = run_topology(
                fresh_engine(),
                goal,
                expected,
                name=name,
                policy=policies[policy_name],
                budget=args.budget,
                rewire_every=rewire_every,
                shortcut_probability=args.shortcut if rewire_every else 0.0,
            )
            rows[name].append(result)
            print(
                f"  {name:<16} q={result.quality:.0f} cost={result.cost:6.2f} "
                f"agents={result.num_agents} edges={result.extra['edges']} "
                f"rewires={result.extra['rewires']} bcast={result.extra['broadcasts']} "
                f"div={result.extra['diversity']:.2f}"
            )

    print("\n" + "=" * 112)
    print("Summary")
    print(
        f"  {'config':<16} {'quality':>8} {'cost':>8} {'edges':>7} "
        f"{'rewires':>8} {'bcast':>7} {'diversity':>10}"
    )
    for name, subset in rows.items():
        total_quality = sum(r.quality for r in subset)
        total_cost = sum(r.cost for r in subset)
        total_edges = sum(r.extra["edges"] for r in subset)
        total_rewires = sum(r.extra["rewires"] for r in subset)
        total_bcast = sum(r.extra["broadcasts"] for r in subset)
        avg_div = sum(r.extra["diversity"] for r in subset) / len(subset) if subset else 0.0
        print(
            f"  {name:<16} {total_quality:8.2f} {total_cost:8.2f} {total_edges:7d} "
            f"{total_rewires:8d} {total_bcast:7d} {avg_div:10.3f}"
        )


if __name__ == "__main__":
    main()
