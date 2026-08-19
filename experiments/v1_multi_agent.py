"""Phase 2 experiment: fixed vs adaptive multi-agent organization.

Extends the v0 benchmark (Section 51) with the Phase 2 question: when a task
needs more computation, should the Harness always run a fixed multi-agent
pipeline, or should it organize agents adaptively?

Baselines (fixed LLM, fixed budget, Section 48):

    A. One-shot LLM
    B. Fixed ensemble: always 3 solvers + majority vote
       (the "fixed multi-agent system" baseline)
    C. Adaptive ensemble: 1 solver; escalate to a 3-solver vote only when
       measured uncertainty is high
    D. Adaptive critic: 1 solver; spawn an independent verifier only when
       measured uncertainty is high (the v0 winner, for reference)

Efficiency = TaskQuality / ComputeCost. The expectation: B pays for three
solvers on every task and still cannot catch confident mistakes, while C and D
spend extra only where the model is uncertain.

Run offline with the deterministic mock engine:

    python -m experiments.v1_multi_agent --engine mock

Or against a local Ollama model:

    python -m experiments.v1_multi_agent --engine ollama --model llama3.2:3b
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from typing import Any

from ach.core.runtime import AdaptivePolicy, Runtime
from ach.core.task import make_task
from ach.core.uncertainty import SelfConsistencyEstimator
from ach.inference.base import InferenceEngine
from ach.inference.llm import OllamaEngine
from ach.inference.mock import MockEngine
from experiments.v0_benchmark import TASKS, RunResult, build_difficulty, run_one_shot, score


def run_harness(
    engine: InferenceEngine,
    goal: str,
    expected: str | None,
    *,
    name: str,
    policy: AdaptivePolicy | None,
    budget: float,
) -> RunResult:
    task = make_task(goal, budget=budget)
    runtime = Runtime(engine, budget=budget, policy=policy)
    started = time.perf_counter()
    outcome = runtime.run(task, max_steps=20)
    latency_ms = (time.perf_counter() - started) * 1000.0
    answer = (outcome.get("answer") or "").strip()
    return RunResult(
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
        extra={"task_state": outcome.get("task_state")},
    )


def build_engine(
    kind: str, model: str, base_url: str, error_rate: float, difficulty: dict[str, float]
) -> InferenceEngine:
    if kind == "mock":
        # Calibrated self-uncertainty + task-dependent difficulty: the model
        # knows when it is guessing, so adaptive escalation has a real signal.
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
    parser = argparse.ArgumentParser(description="ACH Phase 2 multi-agent experiment")
    parser.add_argument("--engine", choices=["mock", "ollama"], default="mock")
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--budget", type=float, default=50.0)
    parser.add_argument("--tasks", type=int, default=len(TASKS))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--ensemble-size", type=int, default=3)
    parser.add_argument("--difficulty", type=float, default=0.3,
                        help="solver error rate on easy tasks")
    parser.add_argument("--hard", type=float, default=0.85,
                        help="solver error rate on hard tasks")
    parser.add_argument("--hard-every", type=int, default=3,
                        help="mark every Nth task as hard")
    args = parser.parse_args()

    tasks = TASKS[: args.tasks]
    difficulty = build_difficulty(tasks, args.hard, args.hard_every)
    engine = build_engine(args.engine, args.model, args.base_url, args.difficulty, difficulty)

    estimator = SelfConsistencyEstimator(samples=3)
    policies = {
        "B: fixed-ens": AdaptivePolicy(
            always_spawn=True, escalation="ensemble", ensemble_size=args.ensemble_size
        ),
        "C: adapt-ens": AdaptivePolicy(
            uncertainty_threshold=args.threshold,
            estimator=estimator,
            escalation="ensemble",
            ensemble_size=args.ensemble_size,
        ),
        "D: adapt-critic": AdaptivePolicy(
            uncertainty_threshold=args.threshold, estimator=estimator
        ),
    }

    print(
        f"Engine: {engine.name}  |  budget/task: {args.budget}  |  "
        f"threshold: {args.threshold}  |  ensemble size: {args.ensemble_size}"
    )
    print(
        f"Difficulty: easy={args.difficulty} hard={args.hard} "
        f"(hard tasks: {len(difficulty)})"
    )
    print("=" * 112)

    def fresh_engine() -> InferenceEngine:
        return build_engine(args.engine, args.model, args.base_url, args.difficulty, difficulty)

    rows: list[RunResult] = []
    for goal, expected in tasks:
        # Fresh engine per (task, baseline): every baseline faces the same
        # solver errors on the same task, keeping the comparison fair.
        a = run_one_shot(fresh_engine(), goal, expected)
        rest = [
            run_harness(
                fresh_engine(),
                goal, expected, name=name, policy=policy, budget=args.budget,
            )
            for name, policy in policies.items()
        ]
        rows.extend([a, *rest])
        print(f"\nTask: {goal}   (expected: {expected})")
        for r in (a, *rest):
            print(
                f"  {r.name:<14} q={r.quality:.0f} cost={r.cost:7.2f} agents={r.num_agents} "
                f"ens={r.ensemble_spawned} critics={r.critics_spawned} "
                f"overrides={r.critic_overrides} eff={r.efficiency:7.3f}"
            )
            print(f"    answer: {r.answer[:100]}")

    print("\n" + "=" * 112)
    print("Summary")
    print(
        f"  {'baseline':<14} {'quality':>8} {'cost':>8} {'agents':>8} "
        f"{'ens':>5} {'critics':>8} {'efficiency':>11}"
    )
    for name in ("A: one-shot", *policies):
        subset = [r for r in rows if r.name == name]
        total_cost = sum(r.cost for r in subset)
        total_quality = sum(r.quality for r in subset)
        total_agents = sum(r.num_agents for r in subset)
        total_ens = sum(r.ensemble_spawned for r in subset)
        total_critics = sum(r.critics_spawned for r in subset)
        avg_eff = total_quality / total_cost if total_cost else float("inf")
        print(
            f"  {name:<14} {total_quality:8.2f} {total_cost:8.2f} {total_agents:8d} "
            f"{total_ens:5d} {total_critics:8d} {avg_eff:11.3f}"
        )


if __name__ == "__main__":
    main()
