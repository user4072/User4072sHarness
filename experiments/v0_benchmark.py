"""V0 benchmark: Baseline A (one-shot) vs. Baseline D (Adaptive Harness).

Implements the "Minimal Viable Experiment" from Section 51 of the spec:

    Fixed LLM + fixed total compute budget
    Compare:
        A. One-shot LLM
        D. Adaptive Harness

The key metric is Efficiency = TaskQuality / ComputeCost.

Run with the deterministic mock engine (offline, no model needed):

    python -m experiments.v0_benchmark --engine mock

Or against a local Ollama model:

    python -m experiments.v0_benchmark --engine ollama --model llama3.2:3b
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from typing import Any

from ach.core.runtime import Runtime
from ach.core.task import make_task
from ach.inference.base import InferenceEngine
from ach.inference.mock import MockEngine
from ach.inference.llm import OllamaEngine


# A small set of tasks where computation structure matters.
TASKS: list[str] = [
    "What is 17 * 23?",
    "List three prime numbers greater than 10.",
    "Summarize the concept of coarse-graining in one sentence.",
    "If a train travels 120 km in 2 hours, what is its average speed?",
    "Name two programming languages commonly used for data science.",
]


@dataclass
class RunResult:
    name: str
    task: str
    answer: str = ""
    quality: float = 0.0
    cost: float = 0.0
    tokens: int = 0
    latency_ms: float = 0.0
    steps: int = 0
    num_agents: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def efficiency(self) -> float:
        return self.quality / self.cost if self.cost > 0 else float("inf")


def run_baseline_a(engine: InferenceEngine, task_goal: str) -> RunResult:
    """Baseline A: a single direct inference call."""
    started = time.perf_counter()
    result = engine.infer(task_goal)
    latency_ms = (time.perf_counter() - started) * 1000.0
    answer = result.text.strip()
    return RunResult(
        name="A: one-shot",
        task=task_goal,
        answer=answer,
        quality=1.0 if answer else 0.0,
        cost=result.stats.cost,
        tokens=result.stats.total_tokens,
        latency_ms=latency_ms,
        steps=1,
        num_agents=0,
    )


def run_baseline_d(engine: InferenceEngine, task_goal: str, budget: float) -> RunResult:
    """Baseline D: the Adaptive Harness runtime."""
    task = make_task(task_goal, budget=budget)
    runtime = Runtime(engine, budget=budget)
    started = time.perf_counter()
    outcome = runtime.run(task, max_steps=20)
    latency_ms = (time.perf_counter() - started) * 1000.0
    answer = (outcome.get("answer") or "").strip()
    return RunResult(
        name="D: harness",
        task=task_goal,
        answer=answer,
        quality=1.0 if answer else 0.0,
        cost=outcome.get("budget_spent", 0.0),
        tokens=outcome.get("total_tokens", 0),
        latency_ms=latency_ms,
        steps=outcome.get("steps", 0),
        num_agents=outcome.get("num_agents", 0),
        extra={"task_state": outcome.get("task_state")},
    )


def build_engine(kind: str, model: str, base_url: str) -> InferenceEngine:
    if kind == "mock":
        return MockEngine(fixed_cost=1.0)
    if kind == "ollama":
        return OllamaEngine(model=model, base_url=base_url)
    raise ValueError(f"unknown engine kind: {kind}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ACH v0 benchmark")
    parser.add_argument("--engine", choices=["mock", "ollama"], default="mock")
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--budget", type=float, default=50.0)
    parser.add_argument("--tasks", type=int, default=len(TASKS))
    args = parser.parse_args()

    engine = build_engine(args.engine, args.model, args.base_url)
    tasks = TASKS[: args.tasks]

    print(f"Engine: {engine.name}  |  budget per task: {args.budget}")
    print("=" * 78)

    rows: list[RunResult] = []
    for goal in tasks:
        a = run_baseline_a(engine, goal)
        d = run_baseline_d(engine, goal, args.budget)
        rows.extend([a, d])
        print(f"\nTask: {goal}")
        for r in (a, d):
            print(
                f"  {r.name:<14} quality={r.quality:.2f} cost={r.cost:8.2f} "
                f"tokens={r.tokens:6d} steps={r.steps:2d} agents={r.num_agents} "
                f"eff={r.efficiency:8.3f}"
            )
            print(f"    answer: {r.answer[:120]}")

    print("\n" + "=" * 78)
    print("Summary")
    for name in ("A: one-shot", "D: harness"):
        subset = [r for r in rows if r.name == name]
        total_cost = sum(r.cost for r in subset)
        total_quality = sum(r.quality for r in subset)
        total_tokens = sum(r.tokens for r in subset)
        avg_eff = total_quality / total_cost if total_cost else float("inf")
        print(
            f"  {name:<14} quality={total_quality:.2f} cost={total_cost:8.2f} "
            f"tokens={total_tokens:6d} efficiency={avg_eff:8.3f}"
        )


if __name__ == "__main__":
    main()
