"""Phase 5 experiment: decomposition and composition (Section 21).

Demonstrates hierarchical cognition on tasks that are structurally out of
reach for a single inference call. The base model solves one binary arithmetic
operation per call; a compound expression like "(17 * 23) + (46 * 13)" defeats
it. The Harness decomposes the task into atomic subtasks, assigns one agent
per subtask, and composes the partial results in a higher-level composer
agent (the merge of Section 21).

Baselines:

    A. One-shot LLM
    B. Harness without decomposition (single solver agent)
    C. Harness with decomposition (subtask agents + composer)

The expectation: A and B answer confidently but wrongly (they can only see
the first operation); C pays three inferences and gets it right. This is
Section 20 in practice: cognitive structure scales with task difficulty.

Run offline:

    python -m experiments.v4_decompose --engine mock

Against a local model, letting the model itself propose the subgoals:

    python -m experiments.v4_decompose --engine ollama --model llama3.2:3b --decomposer model
"""

from __future__ import annotations

import argparse
import time

from ach.core.decompose import ArithmeticDecomposer, ModelDecomposer
from ach.core.runtime import Runtime
from ach.core.task import make_task
from ach.inference.base import InferenceEngine
from ach.inference.llm import OllamaEngine
from ach.inference.mock import MockEngine
from experiments.v0_benchmark import RunResult, score

# Compound tasks: (goal, expected answer substring). Each needs two atomic
# operations plus a combine step.
COMPOUND_TASKS: list[tuple[str, str]] = [
    ("What is (17 * 23) + (46 * 13)? Reply with just the number.", "989"),
    ("What is (128 + 274) - (91 - 37)? Reply with just the number.", "348"),
    ("What is (15 * 12) + (1000 / 8)? Reply with just the number.", "305"),
    ("What is (237 + 585) - (704 - 259)? Reply with just the number.", "377"),
]


def run_one_shot(engine: InferenceEngine, goal: str, expected: str) -> RunResult:
    started = time.perf_counter()
    result = engine.infer(goal)
    latency_ms = (time.perf_counter() - started) * 1000.0
    answer = result.text.strip()
    return RunResult(
        name="A: one-shot",
        task=goal,
        answer=answer,
        quality=score(answer, expected),
        cost=result.stats.cost,
        tokens=result.stats.total_tokens,
        latency_ms=latency_ms,
        steps=1,
    )


def run_harness(
    engine: InferenceEngine,
    goal: str,
    expected: str,
    *,
    name: str,
    decomposer,
    budget: float,
) -> RunResult:
    task = make_task(goal, budget=budget)
    runtime = Runtime(engine, budget=budget, decomposer=decomposer)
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
        extra={
            "decomposed": outcome.get("decomposed", False),
            "subtasks": outcome.get("subtasks", 0),
            "task_state": outcome.get("task_state"),
        },
    )


def build_engine(kind: str, model: str, base_url: str) -> InferenceEngine:
    if kind == "mock":
        # No injected errors: the point is structural capability, not
        # uncertainty. The base solver simply cannot do compound arithmetic.
        return MockEngine(fixed_cost=1.0, seed=42)
    if kind == "ollama":
        return OllamaEngine(model=model, base_url=base_url, response_format="json")
    raise ValueError(f"unknown engine kind: {kind}")


def build_decomposer(kind: str, engine: InferenceEngine):
    """rule: deterministic arithmetic patterns (free).
    model: the engine proposes subgoals itself, with the rule decomposer as
    a free fallback so matching patterns spend no planning call."""
    if kind == "rule":
        return ArithmeticDecomposer()
    if kind == "model":
        return ModelDecomposer(engine, fallback=ArithmeticDecomposer())
    raise ValueError(f"unknown decomposer kind: {kind}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ACH Phase 5 decomposition experiment")
    parser.add_argument("--engine", choices=["mock", "ollama"], default="mock")
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--budget", type=float, default=50.0)
    parser.add_argument("--tasks", type=int, default=len(COMPOUND_TASKS))
    parser.add_argument(
        "--decomposer",
        choices=["rule", "model"],
        default="rule",
        help="rule: deterministic arithmetic patterns; model: the engine "
        "proposes subgoals (rules act as a free fallback)",
    )
    args = parser.parse_args()

    tasks = COMPOUND_TASKS[: args.tasks]
    decomposer = build_decomposer(
        args.decomposer, build_engine(args.engine, args.model, args.base_url)
    )

    print(
        f"Engine: {build_engine(args.engine, args.model, args.base_url).name}  |  "
        f"decomposer: {args.decomposer}  |  budget/task: {args.budget}"
    )
    print("=" * 100)

    rows: list[RunResult] = []
    for goal, expected in tasks:
        a = run_one_shot(build_engine(args.engine, args.model, args.base_url), goal, expected)
        b = run_harness(
            build_engine(args.engine, args.model, args.base_url),
            goal, expected, name="B: harness", decomposer=None, budget=args.budget,
        )
        c = run_harness(
            build_engine(args.engine, args.model, args.base_url),
            goal, expected, name="C: decompose", decomposer=decomposer, budget=args.budget,
        )
        rows.extend([a, b, c])
        print(f"\nTask: {goal}   (expected: {expected})")
        for r in (a, b, c):
            subtasks = r.extra.get("subtasks", 0)
            print(
                f"  {r.name:<14} q={r.quality:.0f} cost={r.cost:6.2f} agents={r.num_agents} "
                f"subtasks={subtasks} eff={r.efficiency:7.3f}"
            )
            print(f"    answer: {r.answer[:90]}")

    print("\n" + "=" * 100)
    print("Summary")
    print(f"  {'baseline':<14} {'quality':>8} {'cost':>8} {'efficiency':>11}")
    for name in ("A: one-shot", "B: harness", "C: decompose"):
        subset = [r for r in rows if r.name == name]
        total_cost = sum(r.cost for r in subset)
        total_quality = sum(r.quality for r in subset)
        avg_eff = total_quality / total_cost if total_cost else float("inf")
        print(f"  {name:<14} {total_quality:8.2f} {total_cost:8.2f} {avg_eff:11.3f}")


if __name__ == "__main__":
    main()
