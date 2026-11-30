"""benchmark: Baseline A vs B vs C (Section 48 / Section 51).

Implements the "Minimal Viable Experiment":

    Fixed LLM + fixed total compute budget
    Compare:
        A. One-shot LLM
        B. Fixed pipeline (solver + critic, always)
        C. Adaptive Harness (critic only when measured uncertainty is high)

The key metric is Efficiency = TaskQuality / ComputeCost. The experiment tests
H1/H2: does adaptive organization (spawning a critic only under uncertainty)
preserve quality at lower cost than a fixed pipeline?

Uncertainty is a Harness-level signal. The cheap primary source is the model's
own calibrated self-report; when the model ignores the structured-output
protocol (--mock-mode silent), the Harness falls back to measuring uncertainty
itself via self-consistency sampling.

Run offline with the deterministic mock engine:

    python -m experiments.benchmark_abc --engine mock
    python -m experiments.benchmark_abc --engine mock --mock-mode silent

Or against a local Ollama model:

    python -m experiments.benchmark_abc --engine ollama --model llama3.2:3b

Or against any OpenAI-compatible endpoint (OpenAI, OpenRouter, Groq, vLLM,
LM Studio, llama.cpp server). The API key is read from OPENAI_API_KEY:

    python -m experiments.benchmark_abc --engine openai --model gpt-4o-mini
    python -m experiments.benchmark_abc --engine openai --model openai/gpt-4o-mini \
        --base-url https://openrouter.ai/api/v1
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
from ach.inference.openai_compat import OpenAICompatEngine

# Verifiable tasks: (goal, expected answer substring).
TASKS: list[tuple[str, str]] = [
    ("What is 17 * 23? Reply with just the number.", "391"),
    ("What is 128 + 274? Reply with just the number.", "402"),
    ("What is 91 - 37? Reply with just the number.", "54"),
    ("What is 15 * 12? Reply with just the number.", "180"),
    ("What is 1000 / 8? Reply with just the number.", "125"),
    ("What is 46 * 13? Reply with just the number.", "598"),
    ("What is 237 + 585? Reply with just the number.", "822"),
    ("What is 704 - 259? Reply with just the number.", "445"),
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
    critics_spawned: int = 0
    critic_overrides: int = 0
    ensemble_spawned: int = 0
    resamples: int = 0
    energy: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def efficiency(self) -> float:
        return self.quality / self.cost if self.cost > 0 else float("inf")


def score(answer: str, expected: str | None) -> float:
    """Quality: exact-substring match when an expected answer is known."""
    if not answer:
        return 0.0
    if expected is None:
        return 1.0
    return 1.0 if expected in answer else 0.0


def run_one_shot(engine: InferenceEngine, goal: str, expected: str | None) -> RunResult:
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
        # Section 19 energy for a bare call: cost plus one structural unit
        # (the single inference), with no measured uncertainty or messaging.
        energy=result.stats.cost + 1.0,
    )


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
        energy=outcome.get("energy", 0.0),
        extra={"task_state": outcome.get("task_state")},
    )


def build_difficulty(
    tasks: list[tuple[str, str]], hard: float, hard_every: int
) -> dict[str, float]:
    """Mark every ``hard_every``-th task as hard: task key -> error rate.

    Mixes easy and hard tasks so a single model is reliable on some inputs and
    unreliable on others — the regime where adaptive organization pays off.
    """
    difficulty: dict[str, float] = {}
    for index, (goal, _expected) in enumerate(tasks):
        if index % hard_every == 0:
            key = MockEngine.task_key_fn(goal)
            if key:
                difficulty[key] = hard
    return difficulty


def build_engine(
    kind: str,
    model: str,
    base_url: str,
    mock_mode: str,
    error_rate: float,
    difficulty: dict[str, float],
) -> InferenceEngine:
    if kind == "mock":
        # solver_error_rate is the easy-task error rate; ``difficulty`` raises
        # it for the hard tasks.
        #
        # calibrated: the model reports calibrated self-uncertainty alongside
        # each answer (cheap primary signal; the Harness pays nothing extra to
        # obtain it).
        #
        # silent: the model omits the uncertainty field entirely, simulating a
        # protocol-ignoring model; the Harness must measure uncertainty itself
        # via self-consistency sampling.
        if mock_mode == "calibrated":
            return MockEngine(
                fixed_cost=1.0,
                solver_error_rate=error_rate,
                difficulty=difficulty,
                uncertainty_mode="calibrated",
                seed=42,
            )
        if mock_mode == "silent":
            return MockEngine(
                fixed_cost=1.0,
                solver_uncertainty=None,
                solver_error_rate=error_rate,
                difficulty=difficulty,
                seed=42,
            )
        raise ValueError(f"unknown mock mode: {mock_mode}")
    if kind == "ollama":
        # Force JSON so the model complies with the decision protocol.
        return OllamaEngine(
            model=model,
            base_url=base_url or "http://localhost:11434",
            response_format="json",
        )
    if kind == "openai":
        # Any OpenAI-compatible endpoint (OpenAI, OpenRouter, Groq, vLLM, ...).
        # API key comes from the OPENAI_API_KEY environment variable.
        return OpenAICompatEngine(
            model=model,
            base_url=base_url or "https://api.openai.com/v1",
            response_format="json",
        )
    raise ValueError(f"unknown engine kind: {kind}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Harness v0 benchmark")
    parser.add_argument("--engine", choices=["mock", "ollama", "openai"], default="mock")
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument(
        "--base-url",
        default=None,
        help="endpoint override (defaults: ollama http://localhost:11434, "
        "openai https://api.openai.com/v1)",
    )
    parser.add_argument("--budget", type=float, default=50.0)
    parser.add_argument("--tasks", type=int, default=len(TASKS))
    parser.add_argument(
        "--mock-mode",
        choices=["calibrated", "silent"],
        default="calibrated",
        help="mock engine uncertainty regime: calibrated self-report or silent "
        "(protocol-ignoring, forces self-consistency measurement)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="uncertainty threshold for spawning a critic (adaptive policy)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=3,
        help="self-consistency samples used when the model reports no uncertainty",
    )
    parser.add_argument(
        "--difficulty",
        type=float,
        default=0.3,
        help="solver error rate on easy tasks",
    )
    parser.add_argument(
        "--hard",
        type=float,
        default=0.85,
        help="solver error rate on hard tasks",
    )
    parser.add_argument(
        "--hard-every",
        type=int,
        default=3,
        help="mark every Nth task as hard",
    )
    args = parser.parse_args()

    tasks = TASKS[: args.tasks]
    difficulty = build_difficulty(tasks, args.hard, args.hard_every)
    engine = build_engine(
        args.engine, args.model, args.base_url, args.mock_mode, args.difficulty, difficulty
    )

    estimator = SelfConsistencyEstimator(samples=args.samples)
    fixed_policy = AdaptivePolicy(always_spawn=True)  # verify every answer
    adaptive_policy = AdaptivePolicy(
        uncertainty_threshold=args.threshold, estimator=estimator
    )

    mode = args.mock_mode if args.engine == "mock" else "-"
    print(
        f"Engine: {engine.name}  |  mode: {mode}  |  budget/task: {args.budget}  |  "
        f"threshold: {args.threshold}  |  samples: {args.samples}"
    )
    print(
        f"Difficulty: easy={args.difficulty} hard={args.hard} "
        f"(hard tasks: {len(difficulty)})"
    )
    print("=" * 108)

    def fresh_engine() -> InferenceEngine:
        return build_engine(
            args.engine, args.model, args.base_url, args.mock_mode, args.difficulty, difficulty
        )

    rows: list[RunResult] = []
    for goal, expected in tasks:
        # Fresh engine per (task, baseline): every baseline faces the same
        # solver errors on the same task, keeping the comparison fair.
        a = run_one_shot(fresh_engine(), goal, expected)
        b = run_harness(
            fresh_engine(), goal, expected, name="B: fixed", policy=fixed_policy, budget=args.budget,
        )
        c = run_harness(
            fresh_engine(), goal, expected, name="C: adaptive", policy=adaptive_policy, budget=args.budget,
        )
        rows.extend([a, b, c])
        print(f"\nTask: {goal}   (expected: {expected})")
        for r in (a, b, c):
            print(
                f"  {r.name:<12} q={r.quality:.0f} cost={r.cost:7.2f} tokens={r.tokens:6d} "
                f"steps={r.steps:2d} agents={r.num_agents} critics={r.critics_spawned} "
                f"resamples={r.resamples} overrides={r.critic_overrides} eff={r.efficiency:7.3f}"
            )
            print(f"    answer: {r.answer[:110]}")

    print("\n" + "=" * 108)
    print("Summary")
    header = (
        f"  {'baseline':<12} {'quality':>8} {'cost':>8} {'tokens':>8} "
        f"{'critics':>8} {'resamples':>10} {'energy':>8} {'efficiency':>11}"
    )
    print(header)
    for name in ("A: one-shot", "B: fixed", "C: adaptive"):
        subset = [r for r in rows if r.name == name]
        total_cost = sum(r.cost for r in subset)
        total_quality = sum(r.quality for r in subset)
        total_tokens = sum(r.tokens for r in subset)
        total_critics = sum(r.critics_spawned for r in subset)
        total_resamples = sum(r.resamples for r in subset)
        total_energy = sum(r.energy for r in subset)
        avg_eff = total_quality / total_cost if total_cost else float("inf")
        print(
            f"  {name:<12} {total_quality:8.2f} {total_cost:8.2f} {total_tokens:8d} "
            f"{total_critics:8d} {total_resamples:10d} {total_energy:8.2f} {avg_eff:11.3f}"
        )


if __name__ == "__main__":
    main()
