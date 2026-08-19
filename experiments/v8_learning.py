"""Phase 9 experiment: runtime learning over organization (Section 49).

The Harness searches over its own organizational configurations — escalation
threshold x mechanism — evaluates each on a training stream, keeps the most
efficient, persists it to disk, then loads and applies it on an evaluation
pass without re-learning.

The regime is deliberately miscalibrated (flat uncertainty reports), so no
single hand-picked threshold is obviously right: the learner must discover it
from experience.

Run offline:

    python -m experiments.v8_learning --engine mock
"""

from __future__ import annotations

import argparse
import tempfile

from ach.core.runtime import AdaptivePolicy, Runtime
from ach.core.task import make_task
from ach.inference.base import InferenceEngine
from ach.inference.llm import OllamaEngine
from ach.inference.mock import MockEngine
from ach.learning.policy_learner import PolicyLearner, load_policy, save_policy
from experiments.v0_benchmark import TASKS, build_difficulty, score


def build_engine(
    kind: str, model: str, base_url: str, error_rate: float, difficulty: dict[str, float]
) -> InferenceEngine:
    if kind == "mock":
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


def make_run_stream(args, tasks, difficulty):
    def run_stream(policy):
        pairs = []
        for goal, expected in tasks:
            engine = build_engine(args.engine, args.model, args.base_url, args.difficulty, difficulty)
            runtime = Runtime(engine, budget=args.budget, policy=policy)
            outcome = runtime.run(make_task(goal, budget=args.budget), max_steps=20)
            answer = (outcome.get("answer") or "").strip()
            pairs.append((outcome, score(answer, expected)))
        return pairs

    return run_stream


def summarize(pairs) -> tuple[float, float, float]:
    quality = sum(q for _o, q in pairs)
    cost = sum(o.get("budget_spent", 0.0) for o, _q in pairs)
    efficiency = quality / cost if cost else float("inf")
    return quality, cost, efficiency


def main() -> None:
    parser = argparse.ArgumentParser(description="ACH Phase 9 runtime-learning experiment")
    parser.add_argument("--engine", choices=["mock", "ollama"], default="mock")
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--budget", type=float, default=50.0)
    parser.add_argument("--tasks", type=int, default=len(TASKS))
    parser.add_argument("--difficulty", type=float, default=0.1)
    parser.add_argument("--hard", type=float, default=0.85)
    parser.add_argument("--hard-every", type=int, default=3)
    parser.add_argument("--save", default=None, help="persist the learned policy to this path")
    args = parser.parse_args()

    tasks = TASKS[: args.tasks]
    difficulty = build_difficulty(tasks, args.hard, args.hard_every)
    run_stream = make_run_stream(args, tasks, difficulty)

    print(
        f"Engine: {build_engine(args.engine, args.model, args.base_url, args.difficulty, difficulty).name}  |  "
        f"flat (miscalibrated) uncertainty  |  easy={args.difficulty} hard={args.hard}  |  "
        f"hard tasks: {len(difficulty)}"
    )
    print("=" * 92)

    # Baseline: the naive default policy.
    default_quality, default_cost, default_eff = summarize(
        run_stream(AdaptivePolicy(uncertainty_threshold=0.5))
    )
    print(f"\nDefault policy (threshold=0.50, critic):")
    print(
        f"  quality={default_quality:.2f} cost={default_cost:.2f} "
        f"efficiency={default_eff:.3f}"
    )

    # Learn: search threshold x mechanism on the training stream.
    learner = PolicyLearner()
    print("\nSearching organizational configurations...")
    learner.evaluate(run_stream)
    for (threshold, mechanism), (quality, cost, efficiency) in sorted(learner.results.items()):
        print(
            f"  threshold={threshold:.2f} mechanism={mechanism:<9} "
            f"quality={quality:5.2f} cost={cost:6.2f} efficiency={efficiency:6.3f}"
        )
    learned = learner.learn(run_stream)
    print(
        f"\nLearned policy: threshold={learned.threshold:.2f} "
        f"mechanism={learned.mechanism} "
        f"(training efficiency={learned.training_efficiency:.3f})"
    )

    # Persist, then reload to prove the knowledge survives a fresh session.
    path = args.save or tempfile.mktemp(suffix=".json", prefix="ach_learned_policy_")
    save_policy(learned, path)
    reloaded = load_policy(path)
    print(f"Persisted to {path} and reloaded: threshold={reloaded.threshold:.2f} mechanism={reloaded.mechanism}")

    # Evaluate the loaded policy on a fresh pass.
    eval_quality, eval_cost, eval_eff = summarize(
        run_stream(reloaded.to_adaptive_policy())
    )

    print("\n" + "=" * 92)
    print("Summary")
    print(f"  {'policy':<26} {'quality':>8} {'cost':>8} {'efficiency':>11}")
    print(f"  {'default (0.50, critic)':<26} {default_quality:8.2f} {default_cost:8.2f} {default_eff:11.3f}")
    print(
        f"  {f'learned ({reloaded.threshold:.2f}, {reloaded.mechanism})':<26} "
        f"{eval_quality:8.2f} {eval_cost:8.2f} {eval_eff:11.3f}"
    )


if __name__ == "__main__":
    main()
