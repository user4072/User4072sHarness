"""V14: topology states — the organization as an adaptive state machine.

The Harness's organization is usually an implicit side effect of escalation
decisions. This experiment makes it explicit (Section 8): a run is a *path*
through named topology states —

    solo -> probe -> critic -> ensemble -> ensemble_verified -> decomposition

— where every transition is adaptive (driven by measured uncertainty, vote
margins, and the critic's own doubt), incremental (structure only grows, one
topology into the next), and budget-guarded (Section 17: the topology never
grows beyond what the task can afford).

Baselines (Section 48), all on the same deterministic mock stream with a mix
of easy and hard tasks:

    A. one-shot
    B. fixed pipeline (always verify)
    C. adaptive Harness (uncertainty-gated)
    D. adaptive Harness + topology state machine
       (topology_states=True, topology_climb=True)

The experiment then tests the topology form of minimum-necessary cognition
(Section 20): easy tasks should resolve low on the ladder, hard tasks should
climb it — the depth of D's path must track difficulty. A second pass runs C
and D under a scarce budget to show the budget guard: D refuses to start a
verification it cannot pay for and resolves with the answer in hand.

Run offline with the deterministic mock engine:

    python -m experiments.v14_topology_states
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ach.core.runtime import AdaptivePolicy, Runtime
from ach.core.task import make_task
from ach.inference.base import InferenceEngine
from ach.inference.mock import MockEngine

# The same verifiable stream as v0: (goal, expected answer substring).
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
    hard: bool = False
    answer: str = ""
    quality: float = 0.0
    cost: float = 0.0
    critics: int = 0
    resamples: int = 0
    topology: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def path(self) -> str:
        if not self.topology:
            return "-"
        return " -> ".join(self.topology["path"])

    @property
    def level(self) -> int:
        return self.topology["level"] if self.topology else 0


def score(answer: str, expected: str) -> float:
    return 1.0 if expected in answer else 0.0


def build_engine(difficulty: dict[str, float], seed: int = 42) -> InferenceEngine:
    return MockEngine(
        fixed_cost=1.0,
        solver_error_rate=0.3,
        difficulty=difficulty,
        uncertainty_mode="calibrated",
        seed=seed,
    )


def build_difficulty(tasks: list[tuple[str, str]], hard: float, hard_every: int):
    difficulty: dict[str, float] = {}
    for index, (goal, _expected) in enumerate(tasks):
        if index % hard_every == 0:
            key = MockEngine.task_key_fn(goal)
            if key:
                difficulty[key] = hard
    return difficulty


def run_one_shot(engine: InferenceEngine, goal: str, expected: str, hard: bool) -> RunResult:
    result = engine.infer(goal)
    answer = result.text.strip()
    return RunResult(
        name="A: one-shot", task=goal, hard=hard, answer=answer,
        quality=score(answer, expected), cost=result.stats.cost,
    )


def run_harness(
    engine: InferenceEngine,
    goal: str,
    expected: str,
    hard: bool,
    *,
    name: str,
    policy: AdaptivePolicy,
    budget: float,
    topology_states: bool = False,
    topology_climb: bool = False,
) -> RunResult:
    task = make_task(goal, budget=budget)
    runtime = Runtime(
        engine,
        budget=budget,
        policy=policy,
        topology_states=topology_states,
        topology_climb=topology_climb,
    )
    outcome = runtime.run(task, max_steps=20)
    answer = (outcome.get("answer") or "").strip()
    return RunResult(
        name=name,
        task=goal,
        hard=hard,
        answer=answer,
        quality=score(answer, expected),
        cost=outcome.get("budget_spent", 0.0),
        critics=outcome.get("critics_spawned", 0),
        resamples=outcome.get("resamples", 0),
        topology=outcome.get("topology"),
    )


def summarize(rows: list[RunResult]) -> None:
    print(f"  {'baseline':<22} {'quality':>8} {'cost':>8} {'critics':>8} {'efficiency':>11}")
    for name in ("A: one-shot", "B: fixed", "C: adaptive", "D: topology-states"):
        subset = [r for r in rows if r.name == name]
        if not subset:
            continue
        quality = sum(r.quality for r in subset)
        cost = sum(r.cost for r in subset)
        critics = sum(r.critics for r in subset)
        efficiency = quality / cost if cost else float("inf")
        print(f"  {name:<22} {quality:8.2f} {cost:8.2f} {critics:8d} {efficiency:11.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ACH v14 topology states")
    parser.add_argument("--budget", type=float, default=50.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--hard", type=float, default=0.85)
    parser.add_argument("--hard-every", type=int, default=3)
    parser.add_argument(
        "--scarce-budget",
        type=float,
        default=1.15,
        help="per-task budget for the budget-guard pass",
    )
    args = parser.parse_args()

    difficulty = build_difficulty(TASKS, args.hard, args.hard_every)
    fixed_policy = AdaptivePolicy(always_spawn=True)
    adaptive_policy = AdaptivePolicy(uncertainty_threshold=args.threshold)

    print(
        f"Engine: mock (calibrated)  |  budget/task: {args.budget}  |  "
        f"threshold: {args.threshold}  |  hard tasks: {len(difficulty)}"
    )
    print("=" * 100)

    rows: list[RunResult] = []
    for index, (goal, expected) in enumerate(TASKS):
        hard = index % args.hard_every == 0
        a = run_one_shot(build_engine(difficulty), goal, expected, hard)
        b = run_harness(
            build_engine(difficulty), goal, expected, hard,
            name="B: fixed", policy=fixed_policy, budget=args.budget,
        )
        c = run_harness(
            build_engine(difficulty), goal, expected, hard,
            name="C: adaptive", policy=adaptive_policy, budget=args.budget,
        )
        d = run_harness(
            build_engine(difficulty), goal, expected, hard,
            name="D: topology-states", policy=adaptive_policy, budget=args.budget,
            topology_states=True, topology_climb=True,
        )
        rows.extend([a, b, c, d])
        print(f"\nTask: {goal}   (expected: {expected}, {'HARD' if hard else 'easy'})")
        for r in (a, b, c):
            print(
                f"  {r.name:<22} q={r.quality:.0f} cost={r.cost:6.2f} "
                f"critics={r.critics} resamples={r.resamples}   {r.answer[:60]}"
            )
        print(
            f"  {d.name:<22} q={d.quality:.0f} cost={d.cost:6.2f} "
            f"critics={d.critics}   path: {d.path}   {d.answer[:40]}"
        )

    print("\n" + "=" * 100)
    print("Summary")
    summarize(rows)

    # -- topology analysis: does depth track difficulty? (Section 20) ----
    d_rows = [r for r in rows if r.name == "D: topology-states"]
    easy_levels = [r.level for r in d_rows if not r.hard]
    hard_levels = [r.level for r in d_rows if r.hard]
    reasons = Counter(
        t["reason"]
        for r in d_rows
        if r.topology
        for t in r.topology["transitions"]
    )
    climbs = sum(
        1
        for r in d_rows
        if r.topology
        for t in r.topology["transitions"]
        if t["reason"] == "critic doubt"
    )
    print("\nTopology analysis (baseline D)")
    print(f"  easy tasks mean final level: {sum(easy_levels) / len(easy_levels):.2f}")
    print(f"  hard tasks mean final level: {sum(hard_levels) / len(hard_levels):.2f}")
    print(
        "  depth scales with difficulty: "
        f"{sum(easy_levels) / len(easy_levels) <= sum(hard_levels) / len(hard_levels)}"
    )
    print(f"  transition reasons: {dict(reasons)}")
    print(
        f"  critic-doubt climbs: {climbs} (the mock critic reports no "
        "uncertainty; the climb path is covered by unit tests)"
    )

    # -- budget guard pass (Section 17) ----------------------------------
    print("\n" + "=" * 100)
    print(f"Budget-guard pass (budget/task = {args.scarce_budget})")
    scarce: list[RunResult] = []
    for index, (goal, expected) in enumerate(TASKS):
        hard = index % args.hard_every == 0
        c = run_harness(
            build_engine(difficulty), goal, expected, hard,
            name="C: adaptive", policy=adaptive_policy, budget=args.scarce_budget,
        )
        d = run_harness(
            build_engine(difficulty), goal, expected, hard,
            name="D: topology-states", policy=adaptive_policy,
            budget=args.scarce_budget, topology_states=True, topology_climb=True,
        )
        scarce.extend([c, d])
        guarded = d.topology["budget_guarded"] if d.topology else 0
        marker = "  [budget guard]" if guarded else ""
        print(
            f"  {goal[:34]:<36} C: q={c.quality:.0f} cost={c.cost:5.2f} | "
            f"D: q={d.quality:.0f} cost={d.cost:5.2f} path={d.path}{marker}"
        )
    guarded_total = sum(
        r.topology["budget_guarded"] for r in scarce
        if r.name == "D: topology-states" and r.topology
    )
    d_scarce = [r for r in scarce if r.name == "D: topology-states"]
    c_scarce = [r for r in scarce if r.name == "C: adaptive"]
    print(
        f"\n  D budget-guarded escalations: {guarded_total}  "
        f"(D quality {sum(r.quality for r in d_scarce):.0f}/{len(d_scarce)}, "
        f"C quality {sum(r.quality for r in c_scarce):.0f}/{len(c_scarce)})"
    )
    print(
        "  The guard refuses verification the task cannot afford and resolves\n"
        "  with the answer in hand. Against the mock, a partially-funded\n"
        "  critic still succeeds (the mock ignores budget), so C can out-earn\n"
        "  D here; against real models an unaffordable step is a truncated,\n"
        "  unreliable verification — the guard spends nothing on it."
    )


if __name__ == "__main__":
    main()
