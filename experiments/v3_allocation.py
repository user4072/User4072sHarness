"""Phase 4 experiment: budget-aware resource allocation (Section 18).

Demonstrates the scheduler's allocation rule: when the shared budget is scarce,
high-priority agents act first. Priority is measured uncertainty — an agent the
Harness has reason to doubt is worth more additional computation than one that
is already confident.

The setup isolates the effect. A population of agents shares one task, but only
one agent is *competent* (returns the correct answer); the rest stall with
CONTINUE. The competent agent is flagged with high uncertainty. The budget is
deliberately too small to let everyone run:

- Priority ON: the uncertain (competent) agent is scheduled first, spends one
  unit, and solves the task.
- Priority OFF: insertion order runs the confident-but-useless agents first,
  exhausts the budget on stalls, and the task is never solved.

This is Section 20 in miniature: the Harness spends the minimum computation
needed, and only where it is needed.

Run offline:

    python -m experiments.v3_allocation --engine mock
"""

from __future__ import annotations

import argparse
import json
import re
import time
from typing import Any

from ach.core.agent import Agent
from ach.core.runtime import Runtime
from ach.core.task import make_task
from ach.core.types import StepStats
from ach.inference.base import InferenceEngine, InferenceResult
from ach.scheduling.priority import uncertainty_priority
from experiments.v0_benchmark import TASKS, score


class MarkerEngine(InferenceEngine):
    """Answers correctly only for agents in ``competent``; others stall.

    The agent id is read back from the prompt ("You are agent <id>."), so one
    engine can serve the whole population with per-agent behavior.
    """

    name = "marker"

    def __init__(self, competent: set[str], answer: str):
        self.competent = competent
        self.answer = answer

    def infer(self, prompt, budget=None, response_format=None):
        match = re.search(r"You are agent (\S+?)\.", prompt)
        agent_id = match.group(1) if match else ""
        if agent_id in self.competent:
            text = json.dumps({"action": "ANSWER", "content": self.answer})
        else:
            text = json.dumps({"action": "CONTINUE"})
        return InferenceResult(text=text, stats=StepStats(total_tokens=1, cost=1.0))


def run_allocation(
    goal: str,
    expected: str,
    *,
    priority,
    budget: float,
    n_helpers: int,
) -> dict[str, Any]:
    engine = MarkerEngine(competent={"helper-2"}, answer=expected)
    runtime = Runtime(engine, budget=budget, priority=priority)
    # helper-2 is competent AND uncertain; the rest stall confidently.
    for index in range(1, n_helpers + 1):
        agent = Agent(id=f"helper-{index}", goal=goal, engine=engine)
        agent.state["uncertainty"] = 0.9 if index == 2 else 0.1 * index
        runtime.add_agent(agent)
    started = time.perf_counter()
    outcome = runtime.run(make_task(goal, budget=budget), max_steps=20)
    latency_ms = (time.perf_counter() - started) * 1000.0
    answer = (outcome.get("answer") or "").strip()
    return {
        "answer": answer,
        "quality": score(answer, expected),
        "cost": outcome.get("budget_spent", 0.0),
        "exhausted": outcome.get("budget_exhausted", False),
        "steps": outcome.get("steps", 0),
        "latency_ms": latency_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ACH Phase 4 allocation experiment")
    parser.add_argument("--budget", type=float, default=2.0,
                        help="total budget per task (deliberately scarce)")
    parser.add_argument("--helpers", type=int, default=4,
                        help="number of helper agents alongside agent-0")
    parser.add_argument("--tasks", type=int, default=len(TASKS))
    args = parser.parse_args()

    tasks = TASKS[: args.tasks]
    configs = {
        "priority-off": None,
        "priority-on": uncertainty_priority,
    }

    print(
        f"Engine: marker  |  budget/task: {args.budget} (scarce)  |  "
        f"helpers: {args.helpers}  |  competent agent: helper-2 (uncertain)"
    )
    print("=" * 90)

    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in configs}
    for goal, expected in tasks:
        print(f"\nTask: {goal}   (expected: {expected})")
        for name, priority in configs.items():
            result = run_allocation(
                goal, expected, priority=priority, budget=args.budget, n_helpers=args.helpers
            )
            rows[name].append(result)
            print(
                f"  {name:<14} q={result['quality']:.0f} cost={result['cost']:5.2f} "
                f"steps={result['steps']:2d} exhausted={str(result['exhausted']):<5} "
                f"answer={result['answer'][:40]!r}"
            )

    print("\n" + "=" * 90)
    print("Summary")
    print(f"  {'config':<14} {'quality':>8} {'cost':>8} {'solved':>8}")
    for name, subset in rows.items():
        total_quality = sum(r["quality"] for r in subset)
        total_cost = sum(r["cost"] for r in subset)
        solved = sum(1 for r in subset if r["quality"] > 0)
        print(f"  {name:<14} {total_quality:8.2f} {total_cost:8.2f} {solved:8d}")


if __name__ == "__main__":
    main()
