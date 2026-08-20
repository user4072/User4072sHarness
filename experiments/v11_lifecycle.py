"""Phase 11 experiment: agent death is a feature (Section 27).

A population shares one task: the primary solver needs a few steps to reach
the answer, while three helper agents stall forever (CONTINUE without
progress). Without a lifecycle policy the stalled helpers keep spending
budget every round until the pool runs dry. With Section 27's termination
criteria enabled, the Harness reaps them for low expected utility, spends
the minimum necessary computation (Section 20), and still completes the
task.

Configurations:

    no-lifecycle:  stalled helpers consume budget every round
    lifecycle:     max_stall=2 — helpers die of low utility after two
                   unproductive steps; the death log records every
                   termination and its reason

Run offline:

    python -m experiments.v11_lifecycle
"""

from __future__ import annotations

import argparse
import json
import re

from ach.core.agent import Agent
from ach.core.lifecycle import LifecyclePolicy
from ach.core.runtime import Runtime
from ach.core.task import make_task
from ach.core.types import StepStats
from ach.inference.base import InferenceEngine, InferenceResult
from experiments.v0_benchmark import TASKS, score


class StallEngine(InferenceEngine):
    """agent-0 answers after ``stalls`` calls; every other agent stalls."""

    name = "stall"

    def __init__(self, answer: str, stalls: int = 2):
        self.answer = answer
        self.stalls = stalls
        self.calls: dict[str, int] = {}

    def infer(self, prompt, budget=None, response_format=None):
        match = re.search(r"You are agent (\S+?)\.", prompt)
        agent_id = match.group(1) if match else ""
        self.calls[agent_id] = self.calls.get(agent_id, 0) + 1
        if agent_id == "agent-0" and self.calls[agent_id] > self.stalls:
            text = json.dumps({"action": "ANSWER", "content": self.answer})
        else:
            text = json.dumps({"action": "CONTINUE"})
        return InferenceResult(text=text, stats=StepStats(total_tokens=1, cost=1.0))


def run_task(goal: str, expected: str, *, lifecycle: LifecyclePolicy | None, helpers: int):
    engine = StallEngine(answer=expected, stalls=5)
    runtime = Runtime(engine, budget=40.0, lifecycle=lifecycle)
    for index in range(1, helpers + 1):
        runtime.add_agent(
            Agent(id=f"helper-{index}", goal=f"assist with: {goal}", engine=engine)
        )
    outcome = runtime.run(make_task(goal, budget=40.0), max_steps=40)
    answer = (outcome.get("answer") or "").strip()
    return {
        "quality": score(answer, expected),
        "cost": outcome.get("budget_spent", 0.0),
        "deaths": outcome.get("deaths", 0),
        "death_log": outcome.get("death_log", []),
        "task_state": outcome.get("task_state"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ACH Section 27 agent-death experiment")
    _ = parser.add_argument("--tasks", type=int, default=len(TASKS))
    _ = parser.add_argument("--helpers", type=int, default=3)
    _ = parser.add_argument("--max-stall", type=int, default=2)
    args = parser.parse_args()

    tasks = TASKS[: args.tasks]
    configs = {
        "no-lifecycle": None,
        f"lifecycle(max_stall={args.max_stall})": LifecyclePolicy(max_stall=args.max_stall),
    }

    print(
        f"Engine: stall (solver answers after 5 steps, helpers stall forever)  |  "
        f"helpers: {args.helpers}  |  tasks: {len(tasks)}"
    )
    print("=" * 92)

    totals = {name: {"quality": 0.0, "cost": 0.0, "deaths": 0} for name in configs}
    for goal, expected in tasks:
        print(f"\nTask: {goal}   (expected: {expected})")
        for name, lifecycle in configs.items():
            result = run_task(goal, expected, lifecycle=lifecycle, helpers=args.helpers)
            totals[name]["quality"] += result["quality"]
            totals[name]["cost"] += result["cost"]
            totals[name]["deaths"] += result["deaths"]
            reasons = {}
            for agent_id, reason in result["death_log"]:
                reasons.setdefault(reason, []).append(agent_id)
            detail = "; ".join(
                f"{reason}: {', '.join(sorted(ids))}" for reason, ids in sorted(reasons.items())
            )
            print(
                f"  {name:<26} q={result['quality']:.0f} cost={result['cost']:6.2f} "
                f"deaths={result['deaths']}  {detail}"
            )

    print("\n" + "=" * 92)
    print("Summary")
    print(f"  {'config':<26} {'quality':>8} {'cost':>8} {'deaths':>8}")
    for name, stats in totals.items():
        print(
            f"  {name:<26} {stats['quality']:8.2f} {stats['cost']:8.2f} {stats['deaths']:8d}"
        )


if __name__ == "__main__":
    main()
