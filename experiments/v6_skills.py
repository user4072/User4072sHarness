"""Phase 7 experiment: skill consolidation (Sections 14-16, 51).

"Then test whether the system improves further after seeing repeated tasks."

The same task stream runs three times. The consolidating Harness watches its
own answers: after a task produces the same answer twice, the result is
compiled into a cached skill, and later occurrences are answered from the
skill library at a fraction of an inference cost (Section 16's cost-aware
hierarchy: cached skill before engine call).

Configurations:

    no-skills:      every run pays full inference cost
    consolidating:  repeated tasks answered from the skill cache (cost 0.1)

The expectation: passes 1-2 pay inference while skills form; pass 3 runs
almost entirely from cache, so total cost drops at equal quality.

Run offline:

    python -m experiments.v6_skills --engine mock
"""

from __future__ import annotations

import argparse

from ach.core.runtime import Runtime
from ach.core.task import make_task
from ach.inference.base import InferenceEngine
from ach.inference.llm import OllamaEngine
from ach.inference.mock import MockEngine
from ach.skills.consolidation import SkillConsolidator
from ach.skills.skill import SkillLibrary
from experiments.v0_benchmark import TASKS, score


def build_engine(kind: str, model: str, base_url: str) -> InferenceEngine:
    if kind == "mock":
        # No injected errors: this experiment isolates the cost effect of
        # consolidation, not verification.
        return MockEngine(fixed_cost=1.0, seed=42)
    if kind == "ollama":
        return OllamaEngine(model=model, base_url=base_url, response_format="json")
    raise ValueError(f"unknown engine kind: {kind}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ACH Phase 7 skill-consolidation experiment")
    parser.add_argument("--engine", choices=["mock", "ollama"], default="mock")
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--budget", type=float, default=50.0)
    parser.add_argument("--tasks", type=int, default=len(TASKS))
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--min-repeats", type=int, default=2)
    parser.add_argument("--skill-cost", type=float, default=0.1)
    args = parser.parse_args()

    tasks = TASKS[: args.tasks]
    library = SkillLibrary()
    consolidator = SkillConsolidator(library, min_repeats=args.min_repeats)

    print(
        f"Engine: {build_engine(args.engine, args.model, args.base_url).name}  |  "
        f"passes: {args.passes}  |  min repeats: {args.min_repeats}  |  "
        f"skill cost: {args.skill_cost}"
    )
    print("=" * 92)

    baseline_cost = baseline_quality = 0.0
    skill_cost_total = skill_quality_total = 0.0
    pass_stats: list[tuple[float, float, int]] = []

    for pass_index in range(1, args.passes + 1):
        pass_cost = 0.0
        pass_quality = 0.0
        hits = 0
        for goal, expected in tasks:
            # Baseline: no consolidation, full inference every time.
            base_engine = build_engine(args.engine, args.model, args.base_url)
            base_outcome = Runtime(base_engine, budget=args.budget).run(
                make_task(goal, budget=args.budget), max_steps=20
            )
            base_answer = (base_outcome.get("answer") or "").strip()
            baseline_cost += base_outcome.get("budget_spent", 0.0)
            baseline_quality += score(base_answer, expected)

            # Consolidating Harness: shared library across passes.
            engine = build_engine(args.engine, args.model, args.base_url)
            outcome = Runtime(
                engine, budget=args.budget, consolidator=consolidator, skill_cost=args.skill_cost
            ).run(make_task(goal, budget=args.budget), max_steps=20)
            answer = (outcome.get("answer") or "").strip()
            quality = score(answer, expected)
            cost = outcome.get("budget_spent", 0.0)
            skill_cost_total += cost
            skill_quality_total += quality
            pass_cost += cost
            pass_quality += quality
            if outcome.get("skill_used"):
                hits += 1
                consolidator.record_use(goal, outcome["skill_used"], success=quality > 0)
        # Demote any cached skill that has started failing so it can
        # re-consolidate around a stable answer (Section 13 memory pressure).
        demoted = consolidator.prune()
        pass_stats.append((pass_cost, pass_quality, hits))
        print(
            f"  pass {pass_index}: cost={pass_cost:6.2f} quality={pass_quality:4.1f} "
            f"skill hits={hits}/{len(tasks)} library={len(library.all())}"
            + (f" demoted={len(demoted)}" if demoted else "")
        )

    base_eff = baseline_quality / baseline_cost if baseline_cost else float("inf")
    skill_eff = skill_quality_total / skill_cost_total if skill_cost_total else float("inf")
    print("\n" + "=" * 92)
    print("Summary")
    print(f"  {'config':<16} {'quality':>8} {'cost':>8} {'efficiency':>11}")
    print(f"  {'no-skills':<16} {baseline_quality:8.2f} {baseline_cost:8.2f} {base_eff:11.3f}")
    print(f"  {'consolidating':<16} {skill_quality_total:8.2f} {skill_cost_total:8.2f} {skill_eff:11.3f}")
    print(f"\n  skills compiled: {len(library.all())}")
    for skill in library.all():
        print(
            f"    {skill.id}: uses={skill.uses} success_rate={skill.success_rate:.2f} "
            f"answer={skill.spec.get('cached_answer', '')!r}"
        )


if __name__ == "__main__":
    main()
