"""Phase 7 tests: skill consolidation (Sections 14-16)."""

from __future__ import annotations

import pytest

from ach.core.runtime import Runtime
from ach.core.task import make_task
from ach.core.types import StepStats
from ach.inference.base import InferenceEngine, InferenceResult
from ach.skills.consolidation import SkillConsolidator
from ach.skills.skill import SkillLibrary

GOAL = "What is 2 + 2? Reply with just the number."
ANSWER = '{"action": "ANSWER", "content": "4"}'


class CountingEngine(InferenceEngine):
    """Returns a fixed answer and counts how often it was invoked."""

    name = "counting"

    def __init__(self, answer: str = ANSWER):
        self.answer = answer
        self.calls = 0

    def infer(self, prompt, budget=None, response_format=None):
        self.calls += 1
        return InferenceResult(text=self.answer, stats=StepStats(total_tokens=1, cost=1.0))


# -- Consolidator mechanics ----------------------------------------------------


def test_promotion_after_agreeing_repeats():
    library = SkillLibrary()
    consolidator = SkillConsolidator(library, min_repeats=2)

    assert consolidator.record(GOAL, "4") is None  # first sighting
    skill = consolidator.record(GOAL, "4")  # second, agreeing
    assert skill is not None
    assert skill.spec["cached_answer"] == "4"
    assert consolidator.lookup(GOAL) is skill


def test_no_promotion_on_disagreement():
    library = SkillLibrary()
    consolidator = SkillConsolidator(library, min_repeats=2)

    for answer in ("4", "5", "4", "5"):
        assert consolidator.record(GOAL, answer) is None
    assert consolidator.lookup(GOAL) is None


def test_promotion_requires_min_repeats():
    library = SkillLibrary()
    consolidator = SkillConsolidator(library, min_repeats=3)

    assert consolidator.record(GOAL, "4") is None
    assert consolidator.record(GOAL, "4") is None
    assert consolidator.record(GOAL, "4") is not None


def test_min_repeats_below_two_rejected():
    with pytest.raises(ValueError):
        SkillConsolidator(SkillLibrary(), min_repeats=1)


def test_no_duplicate_promotion():
    library = SkillLibrary()
    consolidator = SkillConsolidator(library, min_repeats=2)
    consolidator.record(GOAL, "4")
    consolidator.record(GOAL, "4")
    assert consolidator.record(GOAL, "4") is None  # already promoted
    assert len(library.all()) == 1


def test_prune_demotes_failing_skill_and_allows_repromotion():
    library = SkillLibrary()
    consolidator = SkillConsolidator(library, min_repeats=2)
    assert consolidator.record(GOAL, "4") is None
    assert consolidator.record(GOAL, "4") is not None
    skill = consolidator.lookup(GOAL)
    assert skill is not None

    # The cached answer starts failing: 1 success, 3 failures.
    consolidator.record_use(GOAL, skill.id, success=True)
    consolidator.record_use(GOAL, skill.id, success=False)
    consolidator.record_use(GOAL, skill.id, success=False)
    consolidator.record_use(GOAL, skill.id, success=False)

    demoted = consolidator.prune(min_uses=3, min_success_rate=0.5)

    assert demoted == [skill.id]
    assert consolidator.lookup(GOAL) is None
    # Observations were cleared, so a new stable answer can re-promote.
    assert consolidator.record(GOAL, "5") is None
    assert consolidator.record(GOAL, "5") is not None
    assert consolidator.lookup(GOAL).spec["cached_answer"] == "5"


# -- Runtime integration -------------------------------------------------------


def test_runtime_consolidates_repeated_tasks():
    engine = CountingEngine()
    library = SkillLibrary()
    consolidator = SkillConsolidator(library, min_repeats=2)

    # Run 1: inference, first sighting.
    outcome = Runtime(engine, budget=10.0, consolidator=consolidator).run(
        make_task(GOAL, budget=10.0), max_steps=10
    )
    assert outcome["skill_used"] is None
    assert outcome["answer"] == "4"
    assert engine.calls == 1

    # Run 2: inference again; the agreeing answer promotes the skill.
    outcome = Runtime(engine, budget=10.0, consolidator=consolidator).run(
        make_task(GOAL, budget=10.0), max_steps=10
    )
    assert outcome["skill_used"] is None
    assert engine.calls == 2
    assert len(library.all()) == 1

    # Run 3: answered from the skill cache without touching the engine.
    outcome = Runtime(engine, budget=10.0, consolidator=consolidator, skill_cost=0.1).run(
        make_task(GOAL, budget=10.0), max_steps=10
    )
    assert outcome["skill_used"] is not None
    assert outcome["answer"] == "4"
    assert outcome["budget_spent"] == pytest.approx(0.1)
    assert outcome["total_tokens"] == 0
    assert outcome["num_agents"] == 0
    assert engine.calls == 2  # no new inference


def test_skill_hit_recorded_in_trace():
    engine = CountingEngine()
    library = SkillLibrary()
    consolidator = SkillConsolidator(library, min_repeats=2)
    runtime = Runtime(engine, budget=10.0, consolidator=consolidator)
    runtime.consolidator.record(GOAL, "4")
    runtime.consolidator.record(GOAL, "4")

    runtime.run(make_task(GOAL, budget=10.0), max_steps=10)
    events = [e["event"] for e in runtime.trace]
    assert "skill_hit" in events


def test_different_tasks_get_separate_skills():
    engine = CountingEngine()
    library = SkillLibrary()
    consolidator = SkillConsolidator(library, min_repeats=2)
    other = "What is 3 + 3? Reply with just the number."

    for goal in (GOAL, GOAL, other, other):
        Runtime(engine, budget=10.0, consolidator=consolidator).run(
            make_task(goal, budget=10.0), max_steps=10
        )

    assert len(library.all()) == 2
    assert consolidator.lookup(GOAL) is not None
    assert consolidator.lookup(other) is not None
