"""Tests for the skill library and discovery."""

from __future__ import annotations

from ach.core.types import Decision, DecisionKind, Skill
from ach.skills.discovery import discover_skill
from ach.skills.execution import execute_skill
from ach.skills.skill import SkillLibrary


def test_skill_library_add_and_get():
    lib = SkillLibrary()
    skill = Skill(id="s1", name="add")
    lib.add(skill)
    assert lib.get("s1") is skill
    assert lib.by_name("add") is skill


def test_skill_library_record_use_updates_success_rate():
    lib = SkillLibrary()
    lib.add(Skill(id="s1", name="add"))
    lib.record_use("s1", success=True)
    lib.record_use("s1", success=False)
    skill = lib.get("s1")
    assert skill.uses == 2
    assert skill.success_rate == 0.5


def test_skill_library_prune_demotes_failing_skill():
    lib = SkillLibrary()
    lib.add(Skill(id="s1", name="add"))
    lib.record_use("s1", success=True)
    lib.record_use("s1", success=False)
    lib.record_use("s1", success=False)
    lib.record_use("s1", success=False)

    demoted = lib.prune(min_uses=3, min_success_rate=0.5)

    assert [s.id for s in demoted] == ["s1"]
    assert lib.get("s1") is None


def test_skill_library_prune_keeps_unproven_or_reliable_skills():
    lib = SkillLibrary()
    lib.add(Skill(id="new", name="new"))  # never used: unproven, keep
    lib.add(Skill(id="good", name="good"))
    lib.record_use("good", success=True)
    lib.record_use("good", success=True)
    lib.record_use("good", success=True)

    demoted = lib.prune(min_uses=3, min_success_rate=0.5)

    assert demoted == []
    assert lib.get("new") is not None
    assert lib.get("good") is not None


def test_discover_skill_creates_on_repeat():
    lib = SkillLibrary()
    decisions = [
        Decision(kind=DecisionKind.ANSWER),
        Decision(kind=DecisionKind.ANSWER),
    ]
    skill_id = discover_skill(lib, decisions, min_repeats=2, name="answer-skill")
    assert skill_id is not None
    assert lib.get(skill_id) is not None


def test_discover_skill_no_repeat_returns_none():
    lib = SkillLibrary()
    decisions = [Decision(kind=DecisionKind.ANSWER)]
    skill_id = discover_skill(lib, decisions, min_repeats=2, name="x")
    assert skill_id is None


def test_execute_skill_with_engine():
    result = execute_skill({"engine": lambda ctx: ctx * 2}, context=21)
    assert result == 42


def test_execute_skill_without_engine_returns_none():
    assert execute_skill({}) is None
