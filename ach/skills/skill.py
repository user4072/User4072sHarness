"""Skill registry and lifecycle.

Skills are reusable compressed computations (Sections 14, 15, 31). Phase 1
provides storage and lookup only; discovery modifies this registry as repeated
patterns are recognized.
"""

from __future__ import annotations

from ach.core.types import Skill


class SkillLibrary:
    def __init__(self) -> None:
        self._skills: dict[str, Skill] = {}

    def add(self, skill: Skill) -> None:
        self._skills[skill.id] = skill

    def get(self, skill_id: str) -> Skill | None:
        return self._skills.get(skill_id)

    def by_name(self, name: str) -> Skill | None:
        for skill in self._skills.values():
            if skill.name == name:
                return skill
        return None

    def all(self) -> list[Skill]:
        return list(self._skills.values())

    def record_use(self, skill_id: str, success: bool) -> None:
        skill = self._skills.get(skill_id)
        if skill is None:
            return
        skill.uses += 1
        # Incremental success-rate update.
        skill.success_rate = (skill.success_rate * (skill.uses - 1) + int(success)) / skill.uses

    def remove(self, skill_id: str) -> None:
        self._skills.pop(skill_id, None)

    def prune(self, *, min_uses: int = 3, min_success_rate: float = 0.5) -> list[Skill]:
        """Demote skills that fail too often (Section 13 memory pressure, 36 fitness).

        A skill exercised at least ``min_uses`` times whose running
        ``success_rate`` stays below ``min_success_rate`` is no longer
        trustworthy: keeping it cached would silently return wrong answers. It
        is removed so the task falls back to (verified) inference and can later
        re-consolidate around a stable answer. Returns the demoted skills.
        """
        demoted: list[Skill] = []
        for skill in list(self._skills.values()):
            if skill.uses >= min_uses and skill.success_rate < min_success_rate:
                del self._skills[skill.id]
                demoted.append(skill)
        return demoted
