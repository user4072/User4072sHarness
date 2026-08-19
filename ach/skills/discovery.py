"""Skill discovery placeholder.

Future phases promote repeatedly used reasoning patterns into skills. This module
reserves the interface; Phase 1 does not call it automatically.
"""

from __future__ import annotations

from typing import Any

from ach.core.types import Decision, Skill
from ach.skills.skill import SkillLibrary


def discover_skill(
    library: SkillLibrary,
    decisions: list[Decision],
    *,
    min_repeats: int = 1,
    name: str = "discovered-skill",
    description: str = "",
) -> str | None:
    """Attempt to turn repeated decisions into a skill.

    Phase 1 implementation simply returns the name of any repeated action seen at
    least ``min_repeats`` times; it does not yet compress the actual computation.
    """
    counts: dict[str, int] = {}
    for decision in decisions:
        counts[decision.kind.value] = counts.get(decision.kind.value, 0) + 1

    for action, count in counts.items():
        if count >= min_repeats and _not_yet_present(library, name):
            skill = Skill(
                id=f"skill-{name}",
                name=name,
                description=description or f"skill for {action}",
            )
            library.add(skill)
            return skill.id
    return None


def _not_yet_present(library: SkillLibrary, name: str) -> bool:
    return library.by_name(name) is None
