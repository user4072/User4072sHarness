"""Skill consolidation: repeated computations become cheaper modules
(Sections 14, 15, 16).

The consolidator watches the task stream. When the same task yields the same
answer ``min_repeats`` times in a row, that result is promoted into a skill —
a cached rule the runtime can apply without invoking the inference engine.
This is the first rung of the cost-aware inference hierarchy of Section 16:

    cached skill (cheap) -> single inference -> escalation -> multi-agent

A cached answer is only as trustworthy as the runs that produced it; the
skill library's ``record_use`` tracks success rates so later phases can demote
skills that start failing.
"""

from __future__ import annotations

from ach.core.types import Skill
from ach.core.uncertainty import normalize_answer
from ach.skills.skill import SkillLibrary


class SkillConsolidator:
    """Promote repeated (task, answer) pairs into cached skills."""

    def __init__(self, library: SkillLibrary, min_repeats: int = 2):
        if min_repeats < 2:
            raise ValueError("consolidation needs at least 2 agreeing repeats")
        self.library = library
        self.min_repeats = min_repeats
        # task key -> observed answers, in run order
        self.observations: dict[str, list[str]] = {}

    @staticmethod
    def task_key(goal: str) -> str:
        return normalize_answer(goal)

    @classmethod
    def skill_name(cls, goal: str) -> str:
        return f"cached:{cls.task_key(goal)}"

    def lookup(self, goal: str) -> Skill | None:
        """Return the cached skill for ``goal``, if one has been promoted."""
        return self.library.by_name(self.skill_name(goal))

    def record(self, goal: str, answer: str) -> Skill | None:
        """Record one observed answer.

        When the last ``min_repeats`` answers for the task all agree and no
        skill exists yet, promote a cached skill and return it. Otherwise
        return None.
        """
        if not answer:
            return None
        key = self.task_key(goal)
        answers = self.observations.setdefault(key, [])
        answers.append(normalize_answer(answer))
        if self.lookup(goal) is not None:
            return None
        recent = answers[-self.min_repeats :]
        if len(recent) < self.min_repeats or len(set(recent)) != 1:
            return None
        skill = Skill(
            id=f"skill-cached-{len(self.library.all())}",
            name=self.skill_name(goal),
            description=f"cached answer for: {goal[:80]}",
            spec={"task_key": key, "cached_answer": answer.strip()},
        )
        self.library.add(skill)
        return skill

    def record_use(self, goal: str, skill_id: str, success: bool) -> None:
        """Record one use of a cached skill so its success rate stays honest."""
        self.library.record_use(skill_id, success)

    def prune(self, *, min_uses: int = 3, min_success_rate: float = 0.5) -> list[str]:
        """Demote cached skills that fail too often and allow re-consolidation.

        Delegates to the library's success-rate pruning. For each demoted skill
        the task's observation history is cleared, so a newly stable answer can
        be promoted again instead of being shadowed by the stale cache. Returns
        the demoted skill ids.
        """
        demoted = self.library.prune(min_uses=min_uses, min_success_rate=min_success_rate)
        removed_ids: list[str] = []
        for skill in demoted:
            task_key = skill.spec.get("task_key")
            if task_key is not None:
                self.observations.pop(task_key, None)
            removed_ids.append(skill.id)
        return removed_ids
