"""Task decomposition and composition (Section 21).

A hard task can be split into independent subtasks (decomposition), each solved
by its own agent, and the partial results merged into a higher-level answer
(composition). The composer agent is the stable abstraction of its subtasks —
the first rung of hierarchical cognition.

The initial decomposer is rule-based (compound arithmetic). It exists to prove
the runtime mechanics — spawn subtask agents, collect results, compose — and is
the seam where a model-driven decomposer can plug in later.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_ARITH_RE = re.compile(r"(\d+)\s*([+\-*/])\s*(\d+)")
_GROUP_OP_RE = re.compile(r"\)\s*([+\-*/])\s*\(")


@dataclass(slots=True)
class Decomposition:
    """A split task: independent subgoals plus a template to combine results.

    ``combine`` uses ``{0}``, ``{1}``, ... placeholders for the subtask
    answers, in subgoal order.
    """

    subgoals: list[str]
    combine: str


class ArithmeticDecomposer:
    """Split compound arithmetic into subtasks plus a combine step.

    Recognizes goals like ``"What is (17 * 23) + (46 * 13)?"``: exactly two
    binary expressions joined by an operator between the groups. Each group
    becomes an atomic subgoal the base model can solve; the combine template
    merges the two partial results. Returns None when the goal is already
    atomic (nothing to decompose).
    """

    def decompose(self, goal: str) -> Decomposition | None:
        operands = _ARITH_RE.findall(goal)
        if len(operands) != 2:
            return None
        join = _GROUP_OP_RE.search(goal)
        if join is None:
            return None
        subgoals = [
            f"What is {a} {op} {b}? Reply with just the number."
            for a, op, b in operands
        ]
        combine = f"What is {{0}} {join.group(1)} {{1}}? Reply with just the number."
        return Decomposition(subgoals=subgoals, combine=combine)
