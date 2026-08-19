"""Task decomposition and composition (Section 21).

A hard task can be split into independent subtasks (decomposition), each solved
by its own agent, and the partial results merged into a higher-level answer
(composition). The composer agent is the stable abstraction of its subtasks —
the first rung of hierarchical cognition.

The initial decomposer is rule-based (compound arithmetic). It exists to prove
the runtime mechanics — spawn subtask agents, collect results, compose — and
:class:`ModelDecomposer` generalizes it: the inference engine itself proposes
the subgoals, so decomposition works beyond hand-written patterns.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ach.inference.base import InferenceEngine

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


_DECOMPOSE_PROMPT = """You are a task planner inside a problem-solving system.

Decide whether this task should be split into independent subtasks:

Task: {goal}

Rules:
- If the task is already simple enough to solve directly, reply with exactly: {"subgoals": []}
- Otherwise split it into 2 to {max_subgoals} independent subtasks. Each subtask must be solvable on its own, without knowing the other subtasks' answers.
- Write a "combine" template that merges the subtask answers into the final answer. Use {0}, {1}, ... as placeholders for the subtask answers, in order.

Reply with ONLY one JSON object and nothing else, in this shape:
{"subgoals": ["<subtask 1>", "<subtask 2>"], "combine": "<template using {0} and {1}>"}"""


def parse_decomposition(text: str, *, max_subgoals: int = 4) -> Decomposition | None:
    """Parse a model's decomposition reply into a validated Decomposition.

    Accepts a JSON object with ``subgoals`` (2..max_subgoals non-empty
    strings) and ``combine`` (a template referencing ``{0}``..``{n-1}``).
    Tolerates code fences and surrounding prose. Returns None when the
    reply is atomic (empty subgoals), malformed, or fails validation —
    the runtime then solves the goal directly.
    """
    if not text:
        return None
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    subgoals = payload.get("subgoals")
    if not isinstance(subgoals, list):
        return None
    cleaned = [s.strip() for s in subgoals if isinstance(s, str) and s.strip()]
    if len(cleaned) != len(subgoals) or not 2 <= len(cleaned) <= max_subgoals:
        return None
    combine = payload.get("combine")
    if not isinstance(combine, str) or not combine.strip():
        return None
    for index in range(len(cleaned)):
        if "{%d}" % index not in combine:
            return None
    return Decomposition(subgoals=cleaned, combine=combine)


class ModelDecomposer:
    """Model-driven decomposition: the engine itself proposes subgoals.

    Generalizes the rule-based decomposer: the engine is asked to split
    the goal into independent subgoals plus a combine template (Section
    21). Atomic, malformed, or invalid replies return None, so the runtime
    falls back to solving the goal directly.

    ``fallback`` (e.g. :class:`ArithmeticDecomposer`) is tried first; when
    it fires, no model call is spent. The planning call's cost is exposed
    as ``last_cost`` so the runtime can charge it against the budget pool
    (Section 20: cognitive structure costs resources).
    """

    def __init__(
        self,
        engine: InferenceEngine,
        *,
        fallback=None,
        max_subgoals: int = 4,
        budget: float = 1.0,
    ):
        if max_subgoals < 2:
            raise ValueError("max_subgoals must be at least 2")
        if budget <= 0:
            raise ValueError("budget must be positive")
        self.engine = engine
        self.fallback = fallback
        self.max_subgoals = max_subgoals
        self.budget = budget
        self.last_cost = 0.0

    def decompose(self, goal: str) -> Decomposition | None:
        self.last_cost = 0.0
        if self.fallback is not None:
            decomposition = self.fallback.decompose(goal)
            if decomposition is not None:
                return decomposition
        prompt = _DECOMPOSE_PROMPT.replace("{goal}", goal).replace(
            "{max_subgoals}", str(self.max_subgoals)
        )
        result = self.engine.infer(prompt, budget=self.budget, response_format="json")
        self.last_cost = result.stats.cost
        return parse_decomposition(result.text, max_subgoals=self.max_subgoals)
