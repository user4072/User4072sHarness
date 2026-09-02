"""miniF2F benchmark (Lean 4 theorem proving, test split).

Loads the 244-problem miniF2F *test* split in the Lean4 / Kimina-fixed
version used by the Goedel-Prover-V2 paper (arXiv:2508.03613). The
``lean4_code`` field of each row is a complete Lean file:

    import Mathlib
    import Aesop

    set_option maxHeartbeats 0

    open BigOperators Real Nat Topology Rat

    /-- informal problem statement -/
    theorem name (binders) : goal := by sorry

Scoring is *verification*: a candidate is correct iff the Lean kernel
accepts the completed theorem (no errors, no ``sorry``). The loader
therefore exposes each row as (context, statement):

    context   the import/open preamble shared by every row (used both as
              the Lean REPL environment and the prompt prefix)
    statement the docstring plus the theorem declaration, ending in
              ``:= by`` — everything after it is the proof body to produce

Source: https://github.com/Goedel-LM/Goedel-Prover-V2 (dataset/minif2f.jsonl)
Original benchmark: https://github.com/openai/miniF2F (Lean 3; archived)
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MINIF2F_URL = (
    "https://raw.githubusercontent.com/Goedel-LM/Goedel-Prover-V2/"
    "main/dataset/minif2f.jsonl"
)
DEFAULT_CACHE = "data/minif2f_test.jsonl"

#: The preamble every miniF2F Lean4 row shares (verified over all 244).
#: Ends with the blank line before the docstring, so a task's statement
#: starts exactly at "/--".
COMMON_PREAMBLE = (
    "import Mathlib\n"
    "import Aesop\n"
    "\n"
    "set_option maxHeartbeats 0\n"
    "\n"
    "open BigOperators Real Nat Topology Rat\n"
    "\n"
)

#: A theorem declaration starting at the beginning of a line.
_THEOREM_START_RE = re.compile(r"^theorem\s", re.MULTILINE)

#: Problem families by name prefix — the stratification axis for pilots.
_CATEGORIES = (
    "mathd",
    "amc12",
    "algebra",
    "imo",
    "aime",
    "numbertheory",
    "induction",
    "imosl",
)


@dataclass(frozen=True)
class MiniF2FTask:
    """One miniF2F theorem to prove."""

    task_id: str
    theorem_name: str
    #: Import/open preamble (the Lean REPL environment command).
    context: str
    #: Docstring + theorem declaration, ending in ``:= by``.
    statement: str
    #: Problem family (mathd, amc12, aime, imo, ...).
    category: str
    #: Natural-language problem statement (not used for scoring).
    informal: str = ""

    @property
    def prompt_statement(self) -> str:
        """The statement in the official ``sorry`` completion form.

        Goedel-Prover-V2 prompts with
        ``lean4_code.split(":= by")[0] + ":= by sorry"``; since
        ``statement`` ends exactly at ``:= by``, appending `` sorry``
        reproduces the official prompt byte-for-byte.
        """
        return self.statement + " sorry"


def _category(name: str) -> str:
    for prefix in _CATEGORIES:
        if name.startswith(prefix):
            return prefix
    return "other"


def split_lean4_code(code: str) -> tuple[str, str]:
    """Split a miniF2F ``lean4_code`` row into (context, statement).

    The context is the shared preamble (imports, set_option, open); the
    statement is everything after it — the docstring plus the theorem
    declaration — up to and including ``:= by`` (the trailing
    ``sorry`` is dropped: the model must supply the proof body).
    """
    if not code.startswith(COMMON_PREAMBLE):
        raise ValueError("lean4_code does not start with the common preamble")
    statement = code[len(COMMON_PREAMBLE):]
    if _THEOREM_START_RE.search(statement) is None:
        raise ValueError("no theorem declaration found in lean4_code")
    marker = ":= by"
    index = statement.rfind(marker)
    if index == -1 or "sorry" not in statement[index:]:
        raise ValueError("theorem does not end in ':= by sorry'")
    return COMMON_PREAMBLE, statement[: index + len(marker)]


def load_minif2f(
    limit: int | None = None,
    cache_path: str = DEFAULT_CACHE,
    *,
    download: bool = True,
) -> list[MiniF2FTask]:
    """Load miniF2F test-split tasks.

    ``cache_path`` is read if present; otherwise the dataset is
    downloaded from the Goedel-Prover-V2 repository (unless
    ``download`` is False).
    """
    path = Path(cache_path)
    if not path.exists():
        if not download:
            raise FileNotFoundError(
                f"miniF2F cache not found at {cache_path}; run once with "
                f"network to download it (or copy dataset/minif2f.jsonl "
                f"from a Goedel-Prover-V2 clone)."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(MINIF2F_URL, timeout=120) as resp:
            path.write_bytes(resp.read())

    tasks: list[MiniF2FTask] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            code = row["lean4_code"]
            context, statement = split_lean4_code(code)
            name = str(row["name"])
            tasks.append(
                MiniF2FTask(
                    task_id=f"minif2f-{name}",
                    theorem_name=name,
                    context=context,
                    statement=statement,
                    category=_category(name),
                    informal=str(row.get("informal_prefix", "")),
                )
            )
            if limit is not None and len(tasks) >= limit:
                break
    return tasks


def stratified_sample(tasks: list[MiniF2FTask], limit: int) -> list[MiniF2FTask]:
    """Deterministic round-robin across problem families.

    Same scheme as the FormalMATH difficulty slices: one list per
    category, sorted by name, drawing one from each in turn so a small
    pilot covers every family.
    """
    if limit <= 0 or limit >= len(tasks):
        return list(tasks)
    by_category: dict[str, list[MiniF2FTask]] = {}
    for task in sorted(tasks, key=lambda t: (t.category, t.task_id)):
        by_category.setdefault(task.category, []).append(task)
    picked: list[MiniF2FTask] = []
    queues = {c: list(q) for c, q in by_category.items()}
    while len(picked) < limit:
        progressed = False
        for category in sorted(queues):
            queue = queues[category]
            if queue and len(picked) < limit:
                picked.append(queue.pop(0))
                progressed = True
        if not progressed:
            break
    return picked
