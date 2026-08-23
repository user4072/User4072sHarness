"""FormalMATH formal-reasoning benchmark (Lean4 theorem proving).

Loads the FormalMATH-Lite split (425 theorems, MIT license) from Hugging
Face. Unlike the numeric/choice benchmarks, scoring here is *verification*:
a candidate answer is correct iff the Lean4 kernel accepts the completed
theorem (no errors, no ``sorry``). The loader therefore exposes the Lean
statement split into an import context and the theorem statement, exactly
mirroring the official FormalMATH-Bench pipeline.

Reference: https://github.com/Sphere-AI-Lab/FormalMATH-Bench
Dataset:   https://huggingface.co/datasets/SphereLab/FormalMATH-Lite
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

FORMALMATH_LITE_URL = (
    "https://huggingface.co/datasets/SphereLab/FormalMATH-Lite/"
    "resolve/main/FormalMATH_lite.json"
)
DEFAULT_CACHE = "data/FormalMATH_lite.json"

#: The exact completion prompt used by the official pipeline.
PROMPT_PREFIX = "\nComplete the following Lean 4 code:\n```lean4\n"


@dataclass(frozen=True)
class FormalMATHTask:
    """One Lean4 theorem to complete."""

    task_id: str
    theorem_name: str
    #: Import/open preamble (everything before the theorem declaration).
    context: str
    #: The theorem declaration itself, ending in ``:= by``.
    statement: str
    domain: str = ""
    source: str = ""
    #: Natural-language reference solution (not used for scoring).
    reference: str = ""

    @property
    def autoformalization(self) -> str:
        """The full Lean prefix the model must complete."""
        return self.context + self.statement

    @property
    def prompt(self) -> str:
        """The official FormalMATH completion prompt."""
        return PROMPT_PREFIX + self.autoformalization


def split_autoformalization(auto: str) -> tuple[str, str]:
    """Split an autoformalization into (context, statement).

    Mirrors the official ``verify_answers.py``: the context is everything
    before the first ``theorem`` (falling back to ``def``) declaration.
    """
    for marker in ("theorem", "def "):
        idx = auto.find(marker)
        if idx >= 0:
            return auto[:idx], auto[idx:]
    return "", auto


def clean_completion(text: str) -> str:
    """Post-process a raw model completion the way the official pipeline does.

    The model is asked to complete code inside a ```lean4 fence; anything
    after a closing fence is commentary, not proof code.
    """
    return text.split("```")[0]


def load_formalmath(
    limit: int | None = None,
    cache_path: str = DEFAULT_CACHE,
    *,
    download: bool = True,
) -> list[FormalMATHTask]:
    """Load FormalMATH-Lite tasks.

    ``cache_path`` is read if present; otherwise the dataset is downloaded
    from Hugging Face (unless ``download`` is False).
    """
    path = Path(cache_path)
    if not path.exists():
        if not download:
            raise FileNotFoundError(
                f"FormalMATH cache not found at {cache_path}; run once with "
                f"network to download it."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(FORMALMATH_LITE_URL, timeout=120) as resp:
            path.write_bytes(resp.read())

    records = json.loads(path.read_text(encoding="utf-8"))
    tasks: list[FormalMATHTask] = []
    for index, record in enumerate(records):
        auto = record.get("autoformalization", "")
        context, statement = split_autoformalization(auto)
        tasks.append(
            FormalMATHTask(
                task_id=f"formalmath-{index}",
                theorem_name=str(record.get("theorem_names", f"theorem_{index}")),
                context=context,
                statement=statement,
                domain=str(record.get("domain", "")),
                source=str(record.get("source", "")),
                reference=str(record.get("solution", "")),
            )
        )
        if limit is not None and len(tasks) >= limit:
            break
    return tasks
