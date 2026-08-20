"""GSM8K grade-school math benchmark (test split, 1319 problems).

Loads the official OpenAI grade-school-math release. The dataset is cached
locally after the first download so repeated runs do not hit the network.

Reference: https://github.com/openai/grade-school-math
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

from experiments.benchmarks import BenchmarkTask

GSM8K_TEST_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/"
    "master/grade_school_math/data/test.jsonl"
)
DEFAULT_CACHE = os.path.join("data", "gsm8k_test.jsonl")


def gold_from_solution(solution: str) -> str:
    """Extract the gold numeric answer after the ``####`` marker."""
    if "####" not in solution:
        raise ValueError("GSM8K solution missing '####' answer marker")
    return solution.rsplit("####", 1)[1].strip().replace(",", "")


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as resp:
        body = resp.read()
    dest.write_bytes(body)


def load_gsm8k(
    limit: int | None = None,
    cache_path: str = DEFAULT_CACHE,
    *,
    download: bool = True,
) -> list[BenchmarkTask]:
    """Load GSM8K test tasks as (question, gold number) pairs.

    ``cache_path`` is read if present; otherwise the file is downloaded from
    the official repository (unless ``download`` is False).
    """
    path = Path(cache_path)
    if not path.exists():
        if not download:
            raise FileNotFoundError(
                f"GSM8K cache not found at {cache_path}; run once with network "
                f"to download it."
            )
        _download(GSM8K_TEST_URL, path)

    tasks: list[BenchmarkTask] = []
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            tasks.append(
                BenchmarkTask(
                    task_id=f"gsm8k-{index}",
                    question=record["question"].strip(),
                    gold=gold_from_solution(record["answer"]),
                )
            )
            if limit is not None and len(tasks) >= limit:
                break
    return tasks
