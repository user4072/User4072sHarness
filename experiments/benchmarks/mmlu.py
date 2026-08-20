"""MMLU multiple-choice benchmark (test split, 14,042 questions, 57 subjects).

Loads the CAIS MMLU release via the Hugging Face datasets-server API. The
dataset is cached locally after the first download so repeated runs do not
hit the network.

Letter-choice scoring is immune to the JSON/number-extraction fragility that
plagues last-number benchmarks like GSM8K, and it is closer to what public
leaderboards (artificialanalysis.ai, LiveBench) actually measure.

Reference: https://huggingface.co/datasets/cais/mmlu
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

from experiments.benchmarks import BenchmarkTask

MMLU_API_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=cais%2Fmmlu&config=all&split=test"
)
DEFAULT_CACHE = os.path.join("data", "mmlu_test.jsonl")
LETTERS = "ABCDEFGH"


def format_question(record: dict) -> str:
    """Render an MMLU row as a multiple-choice prompt with lettered options."""
    lines = [record["question"].strip()]
    for index, choice in enumerate(record["choices"]):
        lines.append(f"{LETTERS[index]}. {choice}")
    return "\n".join(lines)


def _download(offset: int, length: int, dest: Path) -> int:
    """Fetch one page of rows and append it to ``dest``; return rows fetched."""
    url = f"{MMLU_API_URL}&offset={offset}&length={length}"
    request = urllib.request.Request(url, headers={"User-Agent": "ach-benchmark/1.0"})
    with urllib.request.urlopen(request, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    rows = data.get("rows", [])
    with dest.open("a", encoding="utf-8") as handle:
        for item in rows:
            handle.write(json.dumps(item["row"], ensure_ascii=False) + "\n")
    return len(rows)


def load_mmlu(
    limit: int | None = None,
    cache_path: str = DEFAULT_CACHE,
    *,
    download: bool = True,
    subjects: list[str] | None = None,
    page_size: int = 100,
) -> list[BenchmarkTask]:
    """Load MMLU test tasks as (multiple-choice question, gold letter) pairs.

    ``cache_path`` is read if it already holds enough rows; otherwise rows are
    paged in from the datasets-server (unless ``download`` is False). When
    ``subjects`` is given, only those subjects are returned (filtering happens
    after loading, so the cache still holds the full download).
    """
    path = Path(cache_path)
    if not path.exists():
        if not download:
            raise FileNotFoundError(
                f"MMLU cache not found at {cache_path}; run once with network "
                f"to download it."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    records: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    needed = limit if limit is not None else 14042
    if subjects is not None:
        # Filtering shrinks the yield, so download generously beyond the cache.
        needed = max(needed * 4, 400)
    offset = len(records)
    while download and len(records) < needed:
        fetched = _download(offset, page_size, path)
        if fetched == 0:
            break
        offset += fetched
        with path.open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]

    tasks: list[BenchmarkTask] = []
    for index, record in enumerate(records):
        if subjects is not None and record.get("subject") not in subjects:
            continue
        answer_index = int(record["answer"])
        tasks.append(
            BenchmarkTask(
                task_id=f"mmlu-{index}",
                question=format_question(record),
                gold=LETTERS[answer_index],
            )
        )
        if limit is not None and len(tasks) >= limit:
            break
    return tasks
