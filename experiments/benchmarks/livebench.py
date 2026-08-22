"""LiveBench reasoning category (livebench/reasoning on Hugging Face).

LiveBench is a contamination-controlled benchmark with objective, verifiable
ground truth. The reasoning category (200 questions across three tasks) is
publicly downloadable and scorable without executing code:

    spatial         — single integer answer, scored by last-number match
    web_of_lies_v2  — a yes/no sequence, scored by sequence match
    zebra_puzzle    — a comma-separated answer tuple, scored by token match

The coding category is deliberately excluded: its ground truth is a set of
unit tests, so scoring requires executing model-generated code in a sandbox,
which is out of scope for this zero-dependency chat harness.

Each task's prompt already states the required answer format (``**bold**``
answers or a ``<solution>...</solution>`` tag), so no prompt suffix is added.

Reference: https://huggingface.co/datasets/livebench/reasoning
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

from experiments.benchmarks import BenchmarkTask, extract_last_number, numeric_equal

LIVEBENCH_API_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=livebench%2F{category}&config=default&split=test"
)
DEFAULT_CACHE = os.path.join("data", "livebench_reasoning.jsonl")

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _download(offset: int, length: int, dest: Path, category: str) -> int:
    """Fetch one page of rows and append it to ``dest``; return rows fetched."""
    url = (
        LIVEBENCH_API_URL.format(category=urllib.parse.quote(category, safe=""))
        + f"&offset={offset}&length={length}"
    )
    request = urllib.request.Request(url, headers={"User-Agent": "ach-benchmark/1.0"})
    with urllib.request.urlopen(request, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    rows = data.get("rows", [])
    with dest.open("a", encoding="utf-8") as handle:
        for item in rows:
            handle.write(json.dumps(item["row"], ensure_ascii=False) + "\n")
    return len(rows)

def load_livebench(
    limit: int | None = None,
    cache_path: str = DEFAULT_CACHE,
    *,
    download: bool = True,
    category: str = "reasoning",
    tasks: list[str] | None = None,
    page_size: int = 100,
    stratify: bool = False,
) -> list[BenchmarkTask]:
    """Load LiveBench tasks as (prompt, gold) pairs.

    ``cache_path`` is read if it already holds enough rows; otherwise rows are
    paged in from the datasets-server (unless ``download`` is False). When
    ``tasks`` is given, only those task names are returned (filtering happens
    after loading, so the cache still holds the full download). The gold
    string is JSON: ``{"task": <task name>, "answer": <ground truth>}``.

    With ``stratify`` the sample is drawn proportionally from every subtask
    (zebra_puzzle / spatial / web_of_lies_v2) instead of taking the first
    ``limit`` cache rows, which would test only the hardest subtask and make
    the result incomparable with the published reasoning-category average.
    """
    path = Path(cache_path)
    if not path.exists():
        if not download:
            raise FileNotFoundError(
                f"LiveBench cache not found at {cache_path}; run once with "
                "network to download it."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    records: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    needed = limit if limit is not None else 10_000
    if stratify:
        # Stratification needs the whole category, not just the first page.
        needed = max(needed, 200)
    if tasks is not None:
        # Filtering shrinks the yield, so download generously beyond the cache.
        needed = max(needed * 4, 200)
    offset = len(records)
    while download and len(records) < needed:
        fetched = _download(offset, page_size, path, category)
        if fetched == 0:
            break
        offset += fetched
        with path.open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]

    if stratify and limit is not None:
        records = _stratified_sample(records, limit)

    out: list[BenchmarkTask] = []
    for record in records:
        task_name = record.get("task", "")
        if tasks is not None and task_name not in tasks:
            continue
        turns = record.get("turns") or []
        question = "\n\n".join(str(turn) for turn in turns)
        gold = json.dumps(
            {"task": task_name, "answer": record.get("ground_truth", "")},
            ensure_ascii=False,
        )
        out.append(
            BenchmarkTask(
                task_id=f"livebench-{str(record.get('question_id', len(out)))[:16]}",
                question=question,
                gold=gold,
            )
        )
        if limit is not None and len(out) >= limit:
            break
    return out


def _stratified_sample(records: list[dict], limit: int) -> list[dict]:
    """Proportional per-subtask sample (largest-remainder allocation).

    The cache stores subtasks grouped (100 zebra_puzzle, then 50 spatial,
    then 50 web_of_lies_v2), so a plain first-``limit`` slice would test
    only zebra puzzles - the hardest subtask - and understate the model on
    the reasoning category.
    """
    groups: dict[str, list[dict]] = {}
    for record in records:
        groups.setdefault(str(record.get("task", "")), []).append(record)
    total = len(records) or 1
    raw = {name: limit * len(group) / total for name, group in groups.items()}
    alloc = {name: int(count) for name, count in raw.items()}
    leftover = limit - sum(alloc.values())
    for name in sorted(groups, key=lambda n: (-(raw[n] - alloc[n]), n)):
        if leftover <= 0:
            break
        alloc[name] += 1
        leftover -= 1
    out: list[dict] = []
    for name in sorted(groups):
        out.extend(groups[name][: alloc[name]])
    return out

# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

_SOLUTION_RE = re.compile(r"<solution>(.*?)</solution>", re.DOTALL | re.IGNORECASE)
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_YESNO_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)
_JSON_ANSWER_KEYS = ("answer", "answers", "solution", "final_answer", "answers_list")


def _json_answer_value(text: str):
    """The model's answer value if the response parses as JSON, else None.

    The Harness requests ``response_format=json``, so models wrap their
    answer in an object (``{"answers": [...]}``, ``{"answer": "..."}``)
    instead of the ``<solution>`` tag the LiveBench prompts ask for.
    Without this, a correct JSON-wrapped answer would score 0.
    """
    stripped = text.strip()
    candidates = [stripped] if stripped[:1] in "{[" else []
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        candidates.append(brace.group(0))
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            for key in _JSON_ANSWER_KEYS:
                if key in obj:
                    return obj[key]
    return None


def _json_tokens(text: str) -> list[str] | None:
    """Answer tokens from a JSON-wrapped response, if present."""
    value = _json_answer_value(text)
    if value is None:
        return None
    if isinstance(value, list):
        return [str(v).strip().lower() for v in value if str(v).strip()] or None
    if isinstance(value, (str, int, float)):
        parts = [p.strip().lower() for p in str(value).split(",")]
        return [p for p in parts if p] or None
    return None

def _extract_answer_segment(text: str) -> str | None:
    """Pull the model's designated answer segment from its response.

    LiveBench prompts ask for the answer in a ``<solution>...</solution>`` tag
    or in ``**bold**``; prefer the tag, then the last bold span.
    """
    match = _SOLUTION_RE.search(text)
    if match:
        return match.group(1).strip()
    bolds = _BOLD_RE.findall(text)
    if bolds:
        return bolds[-1].strip()
    return None

def _extract_yesno(text: str, expected_count: int) -> list[str] | None:
    """Return the last ``expected_count`` yes/no words in the answer segment."""
    segment = _extract_answer_segment(text) or text
    matches = _YESNO_RE.findall(segment)
    if len(matches) < expected_count:
        return None
    return [word.lower() for word in matches[-expected_count:]]

def _extract_comma_list(text: str) -> list[str] | None:
    """Return comma-separated answer tokens (solution tag, else last comma line)."""
    segment = _extract_answer_segment(text)
    if segment is None:
        lines = [line.strip() for line in text.strip().splitlines() if "," in line]
        if not lines:
            return None
        segment = lines[-1]
    tokens = [token.strip().lower() for token in segment.split(",") if token.strip()]
    return tokens or None

def score_livebench(answer_text: str, gold: str) -> float:
    """Score a LiveBench reasoning answer using the task's official convention."""
    try:
        meta = json.loads(gold)
    except (TypeError, ValueError):
        return 0.0
    task = meta.get("task", "")
    expected = str(meta.get("answer", ""))

    if task == "spatial":
        value = _json_answer_value(answer_text)
        if value is not None:
            segment = (
                " ".join(str(v) for v in value)
                if isinstance(value, list)
                else str(value)
            )
        else:
            segment = _extract_answer_segment(answer_text) or answer_text
        extracted = extract_last_number(segment)
        if extracted is None:
            return 0.0
        return 1.0 if numeric_equal(extracted, expected.strip()) else 0.0

    if task == "web_of_lies_v2":
        expected_seq = [word.strip().lower() for word in expected.split(",")]
        value = _json_answer_value(answer_text)
        if value is not None:
            source = (
                " ".join(str(v) for v in value)
                if isinstance(value, list)
                else str(value)
            )
        else:
            source = answer_text
        predicted = _extract_yesno(source, len(expected_seq))
        return 1.0 if predicted == expected_seq else 0.0

    if task == "zebra_puzzle":
        expected_tokens = [token.strip().lower() for token in expected.split(",")]
        predicted = _json_tokens(answer_text)
        if predicted is None:
            predicted = _extract_comma_list(answer_text)
        return 1.0 if predicted == expected_tokens else 0.0

    # Unknown task: conservative exact match on the answer segment.
    segment = _extract_answer_segment(answer_text)
    if segment is None:
        return 0.0
    return 1.0 if segment.strip().lower() == expected.strip().lower() else 0.0
