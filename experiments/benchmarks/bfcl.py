"""BFCL v3 (Berkeley Function Calling Leaderboard) — simple split.

An agentic-style benchmark: each task gives the model a set of function
schemas plus a user request, and the model must emit the correct single
function call. Scoring follows the official convention: exact function-name
match plus each parameter's value checked against the list of acceptable
values (an acceptable value of ``""`` marks the parameter optional).

Data is fetched directly from the Hugging Face dataset files (the
datasets-server API is unreliable for this dataset) and cached locally as
joined JSONL after the first download.

Reference:
https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

from experiments.benchmarks import BenchmarkTask

BFCL_BASE_URL = (
    "https://huggingface.co/datasets/gorilla-llm/"
    "Berkeley-Function-Calling-Leaderboard/resolve/main/"
)
SIMPLE_FILE = "BFCL_v3_simple.json"
ANSWER_FILE = "possible_answer/BFCL_v3_simple.json"
DEFAULT_CACHE = os.path.join("data", "bfcl_v3_simple.jsonl")

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def format_question(record: dict) -> str:
    """Render a BFCL row as function schemas plus the user request."""
    functions = record.get("function") or []
    messages: list[str] = []
    for conversation in record.get("question") or []:
        for message in conversation:
            content = message.get("content", "")
            if content:
                messages.append(str(content).strip())
    return "\n".join(
        [
            "Available functions:",
            json.dumps(functions, indent=2, ensure_ascii=False),
            "",
            "User request:",
            "\n".join(messages),
        ]
    )

def _fetch_json(url: str) -> list[dict]:
    """Fetch a JSON or JSON-lines file and return a list of records."""
    request = urllib.request.Request(url, headers={"User-Agent": "ach-benchmark/1.0"})
    with urllib.request.urlopen(request, timeout=300) as resp:
        text = resp.read().decode("utf-8")
    try:
        parsed = json.loads(text)
    except ValueError:
        # The BFCL files are JSON-lines: one JSON object per line.
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(parsed, dict):
        return [parsed]
    return parsed

def _download(dest: Path) -> int:
    """Fetch questions and gold answers, join by id, write cache; return rows."""
    rows = _fetch_json(BFCL_BASE_URL + SIMPLE_FILE)
    answers = _fetch_json(BFCL_BASE_URL + ANSWER_FILE)
    gold_by_id = {row["id"]: row.get("ground_truth", []) for row in answers}
    dest.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with dest.open("w", encoding="utf-8") as handle:
        for row in rows:
            if row["id"] not in gold_by_id:
                continue
            joined = {
                "id": row["id"],
                "function": row.get("function", []),
                "question": row.get("question", []),
                "ground_truth": gold_by_id[row["id"]],
            }
            handle.write(json.dumps(joined, ensure_ascii=False) + "\n")
            written += 1
    return written

def load_bfcl(
    limit: int | None = None,
    cache_path: str = DEFAULT_CACHE,
    *,
    download: bool = True,
) -> list[BenchmarkTask]:
    """Load BFCL simple-split tasks as (function-calling prompt, gold) pairs.

    ``cache_path`` is read when present; otherwise the two source files are
    downloaded and joined (unless ``download`` is False). The gold string is
    the JSON-serialized list of acceptable calls.
    """
    path = Path(cache_path)
    if not path.exists():
        if not download:
            raise FileNotFoundError(
                f"BFCL cache not found at {cache_path}; run once with network "
                f"to download it."
            )
        _download(path)

    tasks: list[BenchmarkTask] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            tasks.append(
                BenchmarkTask(
                    task_id=str(record["id"]),
                    question=format_question(record),
                    gold=json.dumps(
                        record.get("ground_truth", []), ensure_ascii=False
                    ),
                )
            )
            if limit is not None and len(tasks) >= limit:
                break
    return tasks

# ---------------------------------------------------------------------------
# Tool-call scoring
# ---------------------------------------------------------------------------

_NAME_KEYS = ("name", "tool", "function", "func_name", "function_name", "tool_name")
_ARG_KEYS = ("arguments", "args", "parameters", "params")
_WRAPPER_KEYS = (
    "content",
    "action",
    "answer",
    "call",
    "tool_call",
    "function_call",
    "result",
    "output",
)

def _normalize_call(obj: object, depth: int = 0) -> dict | None:
    """Walk a parsed JSON object looking for a function name + arguments pair.

    Tolerates the shapes models actually produce: ``name``/``tool``/
    ``function`` for the callee, ``arguments``/``args``/``parameters`` for the
    parameters, and protocol wrappers like ``{"action": ..., "content": {...}}``
    (including ``content`` holding a JSON string).
    """
    if depth > 3 or not isinstance(obj, dict):
        return None
    name = None
    for key in _NAME_KEYS:
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            name = value.strip()
            break
    arguments = None
    for key in _ARG_KEYS:
        value = obj.get(key)
        if isinstance(value, dict):
            arguments = value
            break
        if isinstance(value, str) and value.strip().startswith("{"):
            try:
                parsed = json.loads(value)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                arguments = parsed
                break
    if name is not None:
        return {"name": name, "arguments": arguments or {}}
    for key in _WRAPPER_KEYS:
        value = obj.get(key)
        if isinstance(value, dict):
            call = _normalize_call(value, depth + 1)
            if call is not None:
                return call
        elif isinstance(value, str) and value.strip().startswith("{"):
            try:
                inner = json.loads(value)
            except ValueError:
                continue
            call = _normalize_call(inner, depth + 1)
            if call is not None:
                return call
    return None

def _parse_call(text: str) -> dict | None:
    """Best-effort parse of a model response into ``{"name", "arguments"}``."""
    if not isinstance(text, str):
        return None
    candidates = [text.strip()]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, list):  # a list of calls: score the first
            parsed = next((item for item in parsed if isinstance(item, dict)), None)
        call = _normalize_call(parsed)
        if call is not None:
            return call
    return None

def _value_matches(predicted: object, acceptable: object) -> bool:
    """Compare one argument value against one acceptable gold value."""
    # Bools are ints in Python; keep them strict so true != 1 and true != "true".
    if isinstance(predicted, bool) or isinstance(acceptable, bool):
        return (
            isinstance(predicted, bool)
            and isinstance(acceptable, bool)
            and predicted == acceptable
        )
    if isinstance(predicted, (int, float)) and isinstance(acceptable, (int, float)):
        return float(predicted) == float(acceptable)
    if isinstance(predicted, str) and isinstance(acceptable, str):
        return predicted.strip() == acceptable.strip()
    try:  # cross-type numbers: 10 vs "10", 10.0 vs "10"
        return float(predicted) == float(acceptable)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        pass
    return predicted == acceptable

def _match_call(predicted: dict, gold_call: object) -> bool:
    """Check one predicted call against one acceptable gold call.

    ``gold_call`` has the shape ``{func_name: {param: [acceptable values]}}``;
    an acceptable value of ``""`` means the parameter may be omitted.
    """
    if not isinstance(gold_call, dict) or len(gold_call) != 1:
        return False
    func_name, param_spec = next(iter(gold_call.items()))
    if predicted["name"] != str(func_name).strip():
        return False
    if not isinstance(param_spec, dict):
        param_spec = {}
    provided = predicted["arguments"]
    # Every provided argument must be in the spec with an acceptable value.
    for param, value in provided.items():
        if param not in param_spec:
            return False
        acceptable = param_spec[param]
        if not isinstance(acceptable, list):
            acceptable = [acceptable]
        if not any(_value_matches(value, option) for option in acceptable):
            return False
    # Every spec parameter must be provided unless "" marks it optional.
    for param, acceptable in param_spec.items():
        if param in provided:
            continue
        if not isinstance(acceptable, list):
            acceptable = [acceptable]
        if "" not in acceptable:
            return False
    return True

def score_tool_call(answer_text: str, gold: str) -> float:
    """1.0 when the answer is a function call matching any acceptable gold call.

    ``gold`` is the JSON-serialized list of acceptable calls (any-of
    semantics, as in the official BFCL evaluation).
    """
    call = _parse_call(answer_text)
    if call is None:
        return 0.0
    try:
        gold_calls = json.loads(gold)
    except (TypeError, ValueError):
        return 0.0
    if isinstance(gold_calls, dict):
        gold_calls = [gold_calls]
    if not isinstance(gold_calls, list):
        return 0.0
    return 1.0 if any(_match_call(call, item) for item in gold_calls) else 0.0
