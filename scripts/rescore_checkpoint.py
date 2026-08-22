"""Re-score an existing v13 checkpoint with the current scorers, in place.

Use after a scoring fix lands mid-evaluation: rows written by the old
scorer get their ``quality`` recomputed from the stored ``answer``/``gold``
strings, and the summary / paired analysis / Markdown report are rebuilt.
No API calls are made.

Only run this when no benchmark process is writing the same file.

Usage:
    python scripts/rescore_checkpoint.py results/v13_livebench_*.json livebench
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.benchmarks import score_choice, score_numeric  # noqa: E402
from experiments.benchmarks.bfcl import score_tool_call  # noqa: E402
from experiments.benchmarks.livebench import score_livebench  # noqa: E402
from experiments.benchmarks.report import (  # noqa: E402
    paired_analysis,
    render_markdown,
)
from experiments.v13_external_benchmark import summarize  # noqa: E402

SCORERS = {
    "gsm8k": score_numeric,
    "mmlu": score_choice,
    "bfcl": score_tool_call,
    "livebench": score_livebench,
}


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[2] not in SCORERS:
        print(__doc__)
        return 1
    path = Path(sys.argv[1])
    score = SCORERS[sys.argv[2]]

    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"]
    changed = 0
    for row in rows:
        if row.get("error"):
            continue
        new_quality = score(row.get("answer", ""), row.get("gold", ""))
        if new_quality != row.get("quality"):
            row["quality"] = new_quality
            changed += 1

    meta = {key: data[key] for key in (
        "benchmark", "model", "engine", "base_url", "tasks", "budget",
        "threshold", "samples", "elapsed_s",
    ) if key in data}
    data["summary"] = summarize(rows)
    data["paired"] = paired_analysis(rows)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    path.with_suffix(".md").write_text(
        render_markdown(meta, data["summary"], data["paired"], rows),
        encoding="utf-8",
    )

    print(f"rescored {path.name}: {changed} row(s) changed quality")
    for baseline, stats in sorted(data["summary"].items()):
        print(f"  {baseline:<14} acc={stats['accuracy']:.3f} n={stats['tasks']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
