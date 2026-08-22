"""Print a per-baseline summary of the four overnight checkpoint files."""

from __future__ import annotations

import json

FILES = [
    ("GSM8K-100", "results/v13_gsm8k_qwen3.8-max-free_run100.json"),
    ("MMLU-100", "results/v13_mmlu_qwen3.8-max-free_run100.json"),
    ("BFCL-50", "results/v13_bfcl_qwen3.8-max-free_run50.json"),
    ("LiveBench-50", "results/v13_livebench_qwen3.8-max-free_run50.json"),
]


def main() -> None:
    for name, path in FILES:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        rows = data["rows"]
        task_ids = {row["task_id"] for row in rows}
        error_ids = {row["task_id"] for row in rows if row.get("error")}
        print(f"== {name}: {len(task_ids)} tasks done, {len(error_ids)} to retry")
        for baseline in sorted({row["baseline"] for row in rows}):
            clean = [
                row for row in rows
                if row["baseline"] == baseline and not row.get("error")
            ]
            if not clean:
                continue
            acc = sum(row["quality"] for row in clean) / len(clean)
            print(f"   {baseline:<12} n={len(clean):3d} acc={acc:.3f}")


if __name__ == "__main__":
    main()
