"""Finish the API evaluation: retry passes, then the corrected LiveBench
    run and the topology pilot — strictly sequentially.

Why this exists: the earlier two-watcher chain (run_final_pass.py ->
run_livebench_fixed.py) was stopped while the FormalMATH proving run had
the machine. This script is the single-process replacement: no PID
waiting, just run the remaining steps in order. Launch it only when no
other job is using the TokenRouter quota (10 req/min).

Steps:
  1. Up to 5 passes of scripts/run_overnight.py (resumes all four
     checkpoints, retries error rows) until every checkpoint is clean.
  2. LiveBench-50 STRATIFIED (25 zebra / 13 spatial / 12 web_of_lies)
     with --max-tokens 2048, retried until clean (up to 4 passes).
  3. GSM8K-10 topology pilot (--topology): baseline D walks the adaptive
     topology state machine on a real model (up to 4 passes).

The API key is read from the TOKENROUTER_KEY environment variable and is
never written to disk or logged.

Usage (from the repo root, detached on Windows):

    powershell -NoProfile -Command "$env:TOKENROUTER_KEY='<key>'; \
        Start-Process -WindowStyle Hidden \
        -FilePath '.venv\\Scripts\\python.exe' \
        -ArgumentList 'scripts/run_api_finish.py' \
        -WorkingDirectory '<repo root>' \
        -RedirectStandardOutput 'results\\api_finish_out.log' \
        -RedirectStandardError 'results\\api_finish_err.log'"
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

MAX_RETRY_PASSES = 5
MAX_JOB_PASSES = 4

RETRY_FILES = [
    ("GSM8K-100", "results/v13_gsm8k_qwen3.8-max-free_run100.json"),
    ("MMLU-100", "results/v13_mmlu_qwen3.8-max-free_run100.json"),
    ("BFCL-50", "results/v13_bfcl_qwen3.8-max-free_run50.json"),
    ("LiveBench-50", "results/v13_livebench_qwen3.8-max-free_run50.json"),
]

MODEL = "qwen/qwen3.8-max-free"
BASE_URL = "https://api.tokenrouter.com/v1"

JOBS = [
    {
        "name": "LiveBench-50-stratified",
        "checkpoint": "results/v13_livebench_stratified50_qwen3.8-max-free.json",
        "args": [
            "--benchmark", "livebench",
            "--limit", "50",
            "--stratify",
            "--max-tokens", "2048",
        ],
    },
    {
        "name": "GSM8K-10-topology-pilot",
        "checkpoint": "results/v13_gsm8k_topology_pilot10.json",
        "args": [
            "--benchmark", "gsm8k",
            "--limit", "10",
            "--max-tokens", "2048",
            "--topology",
        ],
    },
]

COMMON = [
    "--model", MODEL,
    "--base-url", BASE_URL,
    "--api-key-env", "TOKENROUTER_KEY",
    "--include-fixed",
    "--min-interval", "6",
]


def retries_remaining(files: list[tuple[str, str]]) -> int:
    total = 0
    for _name, path in files:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        total += len({row["task_id"] for row in data["rows"]
                      if row.get("error")})
    return total


def main() -> int:
    if not os.environ.get("TOKENROUTER_KEY"):
        print("TOKENROUTER_KEY is not set; refusing to start.", flush=True)
        return 1
    log_path = Path("results/api_finish.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log:

        def say(line: str) -> None:
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{stamp}] {line}", flush=True)
            log.write(f"[{stamp}] {line}\n")

        say("api finish starting")

        # Step 1: retry passes over the four overnight checkpoints.
        for pass_no in range(1, MAX_RETRY_PASSES + 1):
            left = retries_remaining(RETRY_FILES)
            if left == 0:
                say("all four checkpoints already clean - skipping retries")
                break
            say(f"RETRY PASS {pass_no}: {left} error task(s) remain; "
                f"launching overnight runner")
            proc = subprocess.run([sys.executable, "scripts/run_overnight.py"])
            left = retries_remaining(RETRY_FILES)
            say(f"RETRY PASS {pass_no} done (exit {proc.returncode}); "
                f"{left} error task(s) remain")
            if left == 0:
                break

        # Steps 2-3: the corrected LiveBench run and the topology pilot.
        for job in JOBS:
            out = Path(job["checkpoint"])
            for pass_no in range(1, MAX_JOB_PASSES + 1):
                cmd = [
                    sys.executable, "-m", "experiments.v13_external_benchmark",
                    *job["args"], *COMMON,
                ]
                cmd += ["--resume", str(out), "--retry-errors"] if out.exists() \
                    else ["--save-path", str(out)]
                say(f"{job['name']} PASS {pass_no}: {' '.join(cmd[2:])}")
                proc = subprocess.run(cmd)
                try:
                    data = json.loads(out.read_text(encoding="utf-8"))
                    left = len({row["task_id"] for row in data["rows"]
                                if row.get("error")})
                except (OSError, json.JSONDecodeError):
                    left = -1
                say(f"{job['name']} PASS {pass_no} done "
                    f"(exit {proc.returncode}); {left} error task(s) remain")
                if left == 0:
                    break
        say("api finish done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
