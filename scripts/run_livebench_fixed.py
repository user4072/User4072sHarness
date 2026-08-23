"""Wait for the retry watcher (WAIT_PID) to exit, then run the corrected
LiveBench evaluation and a small topology pilot.

Why this exists: the first LiveBench-50 run sampled only zebra_puzzle tasks
(the cache stores them first), capped generation at 1024 tokens (truncating
the reasoning model into empty answers), and scored JSON-wrapped answers
with the official <solution>-tag convention. This follow-up runs:

  1. LiveBench-50 STRATIFIED (25 zebra / 13 spatial / 12 web_of_lies) with
     --max-tokens 2048 and the JSON-aware scorer, retrying until clean.
  2. A GSM8K-10 pilot with --topology: baseline D walks the adaptive
     topology state machine on a real model, recording the organization
     path per task (the real-model demonstration of v14).

Jobs run strictly sequentially (one 10 req/min quota). The API key is read
from the TOKENROUTER_KEY environment variable, never written to disk.

Usage (from the repo root, detached on Windows):

    set TOKENROUTER_KEY=<key>
    powershell -NoProfile -Command "Start-Process -WindowStyle Hidden \
        -FilePath '.venv\\Scripts\\python.exe' \
        -ArgumentList 'scripts/run_livebench_fixed.py' \
        -WorkingDirectory '<repo root>' \
        -RedirectStandardOutput 'results\\lb_fixed_out.log' \
        -RedirectStandardError 'results\\lb_fixed_err.log'"
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

WAIT_PID = 17068  # retry watcher restarted 2026-08-23 (was 19588)
MAX_PASSES = 4
POLL_SECONDS = 60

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


def alive(pid: int) -> bool:
    out = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
        capture_output=True, text=True,
    ).stdout
    return str(pid) in out


def retries_remaining(checkpoint: str) -> int:
    try:
        data = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    return len({row["task_id"] for row in data["rows"] if row.get("error")})


def main() -> int:
    log_path = Path("results/livebench_fixed.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log:

        def say(line: str) -> None:
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{stamp}] {line}", flush=True)
            log.write(f"[{stamp}] {line}\n")

        say(f"waiting for retry watcher PID {WAIT_PID} to exit")
        while alive(WAIT_PID):
            time.sleep(POLL_SECONDS)
        say("retry watcher exited; starting corrected runs")

        for job in JOBS:
            out = Path(job["checkpoint"])
            for pass_no in range(1, MAX_PASSES + 1):
                cmd = [
                    sys.executable, "-m", "experiments.v13_external_benchmark",
                    *job["args"], *COMMON,
                ]
                cmd += ["--resume", str(out), "--retry-errors"] if out.exists() \
                    else ["--save-path", str(out)]
                say(f"{job['name']} PASS {pass_no}: {' '.join(cmd[2:])}")
                proc = subprocess.run(cmd)
                left = retries_remaining(job["checkpoint"])
                say(f"{job['name']} PASS {pass_no} done "
                    f"(exit {proc.returncode}); {left} error task(s) remain")
                if left == 0:
                    break
        say("corrected runs finished")
        return 0


if __name__ == "__main__":
    sys.exit(main())
