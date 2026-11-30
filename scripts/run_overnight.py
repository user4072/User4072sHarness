"""Sequential overnight benchmark runs for the harness benchmark evaluation.

Runs GSM8K-100 (resume) -> MMLU-100 -> BFCL-50 -> LiveBench-50 against the
TokenRouter endpoint, one at a time (they share one 10 req/min quota). Every
step checkpoints after each task, so killing this script never loses more
than the in-flight task; re-running it resumes every step via --resume and
--retry-errors (tasks lost to transient HTTP 503s are re-run, not kept as
permanent zeros).

The API key is read from the TOKENROUTER_KEY environment variable and is
never written to disk or logged.

Usage (from the repo root, detached on Windows):

    set TOKENROUTER_KEY=<key>
    powershell -NoProfile -Command "Start-Process -WindowStyle Hidden \
        -FilePath '.venv\\Scripts\\python.exe' \
        -ArgumentList 'scripts/run_overnight.py' \
        -WorkingDirectory '<repo root>' \
        -RedirectStandardOutput 'results\\overnight_runner.log' \
        -RedirectStandardError 'results\\overnight_runner.err'"
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

MODEL = "qwen/qwen3.8-max-free"
BASE_URL = "https://api.tokenrouter.com/v1"
RESULTS = Path("results")

# (name, benchmark, limit, checkpoint file, extra args)
STEPS = [
    ("GSM8K-100", "gsm8k", 100, "v13_gsm8k_qwen3.8-max-free_run100.json",
     ["--max-tokens", "2048"]),
    ("MMLU-100", "mmlu", 100, "v13_mmlu_qwen3.8-max-free_run100.json", []),
    ("BFCL-50", "bfcl", 50, "v13_bfcl_qwen3.8-max-free_run50.json", []),
    ("LiveBench-50", "livebench", 50, "v13_livebench_qwen3.8-max-free_run50.json",
     ["--max-tokens", "2048"]),
]

COMMON = [
    "--model", MODEL,
    "--base-url", BASE_URL,
    "--api-key-env", "TOKENROUTER_KEY",
    "--include-fixed",
    "--min-interval", "6",
]


def main() -> int:
    if not os.environ.get("TOKENROUTER_KEY"):
        print("TOKENROUTER_KEY is not set; refusing to start.", flush=True)
        return 1
    RESULTS.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS / "overnight.log"

    failures: list[str] = []
    with log_path.open("a", encoding="utf-8", buffering=1) as log:

        def say(line: str) -> None:
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{stamp}] {line}", flush=True)
            log.write(f"[{stamp}] {line}\n")

        say(f"overnight evaluation starting: {len(STEPS)} steps, model {MODEL}")
        for name, benchmark, limit, checkpoint, extra in STEPS:
            out = RESULTS / checkpoint
            cmd = [
                sys.executable, "-m", "experiments.external_benchmark",
                "--benchmark", benchmark,
                "--limit", str(limit),
                *COMMON,
                *extra,
            ]
            cmd += ["--resume", str(out), "--retry-errors"] if out.exists() \
                else ["--save-path", str(out)]
            say(f"STEP {name}: {' '.join(cmd[2:])}")
            started = time.perf_counter()
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            minutes = (time.perf_counter() - started) / 60.0
            if proc.returncode == 0:
                say(f"STEP {name} finished in {minutes:.1f} min")
            else:
                say(f"STEP {name} FAILED (exit {proc.returncode}) after "
                    f"{minutes:.1f} min - continuing with next step")
                failures.append(name)
        say(f"overnight evaluation done: {len(failures)} failed step(s): "
            f"{failures or 'none'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
