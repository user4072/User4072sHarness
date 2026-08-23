"""Run everything that is still missing from the evaluation, in order.

Written when the PC had to shut down mid-evaluation (2026-08-23 ~12:45).
Every step checkpoints per task and is retried with --resume
--retry-errors, so this script itself can also be killed and restarted at
any time without losing finished work.

Phase 1 (local, gemma3:4b via Ollama - free, runs without an API key):
  - GSM8K-10 topology pilot   (resume: 5/10 tasks done)
  - GSM8K-100 --topology
  - MMLU-100  --topology

Phase 2 (API, qwen/qwen3.8-max-free via TokenRouter, needs TOKENROUTER_KEY):
  - retry passes over the four overnight checkpoints until clean
    (MMLU-100 had 16 error tasks, LiveBench-50 had 2 errors + 8 missing)
  - LiveBench-50 STRATIFIED (--stratify --max-tokens 2048)
  - GSM8K-10 topology pilot
  - GSM8K-100 --topology
  - MMLU-100  --topology

Usage (from the repo root, detached on Windows):

    powershell -NoProfile -Command "$env:TOKENROUTER_KEY='<key>'; \
        Start-Process -WindowStyle Hidden \
        -FilePath '.venv\\Scripts\\python.exe' \
        -ArgumentList 'scripts/run_remaining.py' \
        -WorkingDirectory '<repo root>' \
        -RedirectStandardOutput 'results\\remaining_out.log' \
        -RedirectStandardError 'results\\remaining_err.log'"
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

RESULTS = Path("results")
MAX_PASSES = 4
MAX_RETRY_PASSES = 5

GEMMA = "gemma3:4b"
QWEN = "qwen/qwen3.8-max-free"
BASE_URL = "https://api.tokenrouter.com/v1"

GEMMA_COMMON = ["--engine", "ollama", "--model", GEMMA, "--include-fixed"]
QWEN_COMMON = [
    "--model", QWEN, "--base-url", BASE_URL,
    "--api-key-env", "TOKENROUTER_KEY", "--include-fixed",
    "--min-interval", "6",
]

OVERNIGHT_FILES = [
    "results/v13_gsm8k_qwen3.8-max-free_run100.json",
    "results/v13_mmlu_qwen3.8-max-free_run100.json",
    "results/v13_bfcl_qwen3.8-max-free_run50.json",
    "results/v13_livebench_qwen3.8-max-free_run50.json",
]

# (name, benchmark, limit, checkpoint file, extra args, common args)
GEMMA_STEPS = [
    ("gemma GSM8K-10 topo pilot", "gsm8k", 10,
     "v13_gsm8k_topology_pilot10_gemma3_4b.json",
     ["--max-tokens", "2048", "--topology"], GEMMA_COMMON),
    ("gemma GSM8K-100 topo", "gsm8k", 100,
     "v13_gsm8k_topology100_gemma3_4b.json",
     ["--max-tokens", "2048", "--topology"], GEMMA_COMMON),
    ("gemma MMLU-100 topo", "mmlu", 100,
     "v13_mmlu_topology100_gemma3_4b.json",
     ["--topology"], GEMMA_COMMON),
]
QWEN_STEPS = [
    ("qwen LiveBench-50 stratified", "livebench", 50,
     "v13_livebench_stratified50_qwen3.8-max-free.json",
     ["--stratify", "--max-tokens", "2048"], QWEN_COMMON),
    ("qwen GSM8K-10 topo pilot", "gsm8k", 10,
     "v13_gsm8k_topology_pilot10.json",
     ["--max-tokens", "2048", "--topology"], QWEN_COMMON),
    ("qwen GSM8K-100 topo", "gsm8k", 100,
     "v13_gsm8k_topology100_qwen3.8-max-free.json",
     ["--max-tokens", "2048", "--topology"], QWEN_COMMON),
    ("qwen MMLU-100 topo", "mmlu", 100,
     "v13_mmlu_topology100_qwen3.8-max-free.json",
     ["--topology"], QWEN_COMMON),
]


def say(log, line: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {line}", flush=True)
    log.write(f"[{stamp}] {line}\n")


def error_tasks(path: Path) -> int:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return -1
    return len({row["task_id"] for row in data["rows"] if row.get("error")})


def run_step(log, name: str, benchmark: str, limit: int, checkpoint: str,
             extra: list[str], common: list[str]) -> bool:
    out = RESULTS / checkpoint
    base = [
        sys.executable, "-m", "experiments.v13_external_benchmark",
        "--benchmark", benchmark, "--limit", str(limit), *common, *extra,
    ]
    for pass_no in range(1, MAX_PASSES + 1):
        cmd = base + (["--resume", str(out), "--retry-errors"]
                      if out.exists() else ["--save-path", str(out)])
        say(log, f"STEP {name} PASS {pass_no}: {' '.join(cmd[2:])}")
        started = time.perf_counter()
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        minutes = (time.perf_counter() - started) / 60.0
        left = error_tasks(out)
        say(log, f"STEP {name} PASS {pass_no} done "
            f"(exit {proc.returncode}) in {minutes:.1f} min; "
            f"{left} error task(s) remain")
        if left == 0:
            return True
    return error_tasks(out) == 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    RESULTS.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS / "remaining.log"
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        say(log, "remaining-work chain starting")
        failures: list[str] = []

        # Phase 1: local gemma topology runs (no API key needed).
        for name, benchmark, limit, checkpoint, extra, common in GEMMA_STEPS:
            if not run_step(log, name, benchmark, limit, checkpoint,
                            extra, common):
                failures.append(name)

        # Phase 2: TokenRouter work (shared 10 req/min quota).
        if not os.environ.get("TOKENROUTER_KEY"):
            say(log, "TOKENROUTER_KEY not set - skipping the qwen API phase")
        else:
            for pass_no in range(1, MAX_RETRY_PASSES + 1):
                left = sum(max(0, error_tasks(Path(p)))
                           for p in OVERNIGHT_FILES)
                if left == 0:
                    say(log, "all four overnight checkpoints already clean")
                    break
                say(log, f"RETRY PASS {pass_no}: {left} error task(s) "
                    f"remain; launching overnight runner")
                proc = subprocess.run(
                    [sys.executable, "scripts/run_overnight.py"])
                say(log, f"RETRY PASS {pass_no} done (exit "
                    f"{proc.returncode})")
            for name, benchmark, limit, checkpoint, extra, common \
                    in QWEN_STEPS:
                if not run_step(log, name, benchmark, limit, checkpoint,
                                extra, common):
                    failures.append(name)

        say(log, f"remaining-work chain done: {len(failures)} failed "
            f"step(s): {failures or 'none'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
