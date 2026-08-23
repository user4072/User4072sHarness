"""Extended topology evaluation: baseline D at scale, on two models.

The topology state machine (named states, budget guard, critic-doubt climb)
first ran as a 10-task GSM8K pilot. This script scales it up to full
GSM8K-100 and MMLU-100 runs on both evaluation models:

  Phase 1 (local, gemma3:4b via Ollama — free, no quota):
      GSM8K-100 --topology, MMLU-100 --topology
  Phase 2 (API, qwen/qwen3.8-max-free via TokenRouter — 10 req/min):
      GSM8K-100 --topology, MMLU-100 --topology

Each step checkpoints after every task and is retried up to 3 passes, so
killing this script never loses more than the in-flight task.

Sequencing: phase 1 waits for the gemma suite PID to exit (same Ollama
server), phase 2 waits for the TokenRouter chain PID to exit (shared
10 req/min quota) and needs TOKENROUTER_KEY in the environment. PIDs are
given via --wait-local/--wait-api and polled with tasklist; a PID that is
already gone is treated as done.

Usage (from the repo root, detached on Windows):

    powershell -NoProfile -Command "$env:TOKENROUTER_KEY='<key>'; \
        Start-Process -WindowStyle Hidden \
        -FilePath '.venv\\Scripts\\python.exe' \
        -ArgumentList 'scripts/run_topology_extended.py --wait-local <pid> --wait-api <pid>' \
        -WorkingDirectory '<repo root>' \
        -RedirectStandardOutput 'results\\topology_ext_out.log' \
        -RedirectStandardError 'results\\topology_ext_err.log'"
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RESULTS = Path("results")
MAX_PASSES = 3

GEMMA = "gemma3:4b"
QWEN = "qwen/qwen3.8-max-free"
BASE_URL = "https://api.tokenrouter.com/v1"

# (name, benchmark, limit, checkpoint file, extra args)
GEMMA_STEPS = [
    ("gemma GSM8K-100 topology", "gsm8k", 100,
     "v13_gsm8k_topology100_gemma3_4b.json", ["--max-tokens", "2048"]),
    ("gemma MMLU-100 topology", "mmlu", 100,
     "v13_mmlu_topology100_gemma3_4b.json", []),
]
QWEN_STEPS = [
    ("qwen GSM8K-100 topology", "gsm8k", 100,
     "v13_gsm8k_topology100_qwen3.8-max-free.json", ["--max-tokens", "2048"]),
    ("qwen MMLU-100 topology", "mmlu", 100,
     "v13_mmlu_topology100_qwen3.8-max-free.json", []),
]


def say(log, line: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {line}", flush=True)
    log.write(f"[{stamp}] {line}\n")


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True, text=True, timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return str(pid) in out and "No tasks are running" not in out


def wait_for_pid(log, pid: int, label: str) -> None:
    if not pid_alive(pid):
        say(log, f"{label} PID {pid} already gone - proceeding")
        return
    say(log, f"waiting for {label} PID {pid} to finish")
    while pid_alive(pid):
        time.sleep(60)
    say(log, f"{label} PID {pid} finished")


def error_tasks(path: Path) -> int:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return -1
    return len({row["task_id"] for row in data["rows"] if row.get("error")})


def run_steps(log, steps: list[tuple], common: list[str]) -> list[str]:
    failures: list[str] = []
    for name, benchmark, limit, checkpoint, extra in steps:
        out = RESULTS / checkpoint
        base = [
            sys.executable, "-m", "experiments.v13_external_benchmark",
            "--benchmark", benchmark,
            "--limit", str(limit),
            "--topology",
            *common,
            *extra,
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
                break
        if error_tasks(out) != 0:
            failures.append(name)
    return failures


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-local", type=int, default=0,
                        help="PID of the local gemma suite to wait for")
    parser.add_argument("--wait-api", type=int, default=0,
                        help="PID of the TokenRouter chain to wait for")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS / "topology_ext.log"
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        say(log, "topology extended evaluation starting")

        wait_for_pid(log, args.wait_local, "gemma suite")
        failures = run_steps(
            log, GEMMA_STEPS, ["--engine", "ollama", "--model", GEMMA,
                               "--include-fixed"])

        if not os.environ.get("TOKENROUTER_KEY"):
            say(log, "TOKENROUTER_KEY not set - skipping the qwen API phase")
        else:
            wait_for_pid(log, args.wait_api, "TokenRouter chain")
            failures += run_steps(
                log, QWEN_STEPS,
                ["--model", QWEN, "--base-url", BASE_URL,
                 "--api-key-env", "TOKENROUTER_KEY", "--include-fixed",
                 "--min-interval", "6"])

        say(log, f"topology extended evaluation done: "
            f"{len(failures)} failed step(s): {failures or 'none'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
