"""Wait for the running overnight evaluation to exit, then run retry passes.

The TokenRouter endpoint allows 10 req/min, so two benchmark jobs must
never run concurrently. This script polls WAIT_PID until it exits, then
launches `scripts/run_overnight.py` (which resumes every checkpoint and
retries error rows) up to MAX_PASSES times, stopping as soon as every
benchmark checkpoint has zero error rows.

The API key is read from the TOKENROUTER_KEY environment variable and is
never written to disk or logged.

Usage (from the repo root, detached on Windows):

    set TOKENROUTER_KEY=<key>
    powershell -NoProfile -Command "Start-Process -WindowStyle Hidden \
        -FilePath '.venv\\Scripts\\python.exe' \
        -ArgumentList 'scripts/run_final_pass.py' \
        -WorkingDirectory '<repo root>' \
        -RedirectStandardOutput 'results\\final_pass_out.log' \
        -RedirectStandardError 'results\\final_pass_err.log'"
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

WAIT_PID = 30380
MAX_PASSES = 5
POLL_SECONDS = 60

FILES = [
    ("GSM8K-100", "results/v13_gsm8k_qwen3.8-max-free_run100.json"),
    ("MMLU-100", "results/v13_mmlu_qwen3.8-max-free_run100.json"),
    ("BFCL-50", "results/v13_bfcl_qwen3.8-max-free_run50.json"),
    ("LiveBench-50", "results/v13_livebench_qwen3.8-max-free_run50.json"),
]


def alive(pid: int) -> bool:
    """True while a process with this PID exists (Windows tasklist)."""
    out = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
        capture_output=True, text=True,
    ).stdout
    return str(pid) in out


def retries_remaining() -> int:
    """Count distinct task ids that still carry an error row."""
    total = 0
    for _name, path in FILES:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        total += len({row["task_id"] for row in data["rows"]
                      if row.get("error")})
    return total


def main() -> int:
    log_path = Path("results/final_pass.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log:

        def say(line: str) -> None:
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{stamp}] {line}", flush=True)
            log.write(f"[{stamp}] {line}\n")

        say(f"final pass waiting for runner PID {WAIT_PID} to exit")
        while alive(WAIT_PID):
            time.sleep(POLL_SECONDS)
        say("runner exited; starting retry passes")

        for pass_no in range(1, MAX_PASSES + 1):
            say(f"PASS {pass_no}: launching overnight runner")
            proc = subprocess.run([sys.executable, "scripts/run_overnight.py"])
            left = retries_remaining()
            say(f"PASS {pass_no} done (exit {proc.returncode}); "
                f"{left} error task(s) remain")
            if left == 0:
                say("all benchmarks clean - done")
                return 0
        say(f"giving up after {MAX_PASSES} passes with "
            f"{retries_remaining()} error task(s)")
        return 1


if __name__ == "__main__":
    sys.exit(main())
