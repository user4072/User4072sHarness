"""Full FormalMATH difficulty sweep with Goedel-Prover-V2-8B.Q8_0.

Runs the three difficulty slices of FormalMATH-Lite end to end, each
with budget K=8 and a shared per-theorem sample stream, then derives the
baseline-D budget-reallocation curve for each slice:

  1. easy-full  — all 55 Prealgebra theorems (39 are seeded from the
                  committed v15_formalmath_easy10 run, 16 are new)
  2. medium-40  — 40 theorems sampled round-robin across sources from
                  the 325 non-Prealgebra, non-competition theorems
  3. hard-45    — all 45 competition theorems (aime + hardmath sources)

Every step checkpoints per theorem; re-running the script resumes.
Fully local (Ollama + Lean REPL): no API key, safe to run alongside one
API job. Expected wall time ~10-13 h.

Usage (from the repo root, detached on Windows):

    powershell -NoProfile -Command "Start-Process -WindowStyle Hidden \
        -FilePath '.venv\\Scripts\\python.exe' \
        -ArgumentList 'scripts/run_formalmath_full.py' \
        -WorkingDirectory '<repo root>' \
        -RedirectStandardOutput 'results\\formalmath_full_out.log' \
        -RedirectStandardError 'results\\formalmath_full_err.log'"
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

RESULTS = Path("results")
MODEL = "Goedel-Prover-V2-8B.Q8_0"

# (name, v15 args, checkpoint file)
STEPS = [
    ("easy-full", [
        "--difficulty", "easy", "--limit", "0",
        "--resume-from", "results/v15_formalmath_easy10.json",
        "--output", "results/v15_formalmath_easy_full.json",
    ], "v15_formalmath_easy_full.json"),
    ("medium-40", [
        "--difficulty", "medium", "--limit", "40",
        "--output", "results/v15_formalmath_medium40.json",
    ], "v15_formalmath_medium40.json"),
    ("hard-45", [
        "--difficulty", "hard", "--limit", "0",
        "--output", "results/v15_formalmath_hard45.json",
    ], "v15_formalmath_hard45.json"),
]


def say(log, line: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {line}", flush=True)
    log.write(f"[{stamp}] {line}\n")


def error_records(path: Path) -> int:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return -1
    return sum(1 for r in data if r.get("error"))


def run_step(log, name: str, args: list[str], checkpoint: str,
             max_passes: int = 3) -> bool:
    out = RESULTS / checkpoint
    for pass_no in range(1, max_passes + 1):
        cmd = [sys.executable, "-m", "experiments.formalmath_adaptive",
               "--model", MODEL, "--budget-k", "8", *args]
        say(log, f"STEP {name} PASS {pass_no}: {' '.join(cmd[2:])}")
        started = time.perf_counter()
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        minutes = (time.perf_counter() - started) / 60.0
        left = error_records(out)
        say(log, f"STEP {name} PASS {pass_no} done (exit {proc.returncode}) "
            f"in {minutes:.1f} min; {left} error theorem(s) remain")
        if left == 0:
            break
    # Derive the baseline-D reallocation curve for this slice.
    alloc = subprocess.run(
        [sys.executable, "-m", "experiments.formalmath_allocation",
         str(out), "--budget-k", "8"],
        stdout=log, stderr=subprocess.STDOUT)
    say(log, f"STEP {name} allocation analysis exit {alloc.returncode}")
    return error_records(out) == 0


def unload_model() -> None:
    payload = json.dumps({"model": MODEL, "keep_alive": 0}).encode()
    try:
        req = urllib.request.Request(
            "http://localhost:11434/api/generate", data=payload)
        with urllib.request.urlopen(req, timeout=30):
            pass
    except OSError:
        pass


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    RESULTS.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS / "formalmath_full.log"
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        say(log, f"FormalMATH difficulty sweep starting: {len(STEPS)} steps, "
            f"model {MODEL}")
        failures: list[str] = []
        try:
            for name, args, checkpoint in STEPS:
                if not run_step(log, name, args, checkpoint):
                    failures.append(name)
        finally:
            unload_model()
        say(log, f"FormalMATH sweep done: {len(failures)} failed step(s): "
            f"{failures or 'none'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
