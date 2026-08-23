"""Sequential local benchmark suite for gemma3:4b on Ollama.

Mirrors the qwen3.8-max-free evaluation (same benchmarks, same limits, same
scoring) so the two models are directly comparable — and so the
model-agnosticism claim rests on more than one backend. Fully local: no API
key, no rate limit, safe to run in parallel with the TokenRouter chain.

Steps (each checkpoints after every task; re-running resumes and retries
error rows):

  1. GSM8K-100  (--max-tokens 2048)
  2. MMLU-100
  3. BFCL-50
  4. LiveBench-50 STRATIFIED (25 zebra / 13 spatial / 12 web_of_lies,
     --max-tokens 2048) — the corrected sampler, matching the final qwen run
  5. GSM8K-10 topology pilot (--topology, baseline D walks the state machine)

Usage (from the repo root, detached on Windows):

    powershell -NoProfile -Command "Start-Process -WindowStyle Hidden \
        -FilePath '.venv\\Scripts\\python.exe' \
        -ArgumentList 'scripts/run_gemma_local.py' \
        -WorkingDirectory '<repo root>' \
        -RedirectStandardOutput 'results\\gemma_local_out.log' \
        -RedirectStandardError 'results\\gemma_local_err.log'"
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

MODEL = "gemma3:4b"
RESULTS = Path("results")
MAX_PASSES = 3

# (name, benchmark, limit, checkpoint file, extra args)
STEPS = [
    ("GSM8K-100", "gsm8k", 100, "v13_gsm8k_gemma3_4b_run100.json",
     ["--max-tokens", "2048"]),
    ("MMLU-100", "mmlu", 100, "v13_mmlu_gemma3_4b_run100.json", []),
    ("BFCL-50", "bfcl", 50, "v13_bfcl_gemma3_4b_run50.json", []),
    ("LiveBench-50-stratified", "livebench", 50,
     "v13_livebench_stratified50_gemma3_4b.json",
     ["--stratify", "--max-tokens", "2048"]),
    ("GSM8K-10-topology-pilot", "gsm8k", 10,
     "v13_gsm8k_topology_pilot10_gemma3_4b.json",
     ["--max-tokens", "2048", "--topology"]),
]

COMMON = [
    "--engine", "ollama",
    "--model", MODEL,
    "--include-fixed",
]


def error_tasks(path: Path) -> int:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return -1
    return len({row["task_id"] for row in data["rows"] if row.get("error")})


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    RESULTS.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS / "gemma_local.log"
    with log_path.open("a", encoding="utf-8", buffering=1) as log:

        def say(line: str) -> None:
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{stamp}] {line}", flush=True)
            log.write(f"[{stamp}] {line}\n")

        say(f"gemma local suite starting: {len(STEPS)} steps, model {MODEL}")
        failures: list[str] = []
        for name, benchmark, limit, checkpoint, extra in STEPS:
            out = RESULTS / checkpoint
            base = [
                sys.executable, "-m", "experiments.v13_external_benchmark",
                "--benchmark", benchmark,
                "--limit", str(limit),
                *COMMON,
                *extra,
            ]
            for pass_no in range(1, MAX_PASSES + 1):
                cmd = base + (["--resume", str(out), "--retry-errors"]
                              if out.exists() else ["--save-path", str(out)])
                say(f"STEP {name} PASS {pass_no}: {' '.join(cmd[2:])}")
                started = time.perf_counter()
                proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
                minutes = (time.perf_counter() - started) / 60.0
                left = error_tasks(out)
                say(f"STEP {name} PASS {pass_no} done "
                    f"(exit {proc.returncode}) in {minutes:.1f} min; "
                    f"{left} error task(s) remain")
                if left == 0:
                    break
            if error_tasks(out) != 0:
                failures.append(name)
        say(f"gemma local suite done: {len(failures)} failed step(s): "
            f"{failures or 'none'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
