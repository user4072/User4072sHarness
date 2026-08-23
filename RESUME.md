# RESUME — evaluation state (updated 2026-08-23 ~16:05)

## Running NOW

- **llama3.2:3b local suite** — `scripts/run_llama_local.py`, launched
  detached 16:02. Steps: GSM8K-100 → MMLU-100 → BFCL-50 → LiveBench-50
  stratified → GSM8K-10 topo pilot → GSM8K-100 `--topology` → MMLU-100
  `--topology`. Progress: `results/llama_local.log`. ETA ~4–5 h.
  Checkpoints: `results/v13_*_llama3.2_3b*.json`.

## What is DONE (checkpoints in `results/`, zero error tasks)

| Suite | Benchmark | n | File |
| ----- | --------- | - | ---- |
| qwen3.8-max-free (API) | GSM8K-100 | 100 | `v13_gsm8k_qwen3.8-max-free_run100.json` |
| qwen3.8-max-free (API) | BFCL-50 | 50 | `v13_bfcl_qwen3.8-max-free_run50.json` |
| gemma3:4b (local, SUPERSEDED) | GSM8K/MMLU/BFCL/LiveBench-strat + topo pilot | 100/100/50/50/10 | `v13_*_gemma3_4b*.json` |
| FormalMATH (local prover + Lean kernel) | Prealgebra | 39 | `v15_formalmath_easy10.json` (+ `.md`) |

FormalMATH final: pass@1 0.205 / pass@8 0.769 / adaptive 0.769 at 44.2%
sample savings. Already spliced into `paper/ACH_paper_draft.md` (§5.5 +
abstract) and the README.

**Why gemma was superseded:** gemma3:4b returns empty JSON (`{}`) on 22%
(GSM8K) to 39% (MMLU) of one-shot calls, and its critic-path answers are
empty ~60% of the time on BFCL — protocol non-compliance, not reasoning.
That produced 28 A-right→C-wrong regressions on BFCL (0.88 → 0.32). The
gemma files are kept for reference but should not anchor the paper's
model-agnosticism claim; llama3.2:3b replaces them.

## What REMAINS after the llama suite

**qwen API (needs `TOKENROUTER_KEY`) — `scripts/run_remaining.py`:**
- MMLU-100: 16 error tasks to retry
- LiveBench-50 (first pass): 2 error tasks + 8 tasks never run
- LiveBench-50 STRATIFIED (corrected sampler): not started
- GSM8K-10 topology pilot: not started
- GSM8K-100 `--topology`: not started
- MMLU-100 `--topology`: not started

Launch (only when the llama suite is done or you accept sharing the CPU;
the API quota is separate, but keep one API job at a time):

```
powershell -NoProfile -Command "$env:TOKENROUTER_KEY='<key>'; Start-Process -WindowStyle Hidden -FilePath '.venv\Scripts\python.exe' -ArgumentList 'scripts/run_remaining.py' -WorkingDirectory 'E:\projects\Harness1' -RedirectStandardOutput 'results\remaining_out.log' -RedirectStandardError 'results\remaining_err.log'"
```

Progress: `results/remaining.log`. ETA ~3–4 h.

## After everything finishes

1. Finalize paper numbers: replace PROVISIONAL MMLU/LiveBench markers in
   `paper/ACH_paper_draft.md`; add a topology-at-scale subsection
   (D vs C accuracy/cost + state paths) once the 100-task topology runs
   land; add the llama3.2:3b model-agnosticism table; optionally note the
   gemma protocol-compliance finding in Limitations.
2. `scripts/summarize_checkpoints.py` regenerates the A/B/C tables (its
   file list is qwen-only and hardcoded — extend it for the llama/topology
   files when updating).
3. Push to GitHub (repo is secret-clean; no remote yet): create an empty
   repo, then `git remote add origin <url> && git push -u origin master`.

## Environment notes

- Python: `.venv/Scripts/python.exe` (3.12). NEVER set PYTHONPATH; use
  `-m experiments.v13_external_benchmark` style invocations.
- Endpoint: `https://api.tokenrouter.com/v1`, model `qwen/qwen3.8-max-free`,
  10 req/min → always `--min-interval 6`, never two API jobs at once.
  (The API key currently in chat history should be rotated eventually.)
- Ollama models available: llama3.2:3b, gemma3:4b, gpt-oss:20b,
  Goedel-Prover-V2-8B.Q8_0. Unload after heavy runs:
  `curl -X POST localhost:11434/api/generate -d "{\"model\":\"<name>\",\"keep_alive\":0}"`
- Lean env for FormalMATH: `lean_env/repl` (repl binary built, Mathlib
  built). Never run `lake --version` / `elan show` / `lean --version`
  (they hang).
- Tests: `.venv/Scripts/python.exe -m pytest tests/ -q` (433 passing).
- Kill stray benchmark processes: list with
  `powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { $_.CommandLine -match 'Harness1' } | Select-Object ProcessId,CommandLine | Format-List"`,
  then `taskkill //PID <pid> //F`.
