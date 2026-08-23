# RESUME — where the evaluation stopped (2026-08-23 ~12:45)

The PC had to shut down mid-evaluation. Everything below is checkpointed
per-task; nothing is lost. All background processes were killed cleanly and
the Ollama model was unloaded from VRAM.

## What is DONE (checkpoints in `results/`, zero error tasks)

| Suite | Benchmark | n | File |
| ----- | --------- | - | ---- |
| gemma3:4b (local) | GSM8K-100 | 100 | `v13_gsm8k_gemma3_4b_run100.json` |
| gemma3:4b (local) | MMLU-100 | 100 | `v13_mmlu_gemma3_4b_run100.json` |
| gemma3:4b (local) | BFCL-50 | 50 | `v13_bfcl_gemma3_4b_run50.json` |
| gemma3:4b (local) | LiveBench-50 stratified | 50 | `v13_livebench_stratified50_gemma3_4b.json` |
| qwen3.8-max-free (API) | GSM8K-100 | 100 | `v13_gsm8k_qwen3.8-max-free_run100.json` |
| qwen3.8-max-free (API) | BFCL-50 | 50 | `v13_bfcl_qwen3.8-max-free_run50.json` |
| FormalMATH (local prover + Lean kernel) | Prealgebra | 39 | `v15_formalmath_easy10.json` (+ `.md`) |

FormalMATH final: pass@1 0.205 / pass@8 0.769 / adaptive 0.769 at 44.2%
sample savings. Already spliced into `paper/ACH_paper_draft.md` (§5.5 +
abstract) and the README.

## What REMAINS

**qwen API (needs `TOKENROUTER_KEY`):**
- MMLU-100: 16 error tasks to retry
- LiveBench-50 (first pass): 2 error tasks + 8 tasks never run
- LiveBench-50 STRATIFIED (corrected sampler): not started
- GSM8K-10 topology pilot: not started

**Topology at scale (the requested extra topology results):**
- gemma3:4b GSM8K-10 topo pilot: 5/10 done (resume)
- gemma3:4b GSM8K-100 `--topology`: not started
- gemma3:4b MMLU-100 `--topology`: not started
- qwen GSM8K-100 `--topology`: not started
- qwen MMLU-100 `--topology`: not started

## How to resume (one command does all of the above, in order)

`scripts/run_remaining.py` runs the gemma topology runs first (local, free),
then the qwen API work. It is kill-safe: every step resumes from its
checkpoint and retries error rows.

```
powershell -NoProfile -Command "$env:TOKENROUTER_KEY='<key>'; Start-Process -WindowStyle Hidden -FilePath '.venv\Scripts\python.exe' -ArgumentList 'scripts/run_remaining.py' -WorkingDirectory 'E:\projects\Harness1' -RedirectStandardOutput 'results\remaining_out.log' -RedirectStandardError 'results\remaining_err.log'"
```

Progress: `results/remaining.log`. Expected wall time: ~3–4 h gemma topo
runs + ~3–4 h qwen API phase.

Without an API key the script still runs the whole gemma phase and skips
the qwen phase.

## After everything finishes

1. Finalize paper numbers: replace PROVISIONAL MMLU/LiveBench markers in
   `paper/ACH_paper_draft.md`; add a topology-at-scale subsection
   (D vs C accuracy/cost + state paths) once the 100-task topology runs land.
2. `scripts/summarize_checkpoints.py` regenerates the A/B/C tables (its file
   list is qwen-only and hardcoded — extend it for the gemma/topology files
   when updating).
3. Push to GitHub (repo is secret-clean; no remote yet): create an empty
   repo, then `git remote add origin <url> && git push -u origin master`.

## Environment notes

- Python: `.venv/Scripts/python.exe` (3.12). NEVER set PYTHONPATH; use
  `-m experiments.v13_external_benchmark` style invocations.
- Endpoint: `https://api.tokenrouter.com/v1`, model `qwen/qwen3.8-max-free`,
  10 req/min → always `--min-interval 6`, never two API jobs at once.
  (The API key currently in chat history should be rotated eventually.)
- Ollama models available: gemma3:4b, llama3.2:3b, gpt-oss:20b,
  Goedel-Prover-V2-8B.Q8_0. Unload after heavy runs:
  `curl -X POST localhost:11434/api/generate -d "{\"model\":\"<name>\",\"keep_alive\":0}"`
- Lean env for FormalMATH: `lean_env/repl` (repl binary built, Mathlib
  built). Never run `lake --version` / `elan show` / `lean --version`
  (they hang).
- Tests: `.venv/Scripts/python.exe -m pytest tests/ -q` (433 passing).
