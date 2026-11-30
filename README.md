# User4072's Harness

A model-agnostic runtime that dynamically organizes computation,
memory, communication, and resources around a task.

This repository implements the research specification in
[`HARNESS_SPEC.md`](HARNESS_SPEC.md). The LLM is
treated as one interchangeable inference engine among many; the Harness is the
architecture.

## Status

All ten roadmap phases (spec Section 49) are implemented:

| Phase | Scope | Where |
| ----- | ----- | ----- |
| 0 | Formalization (agent, task, memory, budget, skill, scheduler, lifecycle) | `ach/core/types.py` |
| 1 | Static harness (one model, one agent, one memory) | `ach/core/runtime.py` |
| 2 | Multi-agent (ensemble escalation, inbox messaging) | `ach/core/runtime.py`, `ach/topology/routing.py` |
| 3 | Dynamic topology (similarity edges, shortcuts, diversity) | `ach/topology/manager.py` |
| 4 | Resource allocation (priority-aware scheduling) | `ach/scheduling/` |
| 5 | Spawn/merge (decomposition + composer agents) | `ach/core/decompose.py` |
| 6 | Metacognition (self-evaluation, threshold adaptation) | `ach/core/metacognition.py` |
| 7 | Skill consolidation (repeated tasks become cached skills) | `ach/skills/consolidation.py` |
| 8 | Coarse-graining (clusters become higher-level agents) | `ach/topology/coarse_graining.py` |
| 9 | Runtime learning (search over organizational policies, persisted) | `ach/learning/policy_learner.py` |
| 10 | Model independence (backend registry, cross-model evaluation) | `ach/inference/registry.py` |

Supporting pieces:

- `ach/inference/` — `InferenceEngine` interface, deterministic `MockEngine`
  (fallible, task-dependent difficulty, calibrated/flat/omitted uncertainty
  regimes), `OllamaEngine` adapter, and `OpenAICompatEngine` adapter for any
  OpenAI-compatible `/chat/completions` endpoint (OpenAI, OpenRouter, Groq,
  vLLM, LM Studio, llama.cpp) — all stdlib-only HTTP clients with retries for
  transport failures, rate limits, and error-payload-in-200 responses
- `ach/memory/` — memory store, lexical retrieval, consolidation
- `ach/core/uncertainty.py` — self-consistency estimation and majority vote

Adaptive mechanisms (spec §59):

- **Adaptive critic** — spawn an independent verifier only when measured
  uncertainty is high; the critic's verdict can override the solver.
- **Adaptive ensemble** — spawn extra solvers and take a majority vote only
  when uncertainty is high.
- **Harness-measured uncertainty** — when a model ignores the uncertainty
  protocol, the Harness measures it itself via self-consistency sampling.
  Probes cost a small `probe_cost` (default 0.1 budget units — a
  measurement, not a reasoning step, per §17/§20/§29), and thin votes
  (non-unanimous consensus, narrow ensemble majorities) are verified by a
  critic before adoption.
- **Dynamic topology** — similarity edges form and prune from live agent
  state; exploratory shortcuts (Section 10) keep the population from
  collapsing into echo chambers — the shortcut source is pluggable:
  `random` (default), `uncertainty` (the most uncertain agent gains a
  channel), or `novelty` (the rarest answer does); critic corrections
  broadcast to graph neighbors. Rewiring is incremental: a pair is re-evaluated only when an
  endpoint's goal or latest decision changed, so steady-state cost is
  O(n + E) instead of O(n^2). Communication is priced (Section 29): each broadcast spends
  `communication_cost` budget and accrues information value
  (`expected improvement - cost`), both reported in the outcome.
- **Budget-aware scheduling** — when budget is scarce, high-priority
  (uncertain) agents act first. Agents may carry a persistent `budget`
  attribute or a one-shot `state["requested_budget"]` (consumed on use)
  that the scheduler honors over the default allocation.
- **Decomposition & composition** — compound tasks split into subtask agents
  and merge into a higher-level composer (Section 21). Two decomposers:
  `ArithmeticDecomposer` (free, rule-based) and `ModelDecomposer` (the
  engine proposes subgoals; the rule decomposer acts as a free fallback and
  the planning call is charged to the budget).
- **Metacognition** — the runtime logs every escalation and whether it
  changed the answer, then suggests a better uncertainty threshold
  (Section 28).
- **Skill consolidation** — repeated (task, answer) pairs compile into cached
  skills answered without inference (Sections 14-16); skills whose recorded
  success rate falls below a floor are demoted back to inference.
- **Coarse-graining** — connected agent clusters compress into higher-level
  meta-agents (Sections 22-23); with two or more levels, clusters whose
  summaries are similar merge again into higher-level abstractions (the
  micro -> meso -> macro ladder).
- **Runtime learning** — the Harness searches its own policy space
  (threshold x mechanism), keeps the most efficient configuration, and
  persists it as JSON for later sessions.
- **Energy objective** (Section 19) — every run reports a unified scalar
  `E = alpha*C + beta*U + gamma*R + delta*S` over cost, unresolved
  uncertainty, communication, and structural complexity, so the resource
  trade-off is comparable across baselines.
- **Agent death** (Section 27) — with a `LifecyclePolicy` the population is
  reaped against termination criteria after every step: task complete,
  answer already consolidated into a skill, duplicate of a live agent,
  lifetime budget exhausted, or low expected utility (too many unproductive
  steps). Deaths are logged with reasons in the outcome (`death_log`);
  termination is a feature — stalled agents stop consuming budget.
- **Minimum necessary cognition** (Section 20) — every outcome reports the
  structure it actually drew (`cognition`: skill < solver <
  verification < ensemble < decomposition). The principle is testable:
  across a stream, easy tasks must not draw more structure than hard ones
  (`ach/core/cognition.py`, reported by `experiments.research_hypotheses`).
- **Instruction set** (Section 31) — the Harness exposes a fixed
  set of executable operations (SPAWN, MERGE, QUERY, RETRIEVE,
  STORE, SUMMARIZE, COMPRESS, REFLECT, BROADCAST, MESSAGE, SLEEP, WAKE,
  CALL_MODEL, CREATE_SKILL, EXECUTE_SKILL, TERMINATE) as a small virtual
  machine the agents and the runtime share (`ach/core/instruction_set.py`);
  CALL_TOOL is declared but unsupported until a tool subsystem exists.
- **Memory architecture** (Sections 12-13) — memory is typed, not a
  single buffer: five kinds (episodic, semantic, procedural, task,
  structural). Each agent sees an agent-scoped `MemoryView` projection
  with relevance-filtered retrieval. Under memory pressure the store
  self-manages: well-used procedural entries are promoted, low-importance
  episodes are summarized into one semantic entry, and low-value entries
  are forgotten (`ach/memory/architecture.py`, `apply_pressure`).
- **Graph cellular automaton** (Section 39) — the runtime is a dynamic,
  memory-augmented, resource-bounded graph computation: agents are cells,
  the agent graph is the neighborhood, each step is a local update rule,
  and rewiring makes the neighborhood adaptive. `ach/topology/cellular.py`
  makes the framing executable: `synchronous_step` applies one CA
  transition (every cell updates from the same frozen snapshot), and
  `transition` composes one adaptive rewire with one synchronous step.
- **Topology states** (Sections 8, 17, 20, 33) — the organization is an
  explicit state machine over named topologies (`SOLO`, `PROBE`, `CRITIC`,
  `ENSEMBLE`, `ENSEMBLE_VERIFIED`, `DECOMPOSITION`), with levels aligned
  to the §20 cognition tiers. Transitions are adaptive and incremental:
  each observation (solver answer, vote margin, critic verdict) may add
  exactly one layer of structure at a time, and a budget guard refuses
  any transition the remaining budget cannot fund, resolving with the
  answer in hand instead of spending on a truncated step (§17).
  Optionally a doubting critic climbs `CRITIC` -> `ENSEMBLE` (the
  critic's correction seeds the vote). Opt-in per run via
  `Runtime(topology_states=True)`; the walked path, final level, and
  guard events are reported in the outcome (`ach/topology/states.py`,
  demonstrated by `experiments.topology_states`).

## Setup

Python 3.12, zero runtime dependencies.

```sh
python3.12 -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install pytest
```

Prebuilt packages (`ach-*.whl` / `ach-*.tar.gz`) are attached to the
[Releases](../../releases) page:

```sh
pip install ach-0.1.0-py3-none-any.whl
ach --version
```

The wheel ships the harness and the benchmark suite, so `ach run` and
`ach prove` work from an installed package. Kernel-backed commands
(`ach verify`, and the actual proof checking inside `ach prove`) need the
repository checkout with `lean_env/repl` built, because the Lean REPL and
Mathlib environment are not packaged.

## Run tests

```sh
python -m pytest
```

## CLI

`pip install -e .` installs the `ach` console script (`python -m ach` is
equivalent). Benchmark-backed commands need a repo checkout — the
experiments package is not part of the installed wheel.

```sh
ach --version                     # ach 0.1.0

ach doctor                        # REPL, lake, Ollama + models, caches, checkpoints

ach verify theorem.lean --strict  # kernel-check a Lean file (no model; --strict
                                  # forbids unbound names via autoImplicit false)

ach prove --benchmark minif2f --limit 5 \
    --engine ollama:Goedel-Prover-V2-8B.Q8_0 \
    --budget 24 --max-depth 2     # checkpoint: results/cli_minif2f.json (resumable)

ach results results/cli_minif2f.json

ach run demo --engine mock        # legacy experiment modules (demo | hypotheses |
                                  # dag | reallocation | experiments.<name>)
```

`ach prove` records the composition-repair mechanisms it ran
(`--strict-children`, `--auto-lift`, `--relevance-gate`, `--compose-note`,
all default on) in the checkpoint config; see
[docs/composition_fixes.md](docs/composition_fixes.md).

## Experiments

Each phase has a demonstration experiment under `experiments/`:

| Experiment | Question | Command |
| ---------- | -------- | ------- |
| benchmark_abc (§51) | Adaptive verification beats fixed pipeline | `python -m experiments.benchmark_abc --engine mock` |
| multi_agent (Phase 2) | Fixed vs adaptive multi-agent organization | `python -m experiments.multi_agent --engine mock` |
| dynamic_topology (Phase 3) | Topology emerges from computation | `python -m experiments.dynamic_topology --engine mock` |
| resource_allocation (Phase 4) | Scarce budget goes to high-priority agents | `python -m experiments.resource_allocation` |
| decompose_compose (Phase 5) | Decomposition solves structurally hard tasks | `python -m experiments.decompose_compose --engine mock` |
| metacognition (Phase 6) | Metacognition adapts the escalation threshold | `python -m experiments.metacognition --engine mock` |
| skill_consolidation (Phase 7) | Repeated tasks become cheap skills | `python -m experiments.skill_consolidation --engine mock` |
| coarse_graining (Phase 8) | Agent clusters coarse-grain into meta-agents | `python -m experiments.coarse_graining --engine mock` |
| runtime_learning (Phase 9) | The Harness learns its own organization | `python -m experiments.runtime_learning --engine mock` |
| model_independence (Phase 10) | Same Harness across multiple backends | `python -m experiments.model_independence --models ollama:llama3.2:3b,ollama:gemma3:4b --tasks 4` |
| research_hypotheses (§42) | The eight core hypotheses (H1–H8) as a pass/fail suite | `python -m experiments.research_hypotheses` |
| agent_lifecycle (§27) | Agent death: reaping stalled agents saves budget | `python -m experiments.agent_lifecycle` |
| cellular_automaton (§39) | The runtime as an adaptive graph cellular automaton | `python -m experiments.cellular_automaton` |
| external_benchmark (real APIs) | Real benchmarks (GSM8K, MMLU, BFCL, LiveBench) against any external model API | `python -m experiments.external_benchmark --model gpt-4o-mini --limit 25` |
| topology_states (§8/§33) | Organization as an adaptive topology state machine | `python -m experiments.topology_states` |
| formalmath_adaptive (FormalMATH) | Verification-gated theorem proving: the Lean kernel as a perfect critic | `python -m experiments.formalmath_adaptive --model Goedel-Prover-V2-8B.Q8_0 --limit 10 --domain-contains Prealgebra` |

`benchmark_abc` also supports `--mock-mode silent` to simulate a protocol-ignoring model
and force the self-consistency fallback. Policy knobs for that path:
`probe_cost` (budget per self-consistency sample), `ensemble_margin`
(minimum majority fraction adopted without verification, default 0.5), and
`consensus_margin` (minimum agreement adopted without verification,
default 1.0 = unanimity only).

`decompose_compose` also supports `--decomposer model` to let the engine itself propose the
subgoals (the rule decomposer remains a free fallback):

```sh
python -m experiments.decompose_compose --engine ollama --model llama3.2:3b --decomposer model
```

Against a local Ollama model:

```sh
python -m experiments.benchmark_abc --engine ollama --model llama3.2:3b
```

## Headline results (deterministic mock)

- **benchmark_abc**: adaptive critic matches fixed-pipeline quality (8/8) at lower cost
  (11 vs 16) — the §51 minimal viable experiment.
- **benchmark_abc silent**: against a model that never reports uncertainty, the
  self-consistency fallback recovers full quality (8/8, up from 5/8 for
  one-shot) at cost 17.6 vs 16 for the fixed pipeline. See the note below
  on why silent mode cannot *beat* the fixed pipeline on this mock.
- **multi_agent**: fixed ensemble is dominated (q=5/8 at cost 29); adaptive critic
  solves 8/8 at cost 11.
- **resource_allocation**: priority scheduling solves 8/8 under scarce budget where
  insertion-order scheduling solves 0/8.
- **decompose_compose**: decomposition solves 4/4 compound tasks that one-shot cannot solve
  at all.
- **metacognition**: metacognition raises the threshold 0.50 -> 0.75 from its own
  escalation log, keeping quality 8/8 at cost 11 instead of 16.
- **skill_consolidation**: after skills form, a full pass answers 8/8 from cache at cost 0.8
  vs 8.0 for inference (efficiency 1.43 vs 1.00 overall).
- **runtime_learning**: policy search finds threshold=0.60/critic at efficiency 0.727 vs
  the hand default 0.500, and persists/reloads the learned policy.
- **v14**: topology states match adaptive quality (8/8) at the same cost
  (11) while exposing the organization walked: easy tasks resolve at
  `solo` (level 1), hard tasks climb to `critic` (level 2) — depth scales
  with difficulty — and under scarce budget (1.15/task) the budget guard
  refuses unaffordable verification (3 guarded escalations) instead of
  spending on it.

### Real models (local Ollama, 4 tasks, live runs)

Small local models do not follow the uncertainty protocol, so baseline C
runs entirely on the self-consistency path with cheap probes:

| Backend | A one-shot | B fixed | C adaptive |
| ------- | ---------- | ------- | ---------- |
| `llama3.2:3b` | 2/4 @ 4.0 | 2/4 @ 9.0 | **3/4 @ 5.8** |
| `gemma3:4b` | 0/4 @ 4.0 | 4/4 @ 8.0 | **4/4 @ 4.8** |

C beats B on both models — exactly the regime the mock cannot show:
real-model errors are independent enough that self-consistency is an
honest signal, so unanimous probes (cost 1.2/task) replace full critic
steps (cost 2.0/task). Numbers vary run to run (live LLMs); the
efficiency gap is stable. Reproduce with:

```sh
python -m experiments.benchmark_abc --engine ollama --model llama3.2:3b --tasks 4
python -m experiments.model_independence --models ollama:llama3.2:3b,ollama:gemma3:4b --tasks 4
```

### External models (OpenAI-compatible endpoints)

The Harness is model-agnostic: besides local Ollama it runs against any
OpenAI-compatible `/chat/completions` endpoint through `OpenAICompatEngine`.
The API key is read from the `OPENAI_API_KEY` environment variable (never
hardcoded). Select a backend with the `openai:<model>` engine spec:

```sh
set OPENAI_API_KEY=sk-...   # Windows cmd; use export on sh

# OpenAI proper
python -m experiments.benchmark_abc --engine openai --model gpt-4o-mini

# OpenRouter (hundreds of hosted models)
python -m experiments.benchmark_abc --engine openai --model openai/gpt-4o-mini \
    --base-url https://openrouter.ai/api/v1

# A local vLLM / LM Studio / llama.cpp server
python -m experiments.benchmark_abc --engine openai --model llama-3.1-8b \
    --base-url http://localhost:8000/v1

# Cross-model sweep mixing backends
python -m experiments.model_independence \
    --models ollama:llama3.2:3b,openai:gpt-4o-mini --tasks 4
```

The registry (`ach/inference/registry.py`) builds any backend from a spec
string — `mock`, `ollama:<model>`, or `openai:<model>` — so swapping the
engine never touches Harness code.

### Real benchmarks against external APIs

`experiments.external_benchmark` validates the Harness on real,
externally scored benchmarks instead of the toy arithmetic tasks. Four
suites are supported (datasets are downloaded once and cached under
`data/`), each scored with its published convention:

| Benchmark | Domain | Scoring |
| --------- | ------ | ------- |
| `gsm8k` | grade-school math (1,319 test problems) | last number produced, numeric compare |
| `mmlu` | knowledge, 4-way multiple choice | letter-choice match |
| `bfcl` | BFCL v3 simple: single tool-call selection | exact function name + acceptable argument values |
| `livebench` | LiveBench reasoning (zebra, web-of-lies, spatial) | per-task format extraction |

Every run compares three baselines on the same tasks: **A** one-shot,
**B** fixed always-verify, **C** the adaptive Harness (`--include-fixed`
adds B). Runs are resumable (`--resume <checkpoint> --retry-errors`) and
rate-limit aware (`--min-interval 6` for 10 req/min endpoints). The API key
is always read from an environment variable (`--api-key-env`), never
hardcoded:

```sh
set OPENAI_API_KEY=sk-...   # Windows cmd; use export on sh

# 25 GSM8K problems on OpenAI (a few cents)
python -m experiments.external_benchmark --model gpt-4o-mini --limit 25

# Full three-baseline suite on any OpenAI-compatible endpoint
python -m experiments.external_benchmark --benchmark mmlu \
    --model openai/gpt-4o-mini --base-url https://openrouter.ai/api/v1 \
    --limit 100 --include-fixed --min-interval 6
```

Local models work too, with no API key (`--engine ollama` talks to the
Ollama server; any OpenAI-compatible local server works via `--base-url`):

```sh
python -m experiments.external_benchmark --engine ollama \
    --model llama3.2:3b --limit 10
```

Each run prints an accuracy/cost/efficiency table per baseline and saves
two artifacts under `results/` (git-ignored): the full per-task JSON and a
Markdown report. The report includes a paired analysis against one-shot —
per task, did the Harness *repair* a one-shot error or *break* a one-shot
success — with an exact McNemar p-value on the discordant pairs, which is
the direct evidence for (or against) a harness advantage on that model.
The benchmark loaders live in `experiments/benchmarks/` and are
deliberately small: a loader returns `(question, gold)` tasks, so adding
another suite is one new loader module.

### Overnight evaluation (real external model, 4 benchmarks)

Against `qwen/qwen3.8-max-free` via an OpenAI-compatible proxy
(10 req/min, intermittently flaky), the Harness repairs one-shot errors
with essentially zero regressions, and the gain grows with task
difficulty:

| Benchmark | A one-shot | B fixed | C adaptive | C repaired/broke | McNemar p |
| --------- | ---------- | ------- | ---------- | ---------------- | --------- |
| GSM8K-100 | 0.890 | 0.950 | **0.970** | 9 / 0 | 0.0039 |
| MMLU (68/100, resuming) | 0.779 | 0.897 | **0.882** | 10 / 0 | 0.0020 |
| BFCL-50 | 0.920 | **0.940** | 0.920 | 1 / 1 | 1.0 (ceiling) |
| LiveBench (16/50, running) | 0.250 | 0.500 | **0.562** | 5 / 0 | 0.0625 |

C captures most of B's gain at a fraction of B's extra cost where tasks
mix easy and hard (GSM8K: 87% of the gain at 31% of the extra cost), and
correctly degenerates to always-verify where every task is hard
(LiveBench). BFCL's simple split is near-ceiling for this model, leaving
almost nothing to repair. `scripts/run_overnight.py` runs all four suites
sequentially with resume; `scripts/summarize_checkpoints.py` regenerates
these tables from the checkpoints.

Notes on hosted leaderboards: artificialanalysis.ai and LiveBench publish
*rankings*, not a scoring API you can call — to appear there you must run
their own harnesses. The practical equivalent is what v13 does: run a
published benchmark through the same API those sites use and score it with
their published convention. LiveBench's reasoning categories are public on
the HF datasets server (used here); its coding category needs an execution
sandbox and is excluded.

### Formal theorem proving (FormalMATH-Bench, local prover + Lean kernel)

`v15` is the cleanest demonstration of the Harness idea: on Lean4 theorem
proving the critic is not another LLM but the **Lean kernel itself** — a
perfect, free, hallucination-free verifier. The Harness becomes
verification-gated adaptive sampling over a frozen prover model
(`Goedel-Prover-V2-8B.Q8_0` via Ollama).

For each theorem the same generation loop feeds three paired baselines:

- **A** = pass@1 (accept only the first sample),
- **B** = pass@K best-of-K (always draw the full budget of K samples),
- **C** = adaptive (stop at the first sample the kernel verifies).

Because every sample is checked as it arrives, A/B/C are perfectly paired
on identical samples — the comparison isolates the *policy*, not the model.

**Results (Prealgebra slice, n=39, K=8)** — `results/v15_formalmath_easy10.md`:

| Policy | Prove rate | Avg samples | Avg tokens |
| ------ | ---------- | ----------- | ---------- |
| A pass@1 | 0.205 | 1.00 | — |
| B pass@8 (always full budget) | 0.769 | 8.00 | ~11903 (extrapolated) |
| C adaptive (stop at first verified) | **0.769** | **4.46** | **6638** |

The verification gate matches best-of-8 proving power (0.769) while drawing
44.2% fewer samples — the saved samples are exactly the budget a full
Harness reallocates to unsolved theorems. For balance: a pilot on the five
hardest (non-Prealgebra, inequality) theorems proved 0/5 at K=4 — where the
prover cannot produce a valid proof in K draws, no policy rescues it.

Setup (one-time): `lean_env/repl` is `leanprover-community/repl` pinned at
`adbbfcb` with Lean v4.11.0 (elan) and a built Mathlib environment; the
verifier (`ach/inference/lean_repl.py`) drives a long-lived REPL subprocess
and accepts a proof only when the kernel reports no errors and no `sorry`.

### Why silent mode only matches (not beats) the fixed pipeline

The mock's silent regime is adversarial by design: hard tasks (error 0.85)
fail by drawing small clustered offsets (±1 dominates), so repeated samples
*agree on the wrong answer* — high measured agreement, genuinely wrong.
Easy tasks (error 0.3) produce diverse draws, so disagreement flags tasks
the model usually got right. The self-consistency signal is inverted; no
threshold separates hard from easy. With `consensus_margin=1.0` every
non-unanimous task is critic-verified, yielding equal quality at ~10% extra
cost — the irreducible price of measuring uncertainty when the model will
not report it. Self-consistency detects *variance*, never *systematic
error*; the §51 win holds where the signal is honest (calibrated
self-reports, or real models whose errors are more independent).

## Automated theorem proving: the finishing floor (results)

The proving thread of this project asks a question that pass@K
evaluation never asks: **before buying another sample — is a miss
even a model miss?** We answer it with an *empty-draft control*: the same
deterministic, kernel-checked tactic portfolio applied to the bare goal
(the **finishing floor**). It costs zero model draws, so whatever it
closes is an exact measure of the automation component hidden inside
reported best-of-K failures. The prover is a local, frozen
Goedel-Prover-V2-8B; every accepted proof is a whole-declaration Lean
kernel check against the original statement.

**Claims (all kernel-checked, at zero additional sampling):**

1. **The automation gradient.** The floor closes 43.8% of best-of-8
   misses on easy FormalMATH (7/16), 7.1% on non-Prealgebra (1/14), and
   2.4% on miniF2F (2/84). How much of a "miss" is a model failure is a
   property of the benchmark's distance from Mathlib automation.
   ![The automation gradient](docs/figures/fig1_automation_gradient.png)
2. **The floor nearly matches an 8-draw prover.** On the easy slice
   (n=55) the floor alone proves 38/55 against best-of-8's 39 — with no
   model calls — and the two prove nearly disjoint theorem sets (8
   prover-only vs 7 floor-only). Finishing the model's own failed drafts
   adds 2 more, for a union of 48/55 (exact McNemar p = 0.0039).
   ![Four-way partition of the easy slice](docs/figures/fig2_partition.png)
3. **Draft finishing converts 44% of failed drafts for free.** 55 of the
   125 stored failed drafts on the easy-slice misses become
   kernel-checked proofs (53 fills, 1 graft, 1 hole; 9 of 16 theorems;
   2,458 kernel checks, 0 new tokens). All 9 repaired proofs were
   re-derived and independently re-checked in fresh REPL sessions.
4. **Finishing yield is bounded by what the protocol emits.** Under the
   official chat protocol on miniF2F, 27 of 56 failed draws contain no
   code block and 17 are bare `sorry` bodies — recovery 0/56, against
   7/7 on solved theorems. Audit the emission before building a
   finisher.
   ![Protocol emission audit](docs/figures/fig4_protocol_audit.png)
5. **Structure complements the floor.** A one-level proof-DAG repairs 6
   easy-slice theorems (p = 0.031) and 5 miniF2F theorems (160 → 165,
   p = 0.062) on a shared direct prefix; the floor adds one theorem the
   DAG misses, for a union of 166/244. A matched flat stream recovers 2
   of the 5 miniF2F repairs, bounding the structural attribution.
   ![miniF2F policy comparison](docs/figures/fig5_minif2f_policies.png)
6. **Structure's residual is lemma relevance, not assembly.** Of the 84
   decomposed miniF2F roots, 17 have every child proved yet the root
   still fails: 33 of their 53 lemmas silently quantify over fresh
   variables (`autoImplicit`), disconnecting them from the goal. A strict
   lift repairs 47/53; three zero-draw composers close 0/17; 102 model
   draws convert 2 — both by fresh proofs that cite no child. The
   bottleneck is what the planner proposes, not how it is assembled.
   ![Composition funnel](docs/figures/fig3_composition_funnel.png)

**The resulting spend rule for frozen provers:** measure the floor first
(it is free) → audit what the protocol emits → finish structured drafts
→ buy structure last.

An expanded hammer (`aesop`, `gcongr`, `polyrith`, ...) closes one more
miniF2F miss at zero model cost (3/84); the reported gradient uses the
original 18-tactic instrument for comparability. The protocol audit's
raw-completion follow-up recovers 2 of 20 previously-missed theorems at
the same K, with usable code in 83% of draws (vs 52% for chat) — see [docs/composition_fixes.md](docs/composition_fixes.md).

Reproduce the figures with `.venv/Scripts/python.exe scripts/make_figures.py`;
the artifact trail and per-experiment commands are documented under `docs/`.

The harness repairs motivated by the composition audit — strict child
checks, mechanical lifts, the relevance spend rule — are documented in
[docs/composition_fixes.md](docs/composition_fixes.md).
<!-- ZENODO:DOI -->

## Prover model and measured limits

All proving results above come from one frozen model, run locally. This
section records what it is and what it measurably cannot do — the limits
that decided the project's directions.

**Model.** `Goedel-Prover-V2-8B.Q8_0` — Goedel-Prover-V2 (8.2B
parameters, arXiv:2508.03613), a Lean 4 proof-completion model served by
local Ollama from a Q8_0 GGUF (~8.8 GB). Sampling uses the official
settings (temperature 1.0, top_p 0.95, ≤2–4k completion tokens) and the
official miniF2F protocol (its `dpskcot` chat form) unless a run says
"raw completion". The model is frozen: nothing here fine-tunes, merges,
or retrains it — every gain is harness-side organization.

**Measured limits** (each number comes from a checkpointed run under
`results/`):

| Limit | Evidence | Mitigation tried / remaining |
|---|---|---|
| Capability ceiling at K=8 | best-of-8 proves 160/244 miniF2F (65.6%); the model card's 84.6% is at pass@32 | more K is the only known lever; structure adds +5 |
| Most misses are beyond automation | 81 of the 84 miniF2F misses stay open even under the extended tactic floor | none — capability-limited |
| Never uses proved lemmas | 0 child citations across 68–102 audited assembly draws; the depth-2 closure verifies with its premises removed | compose note plus lifted, kernel-checked premises — the model still re-proves from scratch |
| Emission failure under the chat protocol | 48% of failed chat draws contain no code block; 30% are bare `sorry` | raw completion: 82.5% usable code, 0.6% no-code, and 2/20 missed theorems recovered at the same K |
| Degenerate planner draws | `theorem … := by sorry` pretraining priors; with a `sorry` stop token they truncated to nothing, killing 30% of depth-2 roots in seconds | stop list removed (the parser already drops sorry bodies) |
| Child goals are as hard as theorems | most proposed auxiliary lemmas fail at 4 samples; depth-2 splits rarely engage | none — capability-limited |
| Throughput | ~30–110 s per draw; a Mathlib REPL session costs ~1 GB and minutes to load; a full 84-miss K=8 raw pass ≈ 40 GPU-hours | keep K small; probe a miss sample instead of the full set |

**What this means in use.** `ach prove` is a verification-gated sampling
harness around a modest local prover, not a replacement for a served
frontier prover. The floor, the finisher, and the emission fix make the
samples go further; the model itself sets the ceiling.

## Roadmap

Current work: the harness repairs and protocol findings above. The next
experiment is a wider raw-completion pass (a 40-miss sub-sample at K=4,
about 10 GPU-hours) to tighten the recovery-rate estimate; the depth-2
and composition directions are closed on the evidence in
[docs/composition_fixes.md](docs/composition_fixes.md).

## License

Released under the MIT License — see [LICENSE](LICENSE).
