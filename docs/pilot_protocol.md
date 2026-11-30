# Controlled miniF2F pilot

This is a driver protocol, not a results report. No pilot outcomes, speedups, or
performance claims are supplied. The driver is `experiments/pilot_minif2f.py`;
`ach/proving/pilot.py` implements `PilotHarness` over the existing proof harness. Legacy experiments
and checkpoints are not modified or imported as run state.

## Protocol

The ordered selection defaults to the first **15** cached miniF2F test tasks.
`--stratify` uses the existing deterministic family round-robin selector;
`--limit 0` selects the full split. Tasks are never regrouped by context, because
that would change cross-task learning order. Duplicate task IDs are rejected.

For each task:

1. Fsync `task_started` **before** prefix generation or context verification.
2. Call `PilotHarness(policy="flat", total_budget=k_direct, k_direct=k_direct, ...)`
   once, with a separate dummy `StageAllocator`. There is no continuation budget.
3. Reconstruct the exact Boolean direct prefix from `direct.n_samples` and the
   zero-based `direct.first_success`. Sampling stops on the first success; failed
   prefixes must exhaust K. Pass a fresh copy of this list and the accepted proof
   text to each of `adaptive`, `fixed`, and `flat` through `replay_direct` and
   `replay_proof_text`.
4. Give each arm its own persistent allocator and the same total call ceiling.
   The prefix is logically charged by each arm but not regenerated. The dummy
   prefix allocator is discarded; the driver does not copy its observations or
   manually observe the prefix again. The harness owns replay observation.
5. Fsync one `task_completed` event containing the full row **and all three
   allocator states**, then atomically replace the derived JSON checkpoint.

Default arm order is adaptive, fixed, flat. `--rotate-policies` rotates this order
by selected-task index (including resumed indices). It does not randomize model
sampling or eliminate cache/order effects. Each policy still learns only from
its own ordered history: fixed-arm planner/child outcomes never train adaptive.

Defaults: K=4, node window=4, budget=24, width=4, planner tries=1, no fixed depth
cap (`max_depth=None`). The driver requires `node_samples == k_direct` to avoid
mixing window-size evidence. `--max-depth N` enables an explicit cap. Budget is a
positive **integer inference-call ceiling**, with sample and planner costs both
1; budget must be at least K. It is not a promise to exhaust the budget.

The live adapter uses the v20 wrappers:

- `DpskProverEngine` for proof completions, default model
  `Goedel-Prover-V2-8B.Q8_0`, default URL `http://127.0.0.1:11434`.
- Raw `OllamaEngine` + `LemmaProposer` for planning: no response format,
  template `{{ .Prompt }}`, keep-alive `60m`, temperature 1.0, top-p 0.95,
  stop `sorry`, default planning output cap 4096.
- Version-2 default proof output cap 8192, proof context window 16384, inference timeout
  600 seconds, verification timeout 300 seconds. Planner options match v20;
  the driver does not independently set a planner context-window option.
- No lemma library, no skill reuse, both similarity channels disabled, no legacy
  energy allocator. Verifier error feedback is enabled by default for child and
  assembly windows (`--no-error-feedback` disables it). Direct continuations,
  like the common prefix, omit feedback and auxiliary premises so they do not
  train the direct estimator with premise-conditioned outcomes.

Version 2 enables `--exploration-proposals 3` in the driver. After a failed
prefix, adaptive buys the smallest affordable root package until its own
completed planner-proposal count reaches three. This overrides the greedy
choice only when it would not already decompose. Each override is labelled
`cold_start_exploration`; it is not a negative-energy purchase. At most one
forced package is bought per theorem, from the existing call budget. Early
prefix success does not spend exploration; depth and full-package affordability
still apply. Completed proposal counts persist across tasks/resume, including
failed admissions. The standalone harness default remains zero for compatibility;
`--exploration-proposals 0` disables the driver warm-up. This permits exploration,
not a guarantee of useful children or later energy-driven purchases.

`--connection-retries 5` retries only a refused TCP connection while opening
an inference request (delays 1, 2, 4, 8, 8 seconds; at most six opens). These
connections did not send the inference request, so the same logical call stays
charged once. Each retry emits `connection_refused_retry`. Adapter defaults
remain zero outside this driver. Timeouts, HTTP failures, connection resets,
and read failures are not retried: completed work may be uncertain. Exhausted
refusals still abort; the patch does not restart Ollama or recover old partial
journals. This setting is frozen in the experiment manifest.

## Build / validate / run manually

These commands are instructions, not automatic launches. From the repository
root with the development environment available:

```sh
python -m pytest tests/test_pilot_minif2f.py -q
python -m ruff check experiments/pilot_minif2f.py tests/test_pilot_minif2f.py
python -m experiments.pilot_minif2f --check-only --stratify
```

The cached dataset must already exist at `data/minif2f_test.jsonl`, or supply
`--dataset PATH`. The driver **never downloads** the dataset, including during
execution. Provision the Goedel-Prover-V2 miniF2F JSONL separately if needed.

Before real execution, provision the configured Ollama model and Lean
REPL/Mathlib environment. The runtime has scripted integration tests, not a
completed live pilot. The
existing verifier resolves the REPL project to `lean_env/repl` and its Mathlib
working directory to `lean_env/repl/test/Mathlib`. In a provisioned REPL checkout,
build the binary with `lake build` there; this driver neither installs nor builds
Lean, downloads model weights, nor starts Ollama. The scripted tests do not
establish that any of those external prerequisites work.

When intentionally ready to spend inference/verification resources:

```sh
python -m experiments.pilot_minif2f --stratify --rotate-policies --output results/v21_pilot.json
```

To continue exactly that configuration:

```sh
python -m experiments.pilot_minif2f --stratify --rotate-policies --output results/v21_pilot.json --resume --check-only
python -m experiments.pilot_minif2f --stratify --rotate-policies --output results/v21_pilot.json --resume
```

`--check-only` validates arguments, ordered selection and source fingerprints
without constructing an engine/verifier, importing `PilotHarness`, contacting
Ollama, retrieving a digest, or writing result artifacts. A missing pilot source is
reported as an integration caveat, not as a successful harness check. Resume
validation temporarily acquires/releases the existing EventTrace lock, validates
the journal/checkpoint, and does not rewrite them. A fresh check does not create
even an output directory.

Optional `--retrieve-model-digest` queries Ollama `/api/tags` **only on execution**
and requires an unambiguous matching model with a digest. Use the option on both
initial execution and resume; a different returned digest is refused. Without
it, only the label is recorded and changing weights behind that label is not
detectable. Metadata retrieval does not load a model, but requires network
access to the configured endpoint. Proof execution sends task/proof prompts to
that endpoint; remote endpoints have corresponding privacy/network implications.
No API credentials are added by this driver. Avoid embedding secrets in CLI
arguments: the complete configuration is saved.

## Artifacts and strict recovery

For `--output results/v21_pilot.json`:

| File | Role |
| --- | --- |
| `results/v21_pilot.events.jsonl` | Authoritative append-only journal |
| `results/v21_pilot.manifest.json` | Version, run ID, frozen configuration, model label/digest |
| `results/v21_pilot.json` | Derived versioned checkpoint and summary |
| `results/v21_pilot.events.jsonl.lock` | Exclusive cooperating-writer lock while open |

The checkpoint is a dictionary with `version`, `config`, `rows`, `allocators`,
and `summary`, never a legacy list. The manifest freezes all CLI arguments except
`resume` and `check_only` (paths are resolved), the ordered IDs and SHA-256 of the
selected task content, source-file hashes, policies and controlled mechanisms.
Hashes conservatively cover all the harness Python sources, the driver, dataset loader,
and `pyproject.toml`. Adding/changing the separately implemented pilot source
therefore invalidates an existing execution manifest. This is deliberately
stricter than hashing only directly imported files. It does not fingerprint the
entire Python environment, Lean binary/Mathlib installation or Ollama server.

Resume requires both manifest and trace, validates EventTrace core fields and
line/sequence integrity under its lock, checks run IDs and task order, validates
completed rows and strictly restores `StageAllocator.from_report` independently
for each policy. An existing checkpoint must be an exact derived prefix of the
journal, including allocator states and summary. A **missing or stale but valid**
checkpoint can be rebuilt from completed events; a conflicting, malformed, or
legacy checkpoint is refused, not silently replaced. There is no `--resume-from`
or legacy state seeding.

Crash policy is intentionally conservative:

- `task_started` without its matching `task_completed` refuses resume **before
  model metadata lookup or runner construction**, even if no actual call can be
  proven to have occurred. Partial arm events are not enough to reconstruct all
  expenditure. Use an explicitly **fresh output path** for an experimental rerun;
  keep the interrupted artifacts for expenditure accounting.
- A complete, valid `task_completed` contains both row and allocator states in
  one fsynced JSONL append. A crash during the following checkpoint replacement
  does not require rerunning that task. Resume replays its event and continues
  with the next task and those exact policy posteriors.
- A torn JSONL line, duplicate completion, out-of-order task, altered configuration,
  source, selection, or retrieved model identity fails closed. No truncation,
  automatic repair, or silent expenditure retry is attempted.
- A stale lock is never stolen. Verify that its writer is dead before **manual**
  lock removal. Removing the lock does not make an unfinished journal resumable.
  Do not delete journal entries to bypass the refusal.
- An incomplete run initialization also requires explicit recovery/fresh output.
  Filesystem fsync/locking limitations still apply: EventTrace fsyncs the file,
  not its parent directory, and does not protect against uncooperative writers or
  all network-filesystem/power-loss behavior.

## Explicit linked recovery

`--recover-from OLD.json --output NEW.json` imports validated completed rows and
per-policy allocator snapshots into a fresh journal. It is an explicit repeated
attempt, not ordinary resume. Eligibility is restricted to an abort on the next
task's first prefix inference, with zero reported tokens, one started call, and
no completed inference or policy window. Other partial tasks remain refused.

The new manifest stores the old manifest, artifact hashes, source/argument
changes, imported count and aborted attempt ID. Prior actual expenditure stays
**unknown**, not zero; summary totals cover completed comparisons and exclude
abandoned work. The original files are never rewritten. Selection and search
parameters must match; only named transport/recovery source files may differ.
That file allowlist is not semantic proof of equivalence: those diffs must also
be reviewed before interpreting the linked run. Model identity must match.
Chained explicit recoveries are not supported. Keep the source artifacts in
place for subsequent `--resume` (with the same `--recover-from` argument).

Example for the interrupted pilot, after checking no writer remains:

```sh
python -m scripts.supervise_pilot --log-prefix results/v21_pilot_v2_recovered -- --limit 15 --stratify --rotate-policies --retrieve-model-digest --recover-from results/v21_pilot_v2.json --output results/v21_pilot_v2_recovered.json
```

Use an independent terminal for overnight operation. The supervisor captures
worker exit status but cannot survive every parent-job termination or power
loss. Source changes after launch invalidate exact resume.

## Accounting and telemetry caveats

An arm record's `tokens` means **actual new inference tokens only**. Prefix replay
metadata is retained verbatim, but must not be counted as new expenditure:

```text
arm.attributed_tokens = prefix.tokens + arm.tokens
row.actual_tokens = prefix.tokens + sum(arm.tokens for the three arms)
row.actual_calls = prefix.budget_spent
                   + sum(arm.budget_spent - prefix.direct.n_samples)
```

Each arm's `samples` and `budget_spent` include its logical prefix charges.
Summing attributed tokens across arms counts the prefix three times and is not
physical expenditure. The driver's summary keeps actual totals separate from
per-policy attribution, logical calls, and solved counts. Raw DAG, stage report,
`stage_tokens`, `stage_calls`, `prefix_tokens`, `prefix_replayed`, and attempt IDs
are retained in the nested records. Telemetry is trusted to the harness/backend;
scripted driver tests cannot establish real backend token-metering accuracy.

- Fixed-call comparisons are **not fixed-token** comparisons. Output lengths,
  prompt lengths, cache behavior and planning calls differ. Backend token counts
  may include prompt evaluation as well as generated output; they are not a
  universal compute-cost or latency measure.
- Verifier startup/context loading/check time is **not budgeted**. No equal
  wall-time claim follows from this experiment. Error/timeout paths may have spent
  resources without producing a completed task, hence the fail-closed journal.
- Cold Beta priors and whole-window package-gain assumptions are **heuristics**,
  not calibrated guarantees. WINDOW evidence depends on sampling policy/window
  size; sparse posteriors may stop useful exploration. Adaptive stopping and
  within-DAG dependence introduce selection/dependence effects.
- Shared prefix pairing does not pair the stochastic continuation streams and
  does not make the model deterministic. Rotation mitigates only simple order
  imbalance; a 15-task pilot is not a benchmark-level performance conclusion.
- Completed events/checkpoints retain accepted proof text and harness records.
  Treat them as potentially containing task/model content, not sanitized logs.

## Harness integration contract and tests

The adapter constructs `PilotHarness(engine, verifier, policy=..., stage_allocator=...,
trace=..., ...)` with the legacy keyword arguments described above. `solve` receives
`context`, `statement`, `task_id`, `theorem_name`, `domain`, `source`,
`replay_direct`, and `replay_proof_text`.

Required JSON record fields are `outcomes` (including Boolean `D`), integer
`tokens`/`samples`, integer-valued `budget_spent`, `dag`, `stage_allocator` (the
exact supplied allocator's `report()`), `direct` (`n_samples`, `first_success`),
`accepted_completion` when solved, and `pilot` (`attempt_id`, `policy`,
`stage_tokens`, `stage_calls`, `prefix_tokens`, `prefix_replayed`). The harness
must update its supplied allocator, not replace it with hidden per-task state.
Prefix replay must preserve direct metadata and accepted proof, charge logical
calls, and report only newly incurred inference tokens. Driver journal event
names `run_initialized`, `task_started`, and `task_completed` are reserved; harness
telemetry may use other names within the active task.

`run_pilot` accepts injected task data, source/identity providers and a
`runner_factory(args)` context manager yielding a scripted `run(**kwargs)`.
`tests/test_pilot_minif2f.py` exercises single-prefix pairing, early proof replay,
per-arm persistence/isolation, rotation, token/call attribution, wrapper wiring,
check-only, metadata queries, strict config/source/selection checks, stale locks,
corrupt/legacy artifacts, crash immediately after task start, incomplete arm work,
and completed-event recovery after checkpoint-write failure. All model/Lean
constructors in the wrapper test are replaced with stubs. These are driver
contract tests. `tests/test_pilot_harness.py` additionally runs the actual runtime,
proposer, and live driver adapter with only external inference/verifier I/O
replaced. It checks prefix replay, real DAG construction, paid planner retries,
free-body versus paid-window observations, recursive sibling/ancestor reserves,
flat continuations after assembly, interrupted windows, and completed-journal
resume. This does not establish Lean/backend correctness or benchmark accuracy.

## Implemented allocation policy

- **Flat:** buy complete root sampling windows until proved or unaffordable.
- **Fixed:** after a failed window, attempt one widest affordable decomposition
  per node. After the root's structural attempt, spend remaining whole windows
  on flat root continuation. Non-root nodes receive one child window before
  considering a split; there is no non-root direct-posterior continuation.
- **Adaptive:** choose the lowest `reserve - value * predicted_gain` against a
  zero-cost stop action. Root actions include direct continuation; deeper nodes
  consider decomposition versus stop after their child window. A node attempts
  decomposition at most once. Width is bounded by the configured/proposer limits
  and decays with depth, with minimum candidate width two.

A split requires funding **all allowed planner retries, all purchased child
windows, and one parent assembly window**. Reservations do not spend calls.
Unused width, early successes, and unused retries release slack. Depth-first
recursion may spend that slack but cannot use outstanding sibling or ancestor
assembly reservations. With no fixed depth cap, further splitting remains
subject to affordability, policy decisions, and the proposer's strict
signature-word-count shrinking rule for non-root goals. This is a syntactic
size heuristic, not a proof of semantic simplification.

Proposed bodies are checked before paid child sampling. Free accepted bodies do
not train the paid-child posterior. Assembly requires at least one proved
dependency and is itself verifier-gated; admitted proposals are not proofs.
Duplicate signatures may share nodes, subject to DAG cycle prevention.

Only completed paid windows (including early success) update stage estimates;
interrupted windows do not become failures. Planner observations mean admission
of dependencies per completed proposal. Trace records separate started calls
from completed token reports; unreported expenditure after an error is unknown.
`stage_calls` counts actual started calls, whereas `samples`/`budget_spent`
include the logically replayed prefix. `prefix_tokens` is zero for replay;
use the driver's separate prefix record for attribution. Direct success returns
an accepted completion suffix; structural success returns the complete accepted
declaration block in `accepted_completion`.

**Important limitation:** under the default window=4, value=24 and unit costs,
cold structural priors make every affordable decomposition margin positive
(width 2: +8.5; width 3: +11.75). Direct observations cannot change these
structural priors. With isolated per-arm training and no exploration, the
adaptive arm cannot make its first purchase and remains sampling/stop only.
See `docs/pilot_incident_2026-09-17.md` for the live-run investigation. The favorable-prior
unit test establishes that BUY executes correctly, not that real evidence will
make it fire. The decomposition gain surrogate also omits free planner-body
successes and assumes stage independence. A pilot must inspect decisions and
observations before committing to a full benchmark. This implementation does
not add family pooling, learned GNN routing, or coarse-graining.
