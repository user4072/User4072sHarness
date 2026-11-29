# Experimental proof-organization controller

Status: implemented, scripted tests passing; **no live benchmark accuracy result**.
The implementation is isolated in `experiments/controller/`: the pilot hashes every Python
file under `ach/`, so even adding an unused module there changes its resume identity.
Implementation and benchmark artifacts of the earlier runs are not migrated.

## Scope and claims

This is an executable theorem-proving-specific interpretation of parts of
`Adaptive_Cognitive_Harness.md`, not a complete realization of its open-ended
research vision. It does not train a GNN, produce optimal graph organizations,
implement a Lean tactic-state search, or establish a new scientific contribution.
A declaration is a node; a kernel-accepted declaration is a solved state. Nodes
share the frozen local model but have separate goals, histories, and inboxes.

The former review incorrectly described R as remaining proof work in a proposed
implementation. Proposal section 19 defines **R as communication cost**; v22
preserves this definition. Existing general energy code was not globally absent.

## Runtime and action IR

`experiments/controller/runtime.py` defines `Goal`, typed `Op`/`Action`, `OrgConfig`, and
`OrgHarness`. An iterative global frontier dispatches SAMPLE, DECOMPOSE, ASSEMBLE,
REUSE, and SHORTCUT instructions. Stopping is controller termination. This is a
small proving ISA, not integration of all general-runtime ISA operations.

1. Consider reachable unresolved nodes, not a recursive DFS stack.
2. Enumerate affordable sampling, structure, retrieval, and shortcut actions.
3. Select a fixed-control action or minimize the adaptive surrogate against STOP.
4. Execute, check the unchanged target, account resources, deliver local evidence.
5. Recompute the frontier. Failure can cause new plans with unique declaration
   names. `max_depth=None` removes a fixed depth cap, but nodes, calls, checks,
   revisions, actions, and elapsed-time thresholds still bound the computation.
6. Detached unresolved subgraphs sleep; proof/dependency messages wake parents.
   Shared dependencies remain accessible. Graph history is retained for auditing.

There is no guarantee every available child receives budget or that the greedy
frontier avoids starvation. Width is capped by configuration and remaining node
capacity, not learned. Textual proposition size is no longer imposed as a
semantic measure of remaining proof difficulty.

## Energy: explicit but heuristic

Each candidate records predicted marginal terms:

`delta_E = alpha * delta_C + beta * delta_U + gamma * delta_R + delta * delta_S`

- C: anticipated model calls plus token-price and verifier-check-price terms.
- U: negative predicted progress, using a family/action Beta mean, local failures,
  a depth discount, and a bounded last-message adjustment.
- R: anticipated dependency communication units.
- S: proposed nodes/edges.

These are heuristic estimates, not physically measured energy, entropy, proof
distance, calibrated success guarantees, or the global minimum. The endpoint
report separately records actual priced expenditure, root unresolved status,
delivered messages, and the active contracted structure. Endpoint terms and
candidate estimates are not interchangeable.

Structural cold start is addressed by **bounded paid exploration** after two
further unsuccessful samples/assembly attempts at a node, once its dependencies
have been tried or proved. It can request subsequent revisions up to
`max_replans`. Such actions are explicitly labelled
`bounded_structural_exploration`; they may have positive predicted energy and
must not be reported as energy-minimizing purchases. Exploration and nonlocal
shortcut edges are separate mechanisms.

## Messages and topology

Typed verdict messages contain source, target, proved/failed kind, and failure
count. Parent inboxes retain the last four messages. These affect candidate
values, sampled prompts and subsequent planner context, and wake parents.
Messages are not a GNN or independent probability factors. Their present
adjustment factors are hand-selected and need ablation/calibration.

SHORTCUT links an already-proved nonlocal node to a goal; reachability checks
prevent cycles. This is bounded deterministic exploration, not a learned
similarity selector. Exact declaration identity enables conservative merging;
alpha-normalized signatures are not trusted as semantic equality.

## Coarse-graining and memory

On a verified parent, contraction removes its active internal dependency edges,
retains the complete certificate and archived member IDs, and represents it as
one active macro node. Assembly combines topologically ordered certificates
while deduplicating identical shared declarations and refusing conflicts.
This is proof-certificate contraction, not discovery of generalized mathematics.

`OrganizationMemory` provides bounded exact-context/statement macros, provenance,
family/action counts, and repetition-based tactic candidates. Reuse reconstructs
the exact original target from guarded declaration blocks and rechecks it.
Counts never certify a proof. Failed checks cannot become successes through
message propagation or retrieval.

Procedural compilation means only promoting repeated identical argument-free
allowlisted tactics to executable candidates. Other valid proofs remain macros;
not being compilable does not invalidate a verified proof. No gradients, tiny
models, generalized tactic synthesis, or GNN value head are implemented.

Decomposition feedback is delayed until the parent outcome rather than updated
on syntactic admission. It is observational credit (the retained dependency
revision of a proved parent), not proof that the dependencies caused success.

## Resources and soundness boundaries

- Hard counters: model calls, verifier checks, total created nodes, delivered
  messages, action steps, revisions and optional depth.
- Soft thresholds: tokens and wall time, checked between operations. A final
  response can overshoot a token threshold. In-flight calls/checks use backend
  timeouts and are not preempted by the runtime deadline.
- Recorded: actual returned tokens, calls including planner retries, verifier
  seconds, elapsed time, messages, contractions and action candidates.
- Memory uses bounded FIFO entries, text, provenance and counters; the proof DAG
  and trace are not an OS RAM quota. No GPU-memory reduction is claimed.
- Generated-body restrictions reject unsupported commands conservatively; they
  are not a Lean execution sandbox. Run untrusted model code under a restricted
  account/environment without secrets or network access. Dataset/import context
  must be trusted. Tests use scripted verifiers and do not establish Lean soundness.

## Benchmark protocol

`experiments/controller/benchmark.py` runs **flat, fixed and adaptive with independent
random draws**, identical configured ceilings and separate memories. There is no
shared direct prefix, so these are not the paired-prefix v21 numbers. Real token
spend may differ. Fixed is the specified deterministic breadth-first control,
not the historical v19 fixed pipeline.

By default, per-arm memory is **empty and frozen**. This prevents test-to-test
learning but also means memory/compilation and learned family priors cannot show
benefit in the default run. `--online-memory` enables ordered test transfer and
is labelled a different protocol, not conventional held-out evaluation. No
reference proof or benchmark answer is fed into the controller. Memorization in
the pretrained model remains unknown. Train/dev memory import is not yet exposed:
it needs split-disjoint provenance checks before a held-out learning claim.

A real run requires local Ollama model-digest lookup, existing dataset and Lean
REPL/Mathlib environment. `--check-only` does not initialize inference or Lean.
The journal captures source/model/config/selection identities and per-arm memory.
Resume restores completed arms; an unmatched paid task is refused rather than
silently regenerated. A crash inside an arm still needs explicit linked recovery,
which is **not implemented**. `--stop-after` allows clean bounded batches.

### Commands (repository root, Python 3.12 venv)

```sh
.venv/Scripts/python.exe -m experiments.controller.benchmark --check-only --limit 15 --stratify --output results/v22_pilot.json
.venv/Scripts/python.exe -m pytest tests/test_controller_runtime.py tests/test_controller_memory.py tests/test_controller_benchmark.py -q
```

After a separate Lean-backed smoke and review of costs, a short live batch is:

```sh
.venv/Scripts/python.exe -m experiments.controller.benchmark --limit 15 --stratify --stop-after 3 --output results/v22_pilot.json
.venv/Scripts/python.exe -m experiments.controller.benchmark --limit 15 --stratify --stop-after 3 --output results/v22_pilot.json --resume
```

These commands are instructions, **not evidence a GPU run was launched**.
`--stop-after 3` means three completed task/arm units, not three full theorems.
Keep identical experimental flags on resume. Never delete a journal or steal a
lock to bypass an incomplete task.

On this Windows installation `PYTHONPATH=.` alone hides user-installed pytest.
Validation succeeded with the venv executable directly and with a Windows
semicolon-separated PYTHONPATH containing the repository, venv site-packages,
and the existing Python 3.12 user site-packages. Avoid claiming a fully isolated
dependency environment until that environment setup is cleaned up independently.

## Evaluation gates before a long run

1. Scripted mechanism tests: actual decomposition, revisions, messages,
   contraction, reuse, target preservation, accounting, resume and controls.
2. Lean-backed smoke: inspect certificate acceptance and representative rejected
   candidates; synthetic verifier tests cannot substitute for this.
3. Small local pilot: check *activation counts*, root repairs, extra spend and
   error rates. Do not run 244 tasks if structure never helps or accounting fails.
4. Separate ablations with new outputs: `--no-messages`, `--no-coarse-grain`,
   `--no-skills`, `--no-shortcuts`, `--no-learning`. Do not toggle a resumed run.
5. Evaluate trained organizational memory on disjoint held-out data only after
   implementing provenance-checked memory import. Report online transfer separately.
6. Compare accuracy versus actual calls, tokens and verifier time, with uncertainty
   intervals and repeated/controlled sampling. Do not pool v19/v21/v22 versions
   or infer statistical advantage from a single pilot.

Remaining research gaps: calibrated node-specific value, global energy-optimal
restructuring, learned width/frontier selection, generalized skill induction,
GNN message passing, proof-state metavariable search, preemptive resource caps,
train/dev memory import, and mid-arm crash recovery. These remain explicit,
rather than being renamed as already solved mechanisms.
