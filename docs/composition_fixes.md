# Composition repairs: why depth and children stalled, and what changed

Date: 2026-11-30. This document records the diagnosis of the depth /
children bottleneck and the harness repairs that answer it. Every claim
cites either a result artifact under `results/` (gitignored, local) or a
test in the repository.

## 1. The diagnosis

The composition analysis measured why `all-children-proved`
roots fail. Re-reading the artifacts located the causal chain in the
*live harness*, not in the offline pipeline:

| # | Flaw | Evidence |
| - | ---- | -------- |
| 1 | Proposed children are kernel-checked with Lean's `autoImplicit` on, so a child that names a parent variable without binding it still compiles — as a fresh implicitly quantified lemma that says nothing about its goal. The DAG then reports "every child PROVED" for a useless structure. | `results/v24_composition_nearmisses.json`: 33 of 53 near-miss children carry `conclusion_shared_symbols == []`; the strict re-check (`results/v24_strict_all.json`) keeps only 84 of 92. |
| 2 | The repair for #1 existed only offline (`experiments/lift_children.py`): close the child over the parent's binders and replay its proof. 47 of 53 audited children lift cleanly at zero model cost. The live harness never did this. | `results/v24_lift.json` |
| 3 | The harness spent assembly draws on children whose conclusions share no identifier with the root's conclusion. Composition against such children converted 0 of 17 roots; 24 of the 68 assembly draws the run spent on near-misses went to exactly this class. | the audited spend rule; `results/v24_composition_summary.json` |
| 4 | The assembly prompt offered proved children as preceding declarations but never said they were usable — across 102 model draws, zero accepted bodies cited a child. | `results/v24_model_guided.json` (both conversions are fresh proofs that cite no child) |
| 5 | One planner-draw exception (timeout, transport) aborted the whole root: `LemmaProposer.propose` had no per-draw guard. Three depth-2 roots stalled >900 s on a single draw and were lost with zero samples; one depth-2 row records `samples: 0`. | `experiments/depth2.py` docstring; `results/v24_depth2.json` row `amc12b_2020_p21` |
| 6 | The depth-2 run stopped after 6 of its 20 roots, and its single closure proposed zero level-2 children and verified without its preamble — a fresh proof in disguise, not a composition. | `results/v24_depth2.json` (6 rows); `results/v24_depth2_ablation.json` (`level2_children: 0`, `cites_premise: []`, `without_preamble_verified: true`) |

The binding constraint the analysis names — "what the planner proposes, not
how it is assembled" — is therefore operationalized as four harness-level
mechanisms plus one robustness fix.

## 2. The repairs

All four mechanisms live in `ach/proving/harness.py` (the pilot harness
inherits them; `PilotHarness._package` applies the relevance rule to its
own proposal path). Each is a constructor flag so an ablation can price
them separately:

* **`strict_children=True`** — every depth ≥ 1 declaration is checked
  under `set_option autoImplicit false in` (`ach/proving/binders.py`).
  The `in` modifier scopes the option to exactly one command, so the
  shared REPL session never inherits it, and the root keeps the
  benchmark's own checking semantics. Disconnection now fails the child
  check with "unknown identifier" errors, which `error_feedback` then
  feeds back to the sampler.
* **`auto_lift=True`** — when a strict child check fails, the harness
  mechanically closes the child over the parent's binders, replays its
  proof after the matching `intro`, and re-checks the lifted form
  (`binders.lift_child`). On success the node is PROVED with the lifted,
  connection-preserving statement (`node.lifted` in the DAG record), so
  every later composition sees the child exactly as the kernel accepted
  it. Zero model draws.
* **`relevance_gate=True`** — proposals whose conclusion shares no
  identifier with the parent's conclusion (the audited rule from
  `experiments/extract_nearmisses.py`) are dropped before any child
  window is bought; an entirely irrelevant round ends the decomposition
  attempt with the planning draws honestly charged. A parent whose
  proved deps are all irrelevant gets its assembly window refused
  (`irrelevant_children` guard) instead of spending samples on a
  composition the audit measured at zero conversions.
* **`compose_note=True`** — the assembly prompt now states that the
  preceding lemmas are kernel-checked and meant to be used by name. The
  note rides in the prompt only; no checked code contains it.
* **`LemmaProposer(catch_draw_errors=True)`** (opt-in; the depth-2
  driver enables it) — a failed planner draw is accounted and the tries
  cap continues, instead of aborting the root. The controller's and the
  pilot's abort-trace contracts are unchanged (default stays `False`).

Telemetry added to every record: `irrelevant_dropped`, `lifted_children`,
and `lifted` per DAG node.

## 3. Verification

* `tests/test_proving_binders.py` — unit tests for the binder helpers and
  the relevance rule, plus a real-kernel integration test (skipped when
  `lean_env/` is absent) that reproduces the audited failure live: the
  disconnected child compiles under the default options, fails the strict
  check, and passes after the mechanical lift.
* `tests/test_composition_repairs.py` — one test per mechanism: relevant
  subset kept with drops counted, an entirely irrelevant round refused
  with draws charged, a disconnected child lifted into the parent's
  binders, the strict prefix scoping children but never the root's own
  declaration, the assembly refusal leaving the budget untouched, the
  compose note riding in prompts only, and the planner exception
  semantics under both flag settings.
* The fixture statements in `tests/test_proof_harness.py` were made
  gate-compatible (the synthetic root's conclusion now shares an
  identifier with its planned children) so the whole mechanism suite
  runs with the new defaults on.

## 4. Resuming the depth-2 experiment

The driver resumes from its checkpoint (done roots are skipped), so the
14 remaining roots continue with:

```
.venv/Scripts/python.exe -m experiments.depth2
```

The four mechanisms are ablatable from the same command line
(`--no-strict-children`, `--no-auto-lift`, `--no-relevance-gate`,
`--no-compose-note`), and the run's `config` block records them. A
pre-existing row keeps its original semantics on resume; pass `--force`
to re-run a root under the repaired harness.

## 5. What to expect

The strict gate converts the audited "all children proved" signal from a
false positive into a real one: either children lift (and composition
finally has connected premises), or they fail fast (and the budget goes
somewhere useful). The relevance gate removes the measured zero-yield
spend. Neither manufactures proofs — the kernel remains the only judge —
but both stop the harness from paying for structure the audit already
showed to be dead. The depth-2 numbers should be re-measured on the
resumed run before any claim is updated in the results narrative.

## 6. Live validation (2026-11-30, smoke budget, scratch checkpoint)

Two depth-2 roots were run against the local Goedel-Prover-V2-8B with the
repaired harness (`results/v24_depth2_smoke.json`, budget 20, node
samples 2 — a smoke, not a measured experiment):

* `amc12a_2003_p5` — the planner degenerated (two draws, ~400 tokens
  each, no parseable lemmas); the harness charged both draws honestly and
  resolved `planner_unhelpful` with no children. This is the known
  emission failure mode, not a harness defect.
* `mathd_numbertheory_764` — the planner proposed three children (modular
  sums over ZMod 7/5/11 for a root about a ZMod-p sum), the relevance
  gate kept all three (`irrelevant_dropped: 0`), each child received its
  sampling window, the depth-2 replan was refused by the budget guard,
  and the run resolved `budget_guard` with exact accounting (19.0 of 20).
  The children failed on their own merits — kernel-rejected tactic
  bodies, no interface errors — which is the model-capability frontier,
  not the repaired interface.

## 7. Depth-2 verdict and the flaws it exposed (2026-11-30)

The repaired depth-2 arm ran 10 of its 14 roots at full protocol before
being stopped (`results/v24_depth2_repaired.json`; the six pre-repair
rows live in `results/v24_depth2.json`). Result: **1 closure in 10**
(`amc12a_2003_p5`), and the ablation shows that closure is a fresh proof
— it verifies without the lifted preamble and cites no child. The
composition hypothesis is unsupported even with a correct interface.

The run did expose concrete flaws, which is its lasting value:

| # | Flaw | Evidence |
|---|------|----------|
| F1 | Planner emission degenerates and the draw is truncated to nothing | 3 of 10 roots died in <10 s with `planner_unhelpful`: 571/1182/1269 total tokens across 1-3 draws (~200-400 tokens per draw, against 20-40 k when the planner works). Root cause: the planner engine's `stop=["sorry"]` — the model's sorry pretraining prior triggers the stop token and cuts the reply to an empty fragment. **Fixed**: the stop list was removed from all seven planner constructions; the parser already drops sorry-bodied lemmas, so the stop token only destroyed draws. |
| F2 | Assembly never cites proved children | Two roots with 4 of 5 children PROVED still failed their root (`induction_pord1p1on2powklt5on2`, `amc12a_2020_p4`); the one closure cites nothing. This is model behavior, not interface: the compose note, lifted entries, and kernel-valid premises are all in the prompt. |
| F3 | Child goals are as hard as the theorem | Children failed in most rows (`mathd_numbertheory_764`: 5 of 6 nodes FAILED at budget 36). A child is a new theorem; the frozen 8B prover cannot write it more often than the root. |
| F4 | The depth-2 budget is undersized | Several roots exhausted the 36-unit budget mid-DAG (`resolve=budget_guard`), so the arm undercounts what depth 2 could do with more samples per root. |

**Consequence.** The depth/children direction is closed as an accuracy
lever. The machinery stays (it is correct and cheap), but no further
structural work is justified by these numbers.

## 8. Handoff: what is being measured instead

Two probes now target the flaws with measured headroom:

* `experiments/raw_protocol_probe.py` — samples stored misses in the
  model's native raw-completion mode (identity template). The chat
  protocol wasted 27 of 56 failed draws on no code block; this measures
  whether the emission, not the model, is the loss.
* `experiments/floor_expansion_probe.py` — replays the empty-draft floor
  on the stored misses with an extended tactic portfolio (kernel only,
  no model). The 2/84 floor may be instrument-limited; this measures it.

### Probe results (first readout)

**Floor expansion** (`experiments/floor_expansion_probe.py`, all 84
misses, kernel only): the base 18-tactic floor closes its known 2; the
extended portfolio (`push_cast`, `exact_mod_cast`, `polyrith`, `gcongr`,
`aesop`, ...) adds **one new theorem — `mathd_numbertheory_135`, closed
by `aesop`**. Floor: 3/84 (3.6%) at zero model cost. `aesop` is now the
last entry of `BASE_TACTICS`; the reported gradient (43.8% / 7.1% /
2.4%) remains the original 18-tactic instrument for comparability.

**Raw-completion protocol** (`experiments/raw_protocol_probe.py`, all
20 sampled misses, 160 draws at K=8) — **complete**:

| measure | chat protocol (audit) | raw completion |
|---|---|---|
| usable tactic code | 52% (29/56 draws) | **82.5% (132/160)** |
| bare-sorry bodies | 30% (17/56) | 16.9% (27/160) |
| no code at all | **48% (27/56)** | **0.6% (1/160)** |
| recovered missed theorems at K=8 | 0 (B-arm stream) | **2/20 (10%)** |

The two recoveries are
`algebra_apbpcpcageq3_sumaonsqrtapbgeq3onsqrt2` (draw 3) and
`amc12_2001_p21` (draw 8); neither is floor-closable, so the protocol
recovers theorems the other instruments cannot. The emission loss — the
largest single measured failure mode — is **confirmed recoverable by
changing the protocol, not the model**.

Caveats: the chat arm is the stored B stream (unpaired), the recoveries
are 2/20 (exact McNemar on the discordant pair is p = 0.5 — directional,
not significant), and a full 84-miss raw pass would cost roughly 40
GPU-hours at K=8, so the rate is an estimate, not a benchmark.
