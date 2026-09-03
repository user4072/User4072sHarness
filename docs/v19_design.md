# v19 Design — Cross-Task Skill Reuse and Verifier-Error Feedback

**Status:** drafted, not implemented — blocked on the v18 retry arm finishing
**Scope:** two mechanisms, one experiment, full miniF2F test split (244)
**Spec anchors:** Adaptive_Cognitive_Harness.md §14/§15 (memory→skill→
compilation), §22 (coarse-graining), §9.1/§29/§30 (local interaction,
information value, message content), §41 (no organizational decoration),
§48 (baseline purity)

---

## 1. Why v19 exists

v18 measured the harness on miniF2F-18 with two planner arms. Final
single-draw numbers (pilot, `results/v18_minif2f_pilot.md`):

    A (pass@1)            0.389
    B (pass@K fixed)      0.556
    C (adaptive)          0.556     (saves ~43% of samples vs fixed K=8)
    D (proof DAG)         0.556     (0 repairs over B; 8 planner calls,
                                    5 decompositions, none rescued)

Two structural facts motivate v19:

1. **The library never fires.** 0 skill hits, 0 premise hits across all
   runs to date. Root lookup (`_try_skill`) requires the *same theorem*
   twice; the premise channel requires *similar* propositions to be
   offered-and-used. Neither channel can demonstrate the spec's
   compilation claim (§15) at benchmark scale.
2. **The verifier's error signal is discarded.** `VerifyResult.errors`
   carries structured kernel diagnostics for every failed sample, and
   `_prove_directly` throws them away. The spec's local-interaction
   idea (§9.1) has a minimal honest form here: a failed attempt
   *telling the next attempt what not to do*.

v19 makes the harness accumulate knowledge across the 244-theorem run
and lets failed attempts communicate — then measures both against the
v18-protocol ablations.

## 2. Mechanism A — node-level skill reuse (compilation, H4)

### What already exists

- `signature_key(text)` (syntax.py): name-independent proposition
  identity (strips declaration name + proof body, collapses
  whitespace). Two declarations with the same key state the same
  proposition — this is the cross-task matching key, already used for
  within-run merge (§26) and library keys.
- `LemmaLibrary.add/lookup/record_use/remove/prune`: persistent store
  keyed by `signature_key`; `_consolidate` stores every *proved DAG
  node* (statement + kernel-verified proof) with `source_task`.
- `_try_skill` (harness.py): root-only skill path — lookup, charge
  `skill_cost`, **re-verify the stored proof with the kernel**, on
  success resolve with zero samples; on failure `remove` the entry
  (stale entries are dead weight).

### The gap

`lookup` is attempted only for the root statement. A subgoal proposed
during theorem B's decomposition whose proposition matches a lemma
proved during theorem A is re-sampled from scratch. Cross-theorem
reuse of *auxiliary lemma propositions* — the spec's "compiled
skill" — can never fire.

### Design

In `_solve_node`, for every node with `depth > 0`, before
`_prove_directly`:

    _try_node_skill(dag, node, context, record, state, pool):

1. `entry = library.lookup(context, node.statement)` — signature
   match against every stored proposition (miniF2F shares one context,
   so context is never the blocker).
2. No hit → return False (sampling proceeds; nothing charged).
3. Hit → charge `skill_cost` (same ledger discipline as root);
   `check = verifier.check(entry["proof_text"])`;
   `library.record_use(key, check.verified)`.
4. Verified → node becomes `PROVED` with `node.proof_text =
   entry["proof_text"]`, **zero samples**, `state["skill_reuses"] += 1`,
   record `skill_sources` (the `source_task` of the reused entry) for
   reuse-distance analysis, `sm.begin_skill(node_id=...)` (mid-path
   skill is a tier-0 transition; run level stays as-is).
5. Stale → `library.remove(key)` (existing discipline), continue to
   sampling.

Root is unchanged: `solve()`'s `_try_skill` already runs before the
direct phase.

### Purity constraints

- Arms A/B/C never touch the library; a root skill hit resolves
  before sampling exactly as in v16/v18 semantics (`skill_hit`,
  structure "skill", D true). The B-vs-D comparison stays paired.
- Within a run, `sig_index` merge already dedupes repeated
  propositions; the library adds only the *cross-theorem* channel.
- Skill hits are charged (`skill_cost`) — reuse is cheaper than
  sampling, never free, and re-verification keeps the kernel the
  sole arbiter (§41: no message matters unless it changes what gets
  compiled — here it replaces compilation with a cached, re-checked
  artifact).

### What this delivers (hypotheses)

- **H4 (skill consolidation):** count of node-level reuses at 244
  scale; token/sample savings per hit (a hit replaces up to
  `node_samples` model draws).
- **H5 (coarse-graining, honestly reframed):** proved subgoals
  compressed into reusable macro-blocks consumed by later theorems —
  the library *is* the meso-scale layer. Depth-2 trees remain out of
  scope (planner degeneration compounds; measured in v18).
- **H3 (runtime learning):** skill reuse is the runtime-learning
  signal; first-half vs second-half analysis below.

## 3. Mechanism B — verifier-error feedback (local interaction, H8-lite)

### Design

`_prove_directly` keeps each failed sample's `VerifyResult.errors`
per node. From the node's *second* sample on, the prompt gains a
compact digest of the previous failures as a Lean comment block,
placed **between the import context and the declarations**:

    /- kernel rejected earlier attempts on this goal:
       error: tactic 'omega' failed ... (cap: last 3 errors,
       200 chars each, whitespace-normalized) -/
    <extras/deps declarations>
    <node statement> := by ...

Why this position: the dpskcot engine takes everything after the
prompt fence as the statement region and passes it into the chat
message; the comment lands before `last_declaration(...)` finds the
goal, so the splice gate (header reproduction) is unaffected, and
`check_code` never contains the note — verification is untouched.

Only the structural phase uses feedback:

- **Node samples** (`_prove_directly`): enabled.
- **Direct phase** (`_direct_phase`): **never** — arms A/B/C stay
  mechanism-free; the paired B-vs-D stream invariant is preserved.
- Planner prompts: phase-2 option, off by default (raw-completion
  protocol is fragile enough as measured).

Flag: `ProofHarness(error_feedback=True)`; experiment flag
`--error-feedback/--no-error-feedback`. Digest is charged through
normal prompt-token accounting (the engine's token stats include
prompt tokens).

### Honest expectations

- 119 completion calls produced only 52 parseable blocks (43.7%) in
  v18; longer prompts could *worsen* parsing. That is exactly what
  the ablation must catch — the mechanism ships with its own control.
- The model's chat mode is protocol-brittle; a comment preamble is a
  small, structured perturbation, not a new protocol.

## 4. Protocol — arms, ablations, and time

All runs use the same 244-theorem split, K=8, budget 24, retry
planner (v18 retry-arm configuration), fresh lemma library at start
(cross-theorem learning accumulates *within* the run; no seeding from
v18 libraries).

| Run | Config | Size | Est. wall-time |
|---|---|---|---|
| v19-full | skill reuse + error feedback | 244 | ~3.2 days |
| v19-nolib | `--library ''` (no reuse, no premises; feedback on) | 100 | ~1.3 days |
| v19-nofb | skill reuse on, feedback off | 100 | ~1.3 days |

Estimates from the pilot's 18.9 min/theorem average; skill reuse
should shorten later theorems. Recommended matrix: the three above
(difference-in-differences isolates each mechanism). If patience
allows, run both ablations at 244 for matched-pair statistics.

Order effects are real and reported, not hidden: the fixed miniF2F
order is the deployment-honest protocol (a harness that accumulates
as it works); the telemetry below measures the learning curve
explicitly. A reversed-order run is listed as optional future work.

## 5. Telemetry and statistics

Per record: `skill_reuses`, `skill_sources` (task ids + their run
index), `feedback_uses`. Counters sidecar: `library_size` after every
theorem (growth curve), cumulative reuses, feedback injections.

- **Headline:** paired B vs D on v19-full-244 (repairs/breaks,
  exact McNemar) — the v16 flagship analysis at 244 scale, with the
  two mechanisms live.
- **H4:** reuse count, reuse distance (theorem-index delta), tokens
  saved per hit vs matched non-hit nodes.
- **H3:** first-half vs second-half D rate and tokens/theorem;
  library growth curve.
- **H5:** path/level distributions per miniF2F family (the
  difficulty axis FormalMATH-easy could not provide).
- **H8-lite:** within-node sample success rates with feedback vs
  without; arm-level check via v19-nofb.
- Splice integrity: counters for parse-rate/header-rate with
  feedback on vs off (does the comment preamble hurt the protocol?).

## 6. Risks (stated before running)

1. **Skill reuse may fire rarely** — if model-proposed aux lemmas are
   theorem-specific, the count stays near zero. Then the premise
   channel and the honest count are the result; the mechanism is
   still correct and cheap. Either outcome is reportable.
2. **Feedback may hurt** the parse/splice rate (43.7% baseline). The
   nofb ablation is the guard; if it hurts, it ships as an honest
   negative.
3. **Kernel re-verification cost:** every hit pays one `check`
   (timeout 300 s ceiling, typically seconds). Still far cheaper
   than up to 4 samples.
4. **Runtime:** days, not hours. Fully resume-safe via the existing
   checkpoint protocol; detached launchers; the user's GPU is
   otherwise idle during these runs only if they say so.

## 7. Implementation checklist

1. `ach/proving/harness.py`
   - `_try_node_skill(...)` + call at top of `_solve_node` for
     `depth > 0`.
   - `error_feedback: bool = False` constructor param; per-node
     error accumulation + digest builder in `_prove_directly`.
   - `state["skill_reuses"]`, `record["skill_reuses"]`,
     `record["skill_sources"]`, `record["feedback_uses"]`.
2. `experiments/v19_minif2f_full.py` — clone of v18 with new flags,
   `--limit 0` default (244), own output/library paths, extended
   sidecar telemetry, per-theorem `library_size` snapshot.
3. `scripts/run_v19_full_detached.ps1` — detached launcher (chain
   pattern from `run_v18_retry_chain.ps1`).
4. Tests (`tests/test_v19_mechanisms.py`):
   - skill reuse: seeded library with same-proposition/different-name
     entry → child PROVED, 0 samples, charged `skill_cost`,
     `record_use` called, mid-path state recorded.
   - stale entry: stored proof no longer verifies → removed, node
     falls back to sampling.
   - no match: unchanged behavior.
   - feedback: scripted verifier/engine — digest appears from the
     2nd sample on, never in `check_code`, never in direct-phase
     prompts (A/B/C purity), flag off → absent.
   - ledger: skill hits and feedback tokens charged.
5. Paper: v19 is the *follow-up* result set; the current paper keeps
   v15-v18. If v19-full shows reuse/repair signal, it becomes the
   second paper's headline with the H1-H8 scorecard from the spec.

## 8. Launch plan (blocked on v18 retry arm)

1. Retry arm completes → run `scripts/compare_v18_arms.py`, splice
   the paper with the retry arm, commit the ablation table.
2. Implement checklist (§7) with tests; full suite green.
3. Launch v19-full detached; ablations follow sequentially
   (another chain script, GPU never doubles up).
4. Mid-run check-ins via checkpoint + counters sidecar; the run is
   resumable and crash-safe.
