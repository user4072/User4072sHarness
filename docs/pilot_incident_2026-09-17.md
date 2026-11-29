# Interrupted pilot investigation — 2026-09-17

## Status and provenance

The original `results/v21_pilot.*` artifacts are preserved. There are zero
completed theorem comparisons. No restart of the full pilot was performed
while investigating. The standalone diagnostics below are not benchmark rows
and must not be pooled into the original experiment.

## 1. Worker termination: cause unresolved

The pilot journal begins at 01:08:39 UTC and ends with a fixed-arm
`inference_started` event at 01:38:48 UTC. Neither Python worker nor Lean
process remained at inspection. stdout/stderr are empty, no attempt-aborted
record exists, and the trace lock remains. The lock is not evidence of a
currently running process.

Ollama's server log records 16 successful chat requests (about 108–110 seconds
each), a successful planner request, then HTTP 500 after 48.188 seconds at
05:09:36 +03:30 (01:39:36 UTC), followed by `cancel task`. Cancellation does
not establish causal direction: loss of the client can cause cancellation.
The request ended well below the configured 600-second client timeout.

Windows reported a boot time before the experiment; queries found no matching
shutdown, resource-exhaustion, or application-crash events in the inspected
01:25–02:00 UTC interval. Absence of those events does not exclude a kill or
native crash. No exit status was captured by the direct detached launch.

Current editor tool processes are in a Windows job. Querying the innermost
job returned flags 0x3000 (KILL_ON_JOB_CLOSE and SILENT_BREAKAWAY_OK). A harmless
detached child still reported job membership. Nested jobs may be involved;
this does NOT prove the original worker belonged to a kill-on-close job or
that editor cleanup killed it. DETACHED_PROCESS/CREATE_NEW_PROCESS_GROUP did
not establish independence from every job. The previous promise that the
worker would survive session closure was not verified.

`scripts/supervise_pilot.py` now captures a worker PID, stdout/stderr, exit code,
and timestamps without retries. It enables Python faulthandler in the worker.
Run the supervisor in an independent terminal for long experiments. It is not
a service: power loss or forced termination of the supervisor can still leave
a stale running status. The supervisor's own interrupted state explicitly does
not claim that its child stopped. No old exit code can be recovered this way.

## 2. Output truncation: reproduced, not a universal parser failure

Original recorded expenditure: 70,418 tokens from 16 completed proof calls
and one planner draw. An eighteenth inference started without a returned token
report. Fifteen proof-call totals were 4,385 and one was 4,344. These are total
tokens, not solely output tokens. Original raw replies were not journaled.

A new standalone sample of the SAME first theorem, `aime_1983_p1`, using the
matching cached Lean context and original 4096/8192 output/context settings:

- Context load: 12.24 seconds; inference: 116.08 seconds.
- Prompt tokens 289, output tokens 4096, total 4385.
- `done_reason=length`, no complete Lean block, empty extracted body.
- Lean rejected the empty completion; it did not time out.

Evidence: `results/v21_sample_diagnostic.json` and its diagnostic script.
This reproduces truncation; it does not prove every historical failure had
that cause. Missing code cannot be repaired by relaxing parser acceptance.

A separate actual-driver one-theorem run with output cap 8192/context 16384,
one shared sample and replay-only arms completed in 164.4 seconds:

- Output 3583 tokens, total 3872, `done_reason=stop`.
- Complete Lean block and matching original header, nonempty extracted body.
- No accepted proof; the driver completed normally.

Evidence: `results/v21_aime_8192_diagnostic.*`. This is execution success, not
proof success. Sampling was stochastic; because output was below even the old
cap, it does not establish that increasing the cap caused the different reply.

A seeded, temperature-zero diagnostic on the REAL cached `mathd_algebra_478`
returned a matched proof in 23.67 seconds and Lean verified it without errors.
Evidence: `results/v21_mathd_seeded_diagnostic.json` includes the raw response,
checked code, options and verdict. It is not a repeated-seed accuracy estimate.
An earlier trivial probe prompted with Mathlib but checked core-only; its
rejection is invalid evidence against the adapter and is excluded here.

Diagnostics consumed additional local inference resources. They are kept
separate from the original 70,418 recorded tokens and are not a free repair
of interrupted benchmark work.

## 3. Default adaptive cold start cannot buy structure

This is stronger than saying cold priors merely *might* discourage a purchase.
At window size 4, value 24, unit costs and structural means all 0.5:

- Width 2 reserve = 13; gain = 0.1875; margin = 13 - 24 * 0.1875 = +8.5.
- Width 3 reserve = 17; gain = 0.21875; margin = +11.75.
- Width 4 reserve = 21, unaffordable after the four-call prefix.

STOP has margin zero. Direct observations change neither structural estimates
nor these positive margins. Therefore no initial structural purchase can occur,
no child/planner/assembly observations are collected, and independent per-arm
learning leaves the adaptive arm trapped in sampling/stop across tasks. The
fixed arm's structural data deliberately does not train adaptive.

The original adaptive attempt stopped after 16 logical calls (four prefix +
twelve new); all failed. No adaptive DAG was created. A favorable-prior unit
test only establishes that the BUY execution path exists.

Do not restart this unchanged protocol to evaluate adaptive DAG depth. Choose
and preregister either a charged exploration policy or held-out structural
calibration, with explicit separation from test outcomes. This investigation
does not silently change priors, share test-arm observations, or add retries.

## Changes and next steps

- DpskProverEngine now exposes per-response block/header extraction flags,
  including no-block replies, without changing prompts or proof extraction.
- V21 inference events whitelist stop reason, input/output token counts,
  extraction flags and empty-completion status; raw payloads are not logged.
- Regression tests cover truncation telemetry, default cold-start refusal,
  actual supervisor exit capture and no overwrite/retry.

Before another full run: resolve exploration/calibration design, select one
output/context budget for all arms using separate development tasks, and use
the exit-capturing supervisor from a terminal outside the editor process tree.
Keep the original incomplete journal; its strict resume refusal is intentional.
Changes to source hashes mean new experiments need new output paths anyway.
