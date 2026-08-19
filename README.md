# Adaptive Cognitive Harness (ACH)

A model-agnostic cognitive runtime that dynamically organizes computation,
memory, communication, and resources around a task.

This repository implements the research specification in
[`Adaptive_Cognitive_Harness.md`](Adaptive_Cognitive_Harness.md). The LLM is
treated as one interchangeable inference engine among many; the Harness is the
architecture.

## Status

Phase 0 (formalization), Phase 1 (static harness), Phase 2 (multi-agent),
Phase 3 (dynamic topology), Phase 4 (resource allocation), Phase 5
(spawn/merge), and Phase 6 (metacognition) are implemented:

- `ach/core/` — `TaskState`, `Agent`, `Decision`, `Message`, runtime loop,
  self-consistency uncertainty estimation, arithmetic decomposition,
  `MetaMonitor` (self-evaluation and threshold adaptation)
- `ach/inference/` — `InferenceEngine` interface, deterministic `MockEngine`
  (fallible, with task-dependent difficulty and calibrated/miscalibrated
  uncertainty regimes), `OllamaEngine` adapter (stdlib-only HTTP client)
- `ach/memory/` — memory store, lexical retrieval, consolidation
- `ach/scheduling/` — scheduler with pluggable priority functions, global
  budget pool, uncertainty-based priority (Section 18)
- `ach/topology/` — agent graph, router (delivers messages into agent inboxes),
  similarity, `TopologyManager` (similarity edges, shortcuts, diversity)
- `ach/skills/` — skill library, discovery, execution

Adaptive mechanisms (spec §59):

- **Adaptive critic** — spawn an independent verifier only when measured
  uncertainty is high; the critic's verdict can override the solver.
- **Adaptive ensemble** — spawn extra solvers and take a majority vote only
  when uncertainty is high (Phase 2).
- **Harness-measured uncertainty** — when a model ignores the uncertainty
  protocol, the Harness measures it itself via self-consistency sampling.
- **Dynamic topology** (Phase 3) — similarity edges form and prune from live
  agent state; random shortcuts explore; critic corrections broadcast to
  graph neighbors.
- **Budget-aware scheduling** (Phase 4) — when budget is scarce,
  high-priority (uncertain) agents act first.
- **Decomposition & composition** (Phase 5) — compound tasks split into
  subtask agents and merged by a higher-level composer (Section 21).
- **Metacognition** (Phase 6) — the runtime logs every escalation and whether
  it changed the answer, then suggests a better uncertainty threshold
  (Section 28).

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

## Run tests

```sh
python -m pytest
```

## Experiments

### v0 — adaptive verification (spec §51)

One-shot vs fixed pipeline (always verify) vs adaptive critic:

```sh
python -m experiments.v0_benchmark --engine mock
python -m experiments.v0_benchmark --engine mock --mock-mode silent
```

`--mock-mode calibrated` (default) gives the model calibrated self-uncertainty;
`silent` simulates a protocol-ignoring model and forces the Harness to measure
uncertainty via self-consistency.

### v1 — fixed vs adaptive multi-agent organization (Phase 2)

One-shot vs fixed ensemble vs adaptive ensemble vs adaptive critic:

```sh
python -m experiments.v1_multi_agent --engine mock
```

### v2 — dynamic topology (Phase 3)

Similarity edges, shortcuts, broadcasts, and diversity under both escalation
mechanisms:

```sh
python -m experiments.v2_topology --engine mock
```

### v3 — budget-aware allocation (Phase 4)

Scarce budget with priority on vs off:

```sh
python -m experiments.v3_allocation
```

### v4 — decomposition & composition (Phase 5)

Compound arithmetic that defeats a single call:

```sh
python -m experiments.v4_decompose --engine mock
```

### v5 — metacognition (Phase 6)

The runtime observes its own escalations and adapts the threshold:

```sh
python -m experiments.v5_metacognition --engine mock
```

Against a local Ollama model:

```sh
python -m experiments.v0_benchmark --engine ollama --model llama3.2:3b
python -m experiments.v1_multi_agent --engine ollama --model llama3.2:3b
```

## Roadmap

See Section 49 of the specification. Next phases: skill consolidation
(Phase 7), coarse-graining (Phase 8), runtime learning (Phase 9), model
independence (Phase 10).
