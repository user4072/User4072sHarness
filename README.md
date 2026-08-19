# Adaptive Cognitive Harness (ACH)

A model-agnostic cognitive runtime that dynamically organizes computation,
memory, communication, and resources around a task.

This repository implements the research specification in
[`Adaptive_Cognitive_Harness.md`](Adaptive_Cognitive_Harness.md). The LLM is
treated as one interchangeable inference engine among many; the Harness is the
architecture.

## Status

Phase 0 (formalization), Phase 1 (static harness), and Phase 2 (multi-agent)
are implemented:

- `ach/core/` — `TaskState`, `Agent`, `Decision`, `Message`, runtime loop,
  self-consistency uncertainty estimation
- `ach/inference/` — `InferenceEngine` interface, deterministic `MockEngine`
  (fallible, with task-dependent difficulty and calibrated/miscalibrated
  uncertainty regimes), `OllamaEngine` adapter (stdlib-only HTTP client)
- `ach/memory/` — memory store, lexical retrieval, consolidation
- `ach/scheduling/` — scheduler and global budget pool
- `ach/topology/` — agent graph, router (delivers messages into agent inboxes),
  similarity
- `ach/skills/` — skill library, discovery, execution

Adaptive mechanisms (spec §59):

- **Adaptive critic** — spawn an independent verifier only when measured
  uncertainty is high; the critic's verdict can override the solver.
- **Adaptive ensemble** — spawn extra solvers and take a majority vote only
  when uncertainty is high (Phase 2).
- **Harness-measured uncertainty** — when a model ignores the uncertainty
  protocol, the Harness measures it itself via self-consistency sampling.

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

Against a local Ollama model:

```sh
python -m experiments.v0_benchmark --engine ollama --model llama3.2:3b
python -m experiments.v1_multi_agent --engine ollama --model llama3.2:3b
```

## Roadmap

See Section 49 of the specification. Next phases: dynamic topology (Phase 3),
resource allocation (Phase 4), spawn/merge (Phase 5), metacognition (Phase 6),
skill consolidation (Phase 7), coarse-graining (Phase 8), runtime learning
(Phase 9), model independence (Phase 10).
