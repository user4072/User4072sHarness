# Adaptive Cognitive Harness (ACH)

A model-agnostic cognitive runtime that dynamically organizes computation,
memory, communication, and resources around a task.

This repository implements the research specification in
[`Adaptive_Cognitive_Harness.md`](Adaptive_Cognitive_Harness.md). The LLM is
treated as one interchangeable inference engine among many; the Harness is the
architecture.

## Status

Phase 0 (formalization) and Phase 1 (static harness) are implemented:

- `ach/core/` — `TaskState`, `Agent`, `Decision`, `Message`, runtime loop
- `ach/inference/` — `InferenceEngine` interface, deterministic `MockEngine`,
  `OllamaEngine` adapter (stdlib-only HTTP client)
- `ach/memory/` — memory store, lexical retrieval, consolidation
- `ach/scheduling/` — scheduler and global budget pool
- `ach/topology/` — agent graph, router, similarity
- `ach/skills/` — skill library, discovery, execution
- `experiments/v0_benchmark.py` — Baseline A (one-shot) vs Baseline D (harness)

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

## Run the v0 benchmark

Offline, with the deterministic mock engine:

```sh
python -m experiments.v0_benchmark --engine mock
```

Against a local Ollama model:

```sh
python -m experiments.v0_benchmark --engine ollama --model llama3.2:3b
```

## Roadmap

See Section 49 of the specification. Next phases: multi-agent (Phase 2),
dynamic topology (Phase 3), resource allocation (Phase 4), spawn/merge
(Phase 5), metacognition (Phase 6), skill consolidation (Phase 7),
coarse-graining (Phase 8), runtime learning (Phase 9), model independence
(Phase 10).
