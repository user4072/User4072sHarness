# Adaptive Cognitive Harness (ACH)

A model-agnostic cognitive runtime that dynamically organizes computation,
memory, communication, and resources around a task.

This repository implements the research specification in
[`Adaptive_Cognitive_Harness.md`](Adaptive_Cognitive_Harness.md). The LLM is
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
  regimes), `OllamaEngine` adapter (stdlib-only HTTP client)
- `ach/memory/` — memory store, lexical retrieval, consolidation
- `ach/core/uncertainty.py` — self-consistency estimation and majority vote

Adaptive mechanisms (spec §59):

- **Adaptive critic** — spawn an independent verifier only when measured
  uncertainty is high; the critic's verdict can override the solver.
- **Adaptive ensemble** — spawn extra solvers and take a majority vote only
  when uncertainty is high.
- **Harness-measured uncertainty** — when a model ignores the uncertainty
  protocol, the Harness measures it itself via self-consistency sampling.
- **Dynamic topology** — similarity edges form and prune from live agent
  state; random shortcuts explore; critic corrections broadcast to graph
  neighbors.
- **Budget-aware scheduling** — when budget is scarce, high-priority
  (uncertain) agents act first.
- **Decomposition & composition** — compound tasks split into subtask agents
  and merge into a higher-level composer (Section 21).
- **Metacognition** — the runtime logs every escalation and whether it
  changed the answer, then suggests a better uncertainty threshold
  (Section 28).
- **Skill consolidation** — repeated (task, answer) pairs compile into cached
  skills answered without inference (Sections 14-16).
- **Coarse-graining** — connected agent clusters compress into higher-level
  meta-agents (Sections 22-23).
- **Runtime learning** — the Harness searches its own policy space
  (threshold x mechanism), keeps the most efficient configuration, and
  persists it as JSON for later sessions.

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

Each phase has a demonstration experiment under `experiments/`:

| Experiment | Question | Command |
| ---------- | -------- | ------- |
| v0 (§51) | Adaptive verification beats fixed pipeline | `python -m experiments.v0_benchmark --engine mock` |
| v1 (Phase 2) | Fixed vs adaptive multi-agent organization | `python -m experiments.v1_multi_agent --engine mock` |
| v2 (Phase 3) | Topology emerges from computation | `python -m experiments.v2_topology --engine mock` |
| v3 (Phase 4) | Scarce budget goes to high-priority agents | `python -m experiments.v3_allocation` |
| v4 (Phase 5) | Decomposition solves structurally hard tasks | `python -m experiments.v4_decompose --engine mock` |
| v5 (Phase 6) | Metacognition adapts the escalation threshold | `python -m experiments.v5_metacognition --engine mock` |
| v6 (Phase 7) | Repeated tasks become cheap skills | `python -m experiments.v6_skills --engine mock` |
| v7 (Phase 8) | Agent clusters coarse-grain into meta-agents | `python -m experiments.v7_coarse_grain --engine mock` |
| v8 (Phase 9) | The Harness learns its own organization | `python -m experiments.v8_learning --engine mock` |
| v9 (Phase 10) | Same Harness across multiple backends | `python -m experiments.v9_model_independence --models ollama:llama3.2:3b,ollama:gemma3:4b --tasks 4` |

`v0` also supports `--mock-mode silent` to simulate a protocol-ignoring model
and force the self-consistency fallback.

Against a local Ollama model:

```sh
python -m experiments.v0_benchmark --engine ollama --model llama3.2:3b
```

## Headline results (deterministic mock)

- **v0**: adaptive critic matches fixed-pipeline quality (8/8) at lower cost
  (11 vs 16) — the §51 minimal viable experiment.
- **v1**: fixed ensemble is dominated (q=5/8 at cost 24); adaptive critic
  solves 8/8 at cost 11.
- **v3**: priority scheduling solves 8/8 under scarce budget where
  insertion-order scheduling solves 0/8.
- **v4**: decomposition solves 4/4 compound tasks that one-shot cannot solve
  at all.
- **v5**: metacognition raises the threshold 0.50 -> 0.75 from its own
  escalation log, keeping quality 8/8 at cost 11 instead of 16.
- **v6**: after skills form, a full pass answers 8/8 from cache at cost 0.8
  vs 8.0 for inference (efficiency 1.43 vs 1.00 overall).
- **v8**: policy search finds threshold=0.60/critic at efficiency 0.727 vs
  the hand default 0.500, and persists/reloads the learned policy.

## Roadmap

All phases of Section 49 are implemented. Natural next steps: richer
decomposers (model-driven), novelty-driven shortcuts, skill demotion from
success rates, multi-level coarse-graining, and cross-model learned policies.
