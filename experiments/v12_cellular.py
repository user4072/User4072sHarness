"""Phase 12 experiment: the runtime as a graph cellular automaton (Section 39).

A population of cells (agents) runs repeated transitions of an adaptive
graph CA: each transition first adapts the neighborhood (similarity rewiring
plus exploratory shortcuts), then updates every cell synchronously from the
frozen snapshot of the previous configuration.

What this demonstrates:

    1. adaptive topology — similarity edges form between cells with related
       goals, so neighborhoods are not fixed in advance;
    2. synchronous update — every cell reads the same frozen configuration,
       so a transition is a pure function of the previous configuration;
    3. determinism — two runs with the same seed produce identical
       trajectories;
    4. locality — activation diffuses within connected clusters but not
       across disconnected ones.

Run offline:

    python -m experiments.v12_cellular
"""

from __future__ import annotations

import argparse

from ach.core.agent import Agent
from ach.inference.mock import MockEngine
from ach.topology.cellular import diffusion, transition
from ach.topology.graph import AgentGraph
from ach.topology.manager import TopologyManager

# Two clusters of related goals plus one outlier. Within a cluster the goals
# share enough tokens (Jaccard >= 0.3) for similarity edges to form; the
# outlier stays disconnected.
CELLS = [
    ("c1", "forecast tomorrow rainfall accurately", 1.0),
    ("c2", "forecast tomorrow rainfall pattern", 0.0),
    ("c3", "predict tomorrow rainfall accurately", 0.0),
    ("c4", "bake sourdough bread slowly", 0.0),
    ("c5", "bake sourdough bread tonight", 0.8),
    ("c6", "tune piano strings", 0.0),
]


def build():
    graph = AgentGraph()
    agents: dict[str, Agent] = {}
    for cell_id, goal, activation in CELLS:
        agent = Agent(id=cell_id, goal=goal, engine=MockEngine())
        agent.state["activation"] = activation
        agents[cell_id] = agent
        graph.add_node(cell_id)
    return graph, agents


def run(steps: int, seed: int, shortcut_probability: float) -> tuple[dict[str, list], AgentGraph]:
    graph, agents = build()
    topology = TopologyManager(
        graph, seed=seed, shortcut_probability=shortcut_probability
    )
    rule = diffusion("activation", rate=0.5)
    trajectory = {
        "edges": [],
        "activations": [],
        "changes": [],
    }
    for _ in range(steps):
        changes, _ = transition(graph, agents, topology, rule)
        trajectory["edges"].append(graph.edge_count())
        trajectory["activations"].append(
            {cell_id: round(agent.state["activation"], 4) for cell_id, agent in agents.items()}
        )
        trajectory["changes"].append(changes)
    return trajectory, graph


def main() -> None:
    parser = argparse.ArgumentParser(description="ACH Section 39 graph-CA experiment")
    _ = parser.add_argument("--steps", type=int, default=6)
    _ = parser.add_argument("--seed", type=int, default=3)
    _ = parser.add_argument("--shortcut-probability", type=float, default=0.15)
    args = parser.parse_args()

    print(
        f"Cells: {len(CELLS)}  |  steps: {args.steps}  |  seed: {args.seed}  |  "
        f"shortcut p: {args.shortcut_probability}"
    )
    print("=" * 96)

    trajectory, graph = run(args.steps, args.seed, args.shortcut_probability)

    initial = {cell_id: activation for cell_id, _, activation in CELLS}
    print("\nTransition 0 (initial configuration):")
    print(f"  edges: 0   activation: {initial}")
    for step, (edges, activations, changes) in enumerate(
        zip(trajectory["edges"], trajectory["activations"], trajectory["changes"]),
        start=1,
    ):
        change_text = ", ".join(f"{event}:{a}-{b}" for event, a, b in changes) or "none"
        print(f"\nTransition {step}:")
        print(f"  topology changes: {change_text}")
        print(f"  edges: {edges}")
        print(f"  activation: {activations}")

    # Determinism check: same seed, same trajectory.
    rerun, _ = run(args.steps, args.seed, args.shortcut_probability)
    deterministic = rerun == trajectory
    print("\n" + "=" * 96)
    print(f"Determinism (same seed twice): {'PASS' if deterministic else 'FAIL'}")

    # Locality check: edges are only ever added here (goals are static, so no
    # similarity edge is pruned, and shortcuts only connect), so a cell with
    # no neighbors in the final graph was isolated for the whole run and must
    # have kept its initial activation.
    initial = {cell_id: activation for cell_id, _, activation in CELLS}
    final = trajectory["activations"][-1]
    isolated = [cell_id for cell_id in initial if not graph.neighbors(cell_id)]
    local = all(final[cell_id] == initial[cell_id] for cell_id in isolated)
    print(
        f"Locality (isolated cells {isolated or 'none'} unchanged): "
        f"{'PASS' if local else 'FAIL'}"
    )
    print(f"Final activation: {final}")
    if not deterministic or not local:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
