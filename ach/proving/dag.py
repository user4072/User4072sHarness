"""The proof DAG: a formal problem decomposed into verifiable sub-problems.

Section 7 asks for a task that "can participate in its own decomposition":
``TaskState.subtask_ids`` and ``TaskState.dependencies`` exist for exactly
this structure but were never used. This module gives decomposition a concrete
shape for theorem proving:

- a node is one Lean declaration whose proof must be **independently accepted
  by the kernel** before it counts as solved;
- edges are dependencies: a parent's proof may reference its children's
  lemmas, so composition is elaboration, not trust (a hallucinated lemma use
  cannot survive the kernel);
- states are the multi-state lifecycle of the user's model:
  OPEN -> PROVED | FAILED | PRUNED.

Structure only exists where it was actually spent: easy theorems never leave
the root node (minimum necessary cognition, Section 20).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class NodeStatus(str, Enum):
    """Lifecycle of one proof goal (the trivial states are proved theorems)."""

    OPEN = "OPEN"          # not yet attempted, or waiting on dependencies
    PROVED = "PROVED"      # kernel accepted an independent proof
    FAILED = "FAILED"      # sampling budget exhausted without a kernel proof
    PRUNED = "PRUNED"      # dropped without proof: global budget ran out


@dataclass(slots=True)
class ProofNode:
    """One goal in the decomposition: a Lean declaration plus its state."""

    id: str
    statement: str  # complete declaration text ending in ":= by"
    deps: list[str] = field(default_factory=list)  # proved children usable as premises
    depth: int = 0
    status: NodeStatus = NodeStatus.OPEN
    proof_text: str = ""  # the kernel-accepted self-contained declaration block
    samples_spent: int = 0
    tokens: int = 0
    lifted: bool = False  # mechanically closed over the parent's binders

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "statement": self.statement,
            "deps": list(self.deps),
            "depth": self.depth,
            "status": self.status.value,
            "samples_spent": self.samples_spent,
            "tokens": self.tokens,
            "lifted": self.lifted,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProofNode:
        return cls(
            id=data["id"],
            statement=data["statement"],
            deps=list(data.get("deps", [])),
            depth=int(data.get("depth", 0)),
            status=NodeStatus(data.get("status", "OPEN")),
            samples_spent=int(data.get("samples_spent", 0)),
            tokens=int(data.get("tokens", 0)),
        )


class ProofDAG:
    """Nodes keyed by id, with dependency edges child -> parent."""

    def __init__(self) -> None:
        self.nodes: dict[str, ProofNode] = {}

    def add(self, node: ProofNode) -> ProofNode:
        if node.id in self.nodes:
            raise ValueError(f"duplicate node id: {node.id}")
        self.nodes[node.id] = node
        return node

    def get(self, node_id: str) -> ProofNode:
        return self.nodes[node_id]

    @property
    def root(self) -> ProofNode:
        return self.nodes["root"]

    def ready(self) -> list[ProofNode]:
        """OPEN nodes whose dependencies are all PROVED, cheapest depth first.

        This is the frontier the harness schedules against (Section 18):
        shallow nodes first, then insertion order as a stable tiebreak.
        """
        ready = [
            node
            for node in self.nodes.values()
            if node.status is NodeStatus.OPEN
            and all(
                dep in self.nodes
                and self.nodes[dep].status is NodeStatus.PROVED
                for dep in node.deps
            )
        ]
        return sorted(ready, key=lambda node: (node.depth, node.id))

    def dep_proofs(self, node: ProofNode) -> list[str]:
        """The self-contained proof blocks of this node's proved dependencies."""
        return [
            self.nodes[dep].proof_text
            for dep in node.deps
            if self.nodes[dep].status is NodeStatus.PROVED
        ]

    def stats(self) -> dict[str, int]:
        counts: dict[str, int] = {status.value: 0 for status in NodeStatus}
        for node in self.nodes.values():
            counts[node.status.value] += 1
        depths = [node.depth for node in self.nodes.values()]
        return {
            "size": len(self.nodes),
            "max_depth": max(depths) if depths else 0,
            "proved": counts["PROVED"],
            "failed": counts["FAILED"],
            "pruned": counts["PRUNED"],
        }

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": [node.to_dict() for node in self.nodes.values()]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProofDAG:
        dag = cls()
        for node_data in data.get("nodes", []):
            dag.add(ProofNode.from_dict(node_data))
        return dag
