"""Tests for the proof DAG data model."""

from __future__ import annotations

import pytest

from ach.proving.dag import NodeStatus, ProofDAG, ProofNode


def _dag() -> ProofDAG:
    dag = ProofDAG()
    dag.add(ProofNode(id="root", statement="theorem t : P := by"))
    return dag


def test_add_and_get():
    dag = _dag()
    assert dag.root.id == "root"
    with pytest.raises(ValueError, match="duplicate"):
        dag.add(ProofNode(id="root", statement="x"))


def test_frontier_orders_by_depth_then_id():
    dag = _dag()
    c2 = dag.add(ProofNode(id="root.c2", statement="s2", depth=1))
    c1 = dag.add(ProofNode(id="root.c1", statement="s1", depth=1))
    g1 = dag.add(ProofNode(id="root.c1.c1", statement="g1", depth=2))
    # Root waits on its children; children (and the dep-free grandchild)
    # are immediately ready, shallowest first.
    dag.root.deps = ["root.c1", "root.c2"]
    assert [n.id for n in dag.ready()] == ["root.c1", "root.c2", "root.c1.c1"]
    # A grandchild is only useful once its parent proved.
    c1.deps = ["root.c1.c1"]
    assert [n.id for n in dag.ready()] == ["root.c2", "root.c1.c1"]
    c1.status = NodeStatus.FAILED
    # The FAILED dep blocks the parent; the orphaned grandchild stays ready
    # (it can still be proved and reused elsewhere in the library).
    assert [n.id for n in dag.ready()] == ["root.c2", "root.c1.c1"]
    c1.status = NodeStatus.PROVED
    g1.status = NodeStatus.PROVED
    c2.status = NodeStatus.PROVED
    assert [n.id for n in dag.ready()] == ["root"]


def test_missing_dep_is_not_ready():
    dag = _dag()
    dag.root.deps = ["ghost"]
    assert dag.ready() == []


def test_dep_proofs_only_proved():
    dag = _dag()
    a = dag.add(ProofNode(id="a", statement="sa", depth=1))
    b = dag.add(ProofNode(id="b", statement="sb", depth=1))
    dag.root.deps = ["a", "b"]
    a.status = NodeStatus.PROVED
    a.proof_text = "PA"
    b.status = NodeStatus.FAILED
    assert dag.dep_proofs(dag.root) == ["PA"]


def test_stats_and_roundtrip():
    dag = _dag()
    a = dag.add(ProofNode(id="a", statement="sa", depth=1, tokens=10))
    dag.root.deps = ["a"]
    a.status = NodeStatus.PROVED
    stats = dag.stats()
    assert stats["size"] == 2 and stats["proved"] == 1 and stats["failed"] == 0
    revived = ProofDAG.from_dict(dag.to_dict())
    assert revived.get("a").status is NodeStatus.PROVED
    assert revived.stats() == stats
