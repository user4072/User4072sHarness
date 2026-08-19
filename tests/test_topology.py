"""Tests for topology graph, routing, and similarity."""

from __future__ import annotations

from ach.core.types import Message
from ach.topology.graph import AgentGraph
from ach.topology.routing import Router
from ach.topology.similarity import similarity


def test_graph_connect_and_neighbors():
    g = AgentGraph()
    g.connect("a", "b")
    g.connect("b", "c")
    assert g.neighbors("b") == {"a", "c"}
    assert g.edge_count() == 2


def test_graph_no_self_loop():
    g = AgentGraph()
    g.connect("a", "a")
    assert g.neighbors("a") == set()
    assert g.edge_count() == 0


def test_graph_remove_node():
    g = AgentGraph()
    g.connect("a", "b")
    g.remove_node("a")
    assert "a" not in g.nodes()
    assert g.neighbors("b") == set()


def test_graph_disconnect():
    g = AgentGraph()
    g.connect("a", "b")
    g.disconnect("a", "b")
    assert g.edge_count() == 0


def test_router_delivers_to_receiver():
    g = AgentGraph()
    g.connect("a", "b")
    router = Router(g)
    msg = Message(sender="a", receiver="b", claim="hello")
    router.route(msg)
    assert len(router.delivered) == 1


def test_router_broadcasts_to_neighbors():
    g = AgentGraph()
    g.connect("a", "b")
    g.connect("a", "c")
    router = Router(g)
    msg = Message(sender="a", receiver=None, claim="hello")
    router.route(msg)
    assert len(router.delivered) == 2


def test_similarity_identical():
    assert similarity("hello world", "hello world") == 1.0


def test_similarity_disjoint():
    assert similarity("alpha beta", "gamma delta") == 0.0
