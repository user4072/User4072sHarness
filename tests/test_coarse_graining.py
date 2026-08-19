"""Phase 8 tests: coarse-graining (Sections 22-23)."""

from __future__ import annotations

import pytest

from ach.core.agent import Agent, parse_decision
from ach.core.runtime import AdaptivePolicy, Runtime
from ach.core.task import make_task
from ach.core.types import StepStats
from ach.inference.base import InferenceEngine, InferenceResult
from ach.inference.mock import MockEngine
from ach.topology.coarse_graining import CoarseGrainer
from ach.topology.graph import AgentGraph


class ScriptedEngine(InferenceEngine):
    name = "scripted"

    def __init__(self, answers: list[str]):
        self.answers = list(answers)
        self.calls = 0

    def infer(self, prompt, budget=None, response_format=None):
        answer = self.answers[self.calls % len(self.answers)]
        self.calls += 1
        return InferenceResult(text=answer, stats=StepStats(total_tokens=1, cost=1.0))


def _agent(agent_id: str, answer: str | None = None) -> Agent:
    agent = Agent(id=agent_id, goal=f"goal of {agent_id}", engine=MockEngine())
    if answer is not None:
        agent.history.append(
            parse_decision('{"action": "ANSWER", "content": "%s"}' % answer)
        )
    return agent


# -- Cluster mechanics ---------------------------------------------------------


def test_clusters_are_connected_components():
    graph = AgentGraph()
    graph.connect("a", "b")
    graph.add_node("c")
    agents = {"a": _agent("a"), "b": _agent("b"), "c": _agent("c")}

    clusters = CoarseGrainer(graph).clusters(agents)

    assert len(clusters) == 2
    assert clusters[0].members == ["a", "b"]
    assert clusters[1].members == ["c"]


def test_compress_takes_majority_answer():
    graph = AgentGraph()
    graph.connect("a", "b")
    graph.connect("a", "c")
    agents = {
        "a": _agent("a", "4"),
        "b": _agent("b", "4"),
        "c": _agent("c", "5"),
    }
    grainer = CoarseGrainer(graph)
    cluster = grainer.clusters(agents)[0]

    assert cluster.summary == "4"
    assert cluster.representative in ("a", "b")


def test_compress_falls_back_to_goal_without_answers():
    graph = AgentGraph()
    graph.add_node("a")
    agents = {"a": _agent("a")}
    cluster = CoarseGrainer(graph).clusters(agents)[0]
    assert cluster.summary == "goal of a"


def test_compression_ratio():
    graph = AgentGraph()
    graph.connect("a", "b")
    graph.connect("c", "d")
    agents = {name: _agent(name) for name in "abcd"}
    assert CoarseGrainer(graph).compression(agents) == 2.0
    assert CoarseGrainer(AgentGraph()).compression({}) == 0.0


def test_materialize_creates_higher_level_agent():
    graph = AgentGraph()
    graph.connect("a", "b")
    agents = {"a": _agent("a", "4"), "b": _agent("b", "4")}
    grainer = CoarseGrainer(graph)
    cluster = grainer.clusters(agents)[0]

    meta = grainer.materialize(cluster, agents, MockEngine())

    assert meta.role == "cluster"
    assert meta.state["members"] == ["a", "b"]
    assert meta.state["cluster_answer"] == "4"
    assert meta.state["merged_from"] == ["a", "b"]


# -- Runtime integration -------------------------------------------------------


def test_runtime_coarse_grains_ensemble_population():
    engine = ScriptedEngine(["5", "4", "4"])
    policy = AdaptivePolicy(always_spawn=True, escalation="ensemble", ensemble_size=3)
    runtime = Runtime(engine, budget=20.0, policy=policy, coarse_grain=True)
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    assert outcome["answer"] == "4"
    assert outcome["compression"] == 3.0  # one cluster of three agents
    assert len(outcome["clusters"]) == 1
    cluster = outcome["clusters"][0]
    assert cluster["members"] == ["agent-0", "agent-0.e2", "agent-0.e3"]
    assert cluster["summary"] == "4"

    meta = runtime.agents["cluster-0.meta"]
    assert meta.role == "cluster"
    assert meta.state["cluster_answer"] == "4"
    assert "coarse_grain" in [e["event"] for e in runtime.trace]


def test_runtime_coarse_grain_disabled_by_default():
    engine = MockEngine(fixed_cost=1.0)
    runtime = Runtime(engine, budget=20.0)
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    assert outcome["clusters"] == []
    assert outcome["compression"] == 0.0


# -- Multi-level hierarchy (Sections 22-23) ---------------------------------


def _two_component_population():
    """Two disconnected pairs of agents, both components answering '4'."""
    graph = AgentGraph()
    graph.connect("a", "b")
    graph.connect("c", "d")
    agents = {name: _agent(name, "4") for name in "abcd"}
    return graph, agents


def test_hierarchy_merges_similar_clusters_at_level_1():
    graph, agents = _two_component_population()
    levels = CoarseGrainer(graph, similarity_threshold=0.5).hierarchy(agents, max_levels=3)

    assert len(levels) == 2
    assert [c.cluster_id for c in levels[0]] == ["cluster-0", "cluster-1"]
    top = levels[1]
    assert len(top) == 1
    assert top[0].cluster_id == "L1-cluster-0"
    assert top[0].members == ["cluster-0", "cluster-1"]
    assert top[0].summary == "4"
    assert top[0].representative in ("cluster-0", "cluster-1")


def test_hierarchy_keeps_dissimilar_clusters_separate():
    graph = AgentGraph()
    graph.connect("a", "b")
    graph.connect("c", "d")
    agents = {
        "a": _agent("a", "4"),
        "b": _agent("b", "4"),
        "c": _agent("c", "seventeen"),
        "d": _agent("d", "seventeen"),
    }
    levels = CoarseGrainer(graph, similarity_threshold=0.5).hierarchy(agents, max_levels=3)

    # The two cluster summaries share no tokens: nothing merges, so the
    # hierarchy stops at level 0 instead of adding an uncompressed level.
    assert len(levels) == 1


def test_hierarchy_stops_when_level_would_not_compress():
    graph = AgentGraph()
    agents = {
        "a": _agent("a", "alpha"),
        "b": _agent("b", "beta"),
        "c": _agent("c", "gamma"),
    }
    for name in agents:
        graph.add_node(name)
    levels = CoarseGrainer(graph, similarity_threshold=0.5).hierarchy(agents, max_levels=4)
    assert len(levels) == 1  # all singletons, all dissimilar


def test_hierarchy_respects_max_levels():
    graph, agents = _two_component_population()
    grainer = CoarseGrainer(graph, similarity_threshold=0.5)
    assert len(grainer.hierarchy(agents, max_levels=1)) == 1
    assert len(grainer.hierarchy(agents, max_levels=2)) == 2
    with pytest.raises(ValueError):
        grainer.hierarchy(agents, max_levels=0)


def test_hierarchy_level_totals_roll_up():
    graph, agents = _two_component_population()
    for agent in agents.values():
        agent.stats.total_tokens = 5
        agent.stats.cost = 1.5
    levels = CoarseGrainer(graph, similarity_threshold=0.5).hierarchy(agents, max_levels=2)

    top = levels[1][0]
    assert top.total_tokens == 20  # 4 agents x 5
    assert top.total_cost == pytest.approx(6.0)


def test_runtime_materializes_two_level_hierarchy():
    runtime = Runtime(MockEngine(fixed_cost=1.0), budget=10.0, coarse_grain=2)
    for name in "abcd":
        runtime.add_agent(_agent(name, "4"))
    runtime.graph.connect("a", "b")
    runtime.graph.connect("c", "d")

    runtime._coarse_grain()

    # Level 0 meta-agents plus the level-1 merge of the two clusters.
    assert "cluster-0.meta" in runtime.agents
    assert "cluster-1.meta" in runtime.agents
    top = runtime.agents["L1-cluster-0.meta"]
    assert top.state["members"] == ["cluster-0", "cluster-1"]
    assert top.state["merged_from"] == ["cluster-0.meta", "cluster-1.meta"]
    assert top.state["cluster_answer"] == "4"
    # The top meta-agent connects to its representative cluster meta-agent.
    assert "L1-cluster-0.meta" in runtime.graph.neighbors("cluster-0.meta")
    assert len(runtime._levels) == 2
    assert [e["event"] for e in runtime.trace].count("coarse_grain") == 3


def test_runtime_single_component_stays_one_level():
    engine = ScriptedEngine(["5", "4", "4"])
    policy = AdaptivePolicy(always_spawn=True, escalation="ensemble", ensemble_size=3)
    runtime = Runtime(engine, budget=20.0, policy=policy, coarse_grain=2)
    outcome = runtime.run(make_task("What is 2 + 2?", budget=20.0), max_steps=10)

    # One connected component: level 0 compresses it, level 1 has only one
    # cluster left and cannot compress further.
    assert outcome["answer"] == "4"
    assert len(outcome["levels"]) == 1
    assert "cluster-0.meta" in runtime.agents
    assert "L1-cluster-0.meta" not in runtime.agents


def test_runtime_rejects_negative_coarse_grain():
    with pytest.raises(ValueError):
        Runtime(MockEngine(fixed_cost=1.0), budget=10.0, coarse_grain=-1)
