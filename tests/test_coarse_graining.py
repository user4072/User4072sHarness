"""Phase 8 tests: coarse-graining (Sections 22-23)."""

from __future__ import annotations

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
