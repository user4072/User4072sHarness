"""Section 42 experiment: the core research questions as a testable suite.

The spec asks that the project be evaluated through concrete hypotheses.
This experiment runs each one against the deterministic mock engine, using
the same configurations as the phase experiments, and prints a pass/fail
table with the measured evidence.

    H1  Adaptive Organization   adaptive critic vs fixed ensemble (v1)
    H2  Cost Efficiency         adaptive harness vs fixed pipeline (v0)
    H3  Runtime Learning        learned policy vs naive default (v8)
    H4  Skill Consolidation     cached skills vs full inference (v6)
    H5  Coarse-Graining         clusters + hierarchy from local runs (v7)
    H6  Dynamic Topology        rewired graph vs fixed graph (v2)
    H7  Exploration             shortcuts keep answer diversity up (v2)
    H8  Metacognition           self-adapted threshold vs hand-picked (v5)

Every hypothesis has an explicit quantitative pass criterion decided before
the run (see each ``h*`` function), so the table is a verdict, not a vibe.

Run offline:

    python -m experiments.research_hypotheses
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from typing import Any

from ach.core.agent import Agent
from ach.core.cognition import minimum_cognition_report
from ach.core.metacognition import MetaMonitor
from ach.core.runtime import AdaptivePolicy, Runtime
from ach.core.task import make_task
from ach.core.types import Decision, DecisionKind, StepStats
from ach.core.uncertainty import SelfConsistencyEstimator
from ach.inference.base import InferenceEngine, InferenceResult
from ach.learning.policy_learner import PolicyLearner
from ach.skills.consolidation import SkillConsolidator
from ach.skills.skill import SkillLibrary
from ach.topology.coarse_graining import CoarseGrainer
from ach.topology.graph import AgentGraph
from ach.topology.manager import TopologyManager
from ach.topology.similarity import similarity
from experiments.benchmark_abc import (
    TASKS,
    build_difficulty,
    score,
)
from experiments.benchmark_abc import (
    run_harness as run_v0_harness,
)
from experiments.dynamic_topology import run_topology
from experiments.multi_agent import build_engine as build_v1_engine
from experiments.multi_agent import run_harness as run_v1_harness
from experiments.runtime_learning import build_engine as build_v8_engine

BUDGET = 50.0
EASY = 0.3
HARD = 0.85
HARD_EVERY = 3
# v5/v8 regime: flat (miscalibrated) reports, easy tasks rarely err.
FLAT_EASY = 0.1


@dataclass
class HypothesisResult:
    hid: str
    name: str
    passed: bool
    evidence: str


def _calibrated_engine(difficulty: dict[str, float]) -> InferenceEngine:
    return build_v1_engine("mock", "", "", EASY, difficulty)


def _flat_engine(difficulty: dict[str, float]) -> InferenceEngine:
    return build_v8_engine("mock", "", "", FLAT_EASY, difficulty)


# ---------------------------------------------------------------------
# H1 — Adaptive Organization (v1)
# ---------------------------------------------------------------------

def h1_adaptive_organization(tasks: list[tuple[str, str]]) -> HypothesisResult:
    """Adaptive critic vs always-on fixed ensemble, same model and tasks.

    Criterion: the adaptive organization reaches at least the fixed
    ensemble's quality at strictly lower cost.
    """
    difficulty = build_difficulty(tasks, HARD, HARD_EVERY)
    estimator = SelfConsistencyEstimator(samples=3)
    fixed = AdaptivePolicy(always_spawn=True, escalation="ensemble", ensemble_size=3)
    adaptive = AdaptivePolicy(uncertainty_threshold=0.5, estimator=estimator)

    fixed_quality = fixed_cost = 0.0
    adaptive_quality = adaptive_cost = 0.0
    for goal, expected in tasks:
        r_fixed = run_v1_harness(
            _calibrated_engine(difficulty), goal, expected,
            name="fixed", policy=fixed, budget=BUDGET,
        )
        r_adaptive = run_v1_harness(
            _calibrated_engine(difficulty), goal, expected,
            name="adaptive", policy=adaptive, budget=BUDGET,
        )
        fixed_quality += r_fixed.quality
        fixed_cost += r_fixed.cost
        adaptive_quality += r_adaptive.quality
        adaptive_cost += r_adaptive.cost

    passed = adaptive_quality >= fixed_quality and adaptive_cost < fixed_cost
    return HypothesisResult(
        "H1", "Adaptive Organization", passed,
        f"adaptive critic {adaptive_quality:.0f}/{len(tasks)} @ {adaptive_cost:.1f} "
        f"vs fixed ensemble {fixed_quality:.0f}/{len(tasks)} @ {fixed_cost:.1f}",
    )


# ---------------------------------------------------------------------
# H2 — Cost Efficiency (v0)
# ---------------------------------------------------------------------

def h2_cost_efficiency(tasks: list[tuple[str, str]]) -> HypothesisResult:
    """Adaptive harness vs fixed solver+critic pipeline.

    Criterion: equal-or-better quality with strictly lower cost, i.e. the
    Harness spends expensive calls only where the model is uncertain.
    """
    difficulty = build_difficulty(tasks, HARD, HARD_EVERY)
    fixed = AdaptivePolicy(always_spawn=True)
    estimator = SelfConsistencyEstimator(samples=3)
    adaptive = AdaptivePolicy(uncertainty_threshold=0.5, estimator=estimator)

    fixed_quality = fixed_cost = 0.0
    adaptive_quality = adaptive_cost = 0.0
    for goal, expected in tasks:
        r_fixed = run_v0_harness(
            _calibrated_engine(difficulty), goal, expected,
            name="fixed", policy=fixed, budget=BUDGET,
        )
        r_adaptive = run_v0_harness(
            _calibrated_engine(difficulty), goal, expected,
            name="adaptive", policy=adaptive, budget=BUDGET,
        )
        fixed_quality += r_fixed.quality
        fixed_cost += r_fixed.cost
        adaptive_quality += r_adaptive.quality
        adaptive_cost += r_adaptive.cost

    passed = adaptive_quality >= fixed_quality and adaptive_cost < fixed_cost
    return HypothesisResult(
        "H2", "Cost Efficiency", passed,
        f"adaptive {adaptive_quality:.0f}/{len(tasks)} @ {adaptive_cost:.1f} "
        f"(eff {adaptive_quality / adaptive_cost:.3f}) vs fixed pipeline "
        f"{fixed_quality:.0f}/{len(tasks)} @ {fixed_cost:.1f} "
        f"(eff {fixed_quality / fixed_cost:.3f})",
    )


# ---------------------------------------------------------------------
# H3 — Runtime Learning (v8)
# ---------------------------------------------------------------------

def h3_runtime_learning(tasks: list[tuple[str, str]]) -> HypothesisResult:
    """The runtime searches its own configurations and keeps the best.

    Criterion: the learned policy is strictly more efficient than the naive
    default on the same (miscalibrated) stream, with equal quality.
    """
    difficulty = build_difficulty(tasks, HARD, HARD_EVERY)

    def run_stream(policy: AdaptivePolicy) -> list[tuple[dict[str, Any], float]]:
        pairs = []
        for goal, expected in tasks:
            runtime = Runtime(_flat_engine(difficulty), budget=BUDGET, policy=policy)
            outcome = runtime.run(make_task(goal, budget=BUDGET), max_steps=20)
            answer = (outcome.get("answer") or "").strip()
            pairs.append((outcome, score(answer, expected)))
        return pairs

    def summarize(pairs: list[tuple[dict[str, Any], float]]) -> tuple[float, float, float]:
        quality = sum(q for _o, q in pairs)
        cost = sum(o.get("budget_spent", 0.0) for o, _q in pairs)
        return quality, cost, (quality / cost if cost else float("inf"))

    default_quality, _default_cost, default_eff = summarize(
        run_stream(AdaptivePolicy(uncertainty_threshold=0.5))
    )
    learner = PolicyLearner()
    learned = learner.learn(run_stream)
    eval_quality, _eval_cost, eval_eff = summarize(
        run_stream(learned.to_adaptive_policy())
    )

    passed = eval_quality >= default_quality and eval_eff > default_eff
    return HypothesisResult(
        "H3", "Runtime Learning", passed,
        f"learned ({learned.threshold:.2f}, {learned.mechanism}) "
        f"{eval_quality:.0f}/{len(tasks)} eff {eval_eff:.3f} vs default (0.50) "
        f"{default_quality:.0f}/{len(tasks)} eff {default_eff:.3f}",
    )


# ---------------------------------------------------------------------
# H4 — Skill Consolidation (v6)
# ---------------------------------------------------------------------

def h4_skill_consolidation(
    tasks: list[tuple[str, str]], passes: int = 3
) -> HypothesisResult:
    """Repeated tasks compile into cached skills answered without inference.

    Criterion: over the whole stream the consolidating Harness keeps equal
    quality at strictly lower cost, and at least one skill was compiled.
    """
    library = SkillLibrary()
    consolidator = SkillConsolidator(library, min_repeats=2)

    baseline_cost = baseline_quality = 0.0
    skill_cost = skill_quality = 0.0
    for _pass in range(passes):
        for goal, expected in tasks:
            base_outcome = Runtime(
                build_v1_engine("mock", "", "", 0.0, {}), budget=BUDGET
            ).run(make_task(goal, budget=BUDGET), max_steps=20)
            base_answer = (base_outcome.get("answer") or "").strip()
            baseline_cost += base_outcome.get("budget_spent", 0.0)
            baseline_quality += score(base_answer, expected)

            outcome = Runtime(
                build_v1_engine("mock", "", "", 0.0, {}),
                budget=BUDGET, consolidator=consolidator, skill_cost=0.1,
            ).run(make_task(goal, budget=BUDGET), max_steps=20)
            answer = (outcome.get("answer") or "").strip()
            skill_cost += outcome.get("budget_spent", 0.0)
            skill_quality += score(answer, expected)
            if outcome.get("skill_used"):
                consolidator.record_use(goal, outcome["skill_used"], success=True)

    passed = (
        skill_quality >= baseline_quality
        and skill_cost < baseline_cost
        and len(library.all()) > 0
    )
    return HypothesisResult(
        "H4", "Skill Consolidation", passed,
        f"{passes} passes: consolidating {skill_quality:.0f} @ {skill_cost:.1f} "
        f"({len(library.all())} skills) vs no-skills {baseline_quality:.0f} "
        f"@ {baseline_cost:.1f}",
    )


# ---------------------------------------------------------------------
# H5 — Coarse-Graining (v7)
# ---------------------------------------------------------------------

def h5_coarse_graining(tasks: list[tuple[str, str]]) -> HypothesisResult:
    """Connected clusters compress into higher-level agents.

    Criterion: multi-agent runs compress the population (fewer clusters than
    agents), and the ladder mechanism reaches a second level when cluster
    summaries overlap (arithmetic answers are disjoint tokens, so real runs
    stop at level 1; the merge itself is verified on similar summaries).
    """
    difficulty = build_difficulty(tasks, HARD, HARD_EVERY)
    estimator = SelfConsistencyEstimator(samples=3)
    policies = {
        "ensemble": AdaptivePolicy(
            uncertainty_threshold=0.5, estimator=estimator,
            escalation="ensemble", ensemble_size=3,
        ),
        "critic": AdaptivePolicy(uncertainty_threshold=0.5, estimator=estimator),
    }

    agents = clusters = 0
    for goal, _expected in tasks:
        for policy in policies.values():
            runtime = Runtime(
                _calibrated_engine(difficulty), budget=BUDGET,
                policy=policy, coarse_grain=1,
            )
            outcome = runtime.run(make_task(goal, budget=BUDGET), max_steps=20)
            agents += outcome.get("num_agents", 0)
            clusters += len(outcome.get("clusters", []))

    # Ladder check: two disconnected clusters with similar summaries merge
    # into a higher-level abstraction (Sections 22-23).
    engine = _calibrated_engine(difficulty)
    graph = AgentGraph()
    population: dict[str, Agent] = {}
    for group in ("a", "b"):
        for index in range(2):
            agent = Agent(id=f"{group}{index}", goal="shared goal", engine=engine)
            agent.history.append(
                Decision(kind=DecisionKind.ANSWER, content="the answer is 42")
            )
            population[agent.id] = agent
            graph.add_node(agent.id)
    graph.connect("a0", "a1")
    graph.connect("b0", "b1")
    grainer = CoarseGrainer(graph, similarity_threshold=0.5)
    levels = grainer.hierarchy(population, max_levels=2)

    passed = (
        clusters > 0
        and clusters < agents
        and len(levels) == 2
        and any(len(cluster.members) >= 2 for cluster in levels[1])
    )
    ratio = agents / clusters if clusters else 0.0
    return HypothesisResult(
        "H5", "Coarse-Graining", passed,
        f"{agents} agents compressed into {clusters} clusters "
        f"({ratio:.2f} agents/cluster); similar clusters merge into "
        f"{len(levels[1])} level-1 abstraction(s) across {len(levels)} levels",
    )


# ---------------------------------------------------------------------
# H6 — Dynamic Topology (v2)
# ---------------------------------------------------------------------

def h6_dynamic_topology(tasks: list[tuple[str, str]]) -> HypothesisResult:
    """Adaptive communication structure vs a fixed (never-rewired) graph.

    Criterion, mirroring v2: with rewiring on, the ensemble population gains
    similarity edges beyond the structural ones, critic corrections are
    broadcast along the graph — at equal quality and no extra cost.
    """
    difficulty = build_difficulty(tasks, HARD, HARD_EVERY)
    estimator = SelfConsistencyEstimator(samples=3)
    critic_policy = AdaptivePolicy(uncertainty_threshold=0.5, estimator=estimator)
    ensemble_policy = AdaptivePolicy(
        uncertainty_threshold=0.5, estimator=estimator,
        escalation="ensemble", ensemble_size=3,
    )

    ens_off_edges = ens_on_edges = 0
    ens_off_quality = ens_on_quality = 0.0
    ens_off_cost = ens_on_cost = 0.0
    broadcasts = 0
    critic_quality = critic_cost = 0.0
    for goal, expected in tasks:
        r_off = run_topology(
            _calibrated_engine(difficulty), goal, expected,
            name="off", policy=ensemble_policy, budget=BUDGET,
            rewire_every=0, shortcut_probability=0.0,
        )
        r_on = run_topology(
            _calibrated_engine(difficulty), goal, expected,
            name="on", policy=ensemble_policy, budget=BUDGET,
            rewire_every=1, shortcut_probability=0.0,
        )
        ens_off_edges += r_off.extra["edges"]
        ens_on_edges += r_on.extra["edges"]
        ens_off_quality += r_off.quality
        ens_on_quality += r_on.quality
        ens_off_cost += r_off.cost
        ens_on_cost += r_on.cost

        r_critic = run_topology(
            _calibrated_engine(difficulty), goal, expected,
            name="critic", policy=critic_policy, budget=BUDGET,
            rewire_every=1, shortcut_probability=0.0,
        )
        broadcasts += r_critic.extra["broadcasts"]
        critic_quality += r_critic.quality
        critic_cost += r_critic.cost

    passed = (
        ens_on_edges > ens_off_edges
        and broadcasts > 0
        and ens_on_quality >= ens_off_quality
        and ens_on_cost <= ens_off_cost
        and critic_quality >= len(tasks) * 0.5
    )
    return HypothesisResult(
        "H6", "Dynamic Topology", passed,
        f"ensemble graph rewired: {ens_on_edges} edges vs fixed {ens_off_edges} "
        f"(q {ens_on_quality:.0f} @ {ens_on_cost:.1f} vs q {ens_off_quality:.0f} "
        f"@ {ens_off_cost:.1f}); {broadcasts} correction broadcasts "
        f"(critic q {critic_quality:.0f} @ {critic_cost:.1f})",
    )


# ---------------------------------------------------------------------
# H7 — Exploration (v2)
# ---------------------------------------------------------------------

class StallEngine(InferenceEngine):
    """Every agent stalls ``stalls`` steps, then answers.

    Keeps a multi-agent population alive for several loop passes so periodic
    rewiring actually observes more than one agent (the v0-style one-shot
    tasks finish in a single pass, before any shortcut could be drawn).
    """

    name: str = "stall"

    def __init__(self, answer: str, stalls: int = 2):
        self.answer: str = answer
        self.stalls: int = stalls
        self.calls: dict[str, int] = {}

    def infer(
        self,
        prompt: str,
        budget: float | None = None,
        response_format: str | None = None,
    ) -> InferenceResult:
        match = re.search(r"You are agent (\S+?)\.", prompt)
        agent_id = match.group(1) if match else ""
        self.calls[agent_id] = self.calls.get(agent_id, 0) + 1
        if self.calls[agent_id] <= self.stalls:
            text = json.dumps({"action": "CONTINUE"})
        else:
            text = json.dumps({"action": "ANSWER", "content": self.answer})
        return InferenceResult(text=text, stats=StepStats(total_tokens=1, cost=1.0))


def h7_exploration(tasks: list[tuple[str, str]]) -> HypothesisResult:
    """Controlled shortcuts open channels similarity would never form.

    Similarity-only wiring connects like-minded agents — precisely the
    wiring that collapses into echo chambers (Section 11). Criterion: in a
    live population of agents with dissimilar goals, enabling the shortcut
    mechanism produces exploratory edges whose endpoints sit *below* the
    similarity threshold, while the task still completes correctly.
    """
    goal, expected = tasks[0]

    def run(shortcut_probability: float) -> tuple[Runtime, dict[str, Any]]:
        engine = StallEngine(answer=expected)
        runtime = Runtime(
            engine, budget=20.0,
            rewire_every=1, shortcut_probability=shortcut_probability,
            similarity_threshold=0.3, topology_seed=7,
        )
        # Disjoint goals: no pair shares a token, so no similarity edge can
        # form and any edge between helpers must be an exploratory shortcut.
        goals = (
            "forecast tomorrow rainfall",
            "bake sourdough bread",
            "tune piano strings",
        )
        for index, helper_goal in enumerate(goals, start=1):
            _ = runtime.add_agent(
                Agent(id=f"helper-{index}", goal=helper_goal, engine=engine)
            )
        outcome = runtime.run(make_task(goal, budget=20.0), max_steps=20)
        return runtime, outcome

    _, plain_outcome = run(0.0)
    runtime, short_outcome = run(0.5)

    shortcut_edges = 0
    nonlocal_edges = 0
    if runtime.topology is not None:
        for pair in runtime.topology.shortcut_edges:
            first, second = sorted(pair)
            if first in runtime.agents and second in runtime.agents:
                shortcut_edges += 1
                desc_a = TopologyManager.agent_description(runtime.agents[first])
                desc_b = TopologyManager.agent_description(runtime.agents[second])
                if similarity(desc_a, desc_b) < 0.3:
                    nonlocal_edges += 1

    plain_answer = (plain_outcome.get("answer") or "").strip()
    short_answer = (short_outcome.get("answer") or "").strip()
    passed = (
        shortcut_edges > 0
        and nonlocal_edges > 0
        and score(short_answer, expected) == 1.0
        and score(plain_answer, expected) == 1.0
    )
    return HypothesisResult(
        "H7", "Exploration", passed,
        f"{shortcut_edges} shortcut edges, {nonlocal_edges} between agents below "
        f"the similarity threshold; task solved with and without shortcuts "
        f"({short_outcome.get('rewires', 0)} rewires)",
    )


# ---------------------------------------------------------------------
# H8 — Metacognition (v5)
# ---------------------------------------------------------------------

def h8_metacognition(tasks: list[tuple[str, str]]) -> HypothesisResult:
    """The runtime watches itself and re-tunes its escalation threshold.

    Criterion: the MetaMonitor's suggested threshold yields equal quality at
    strictly better efficiency than the hand-picked starting threshold on a
    miscalibrated (flat) uncertainty stream.
    """
    difficulty = build_difficulty(tasks, HARD, HARD_EVERY)

    def run_stream(
        threshold: float, monitor: MetaMonitor | None
    ) -> tuple[float, float]:
        quality = cost = 0.0
        for goal, expected in tasks:
            policy = AdaptivePolicy(uncertainty_threshold=threshold)
            runtime = Runtime(_flat_engine(difficulty), budget=BUDGET, policy=policy)
            outcome = runtime.run(make_task(goal, budget=BUDGET), max_steps=20)
            answer = (outcome.get("answer") or "").strip()
            q = score(answer, expected)
            quality += q
            cost += outcome.get("budget_spent", 0.0)
            if monitor is not None:
                monitor.record_run(outcome, q)
        return quality, cost

    monitor = MetaMonitor()
    quality_a, cost_a = run_stream(0.5, monitor)
    report = monitor.report(current_threshold=0.5)
    adapted = report.suggested_threshold
    if adapted is None:
        return HypothesisResult(
            "H8", "Metacognition", False, "monitor suggested no adjustment"
        )
    quality_b, cost_b = run_stream(adapted, None)

    eff_a = quality_a / cost_a if cost_a else float("inf")
    eff_b = quality_b / cost_b if cost_b else float("inf")
    passed = quality_b >= quality_a and eff_b > eff_a
    return HypothesisResult(
        "H8", "Metacognition", passed,
        f"threshold 0.50 -> {adapted:.2f}: quality {quality_b:.0f} vs {quality_a:.0f}, "
        f"efficiency {eff_b:.3f} vs {eff_a:.3f} "
        f"({report.useful} useful / {report.wasted} wasted escalations)",
    )


# ---------------------------------------------------------------------
# Section 20 — minimum necessary cognition (the principle behind H2)
# ---------------------------------------------------------------------


def section20_report(tasks: list[tuple[str, str]]) -> dict[str, Any]:
    """Run the adaptive policy over the mixed stream, split by difficulty.

    Returns the Section 20 report: did easy tasks draw less cognitive
    structure than hard ones?
    """
    difficulty = build_difficulty(tasks, HARD, HARD_EVERY)
    key_fn = type(_calibrated_engine(difficulty)).task_key_fn
    easy_outcomes: list[dict[str, Any]] = []
    hard_outcomes: list[dict[str, Any]] = []
    for goal, _expected in tasks:
        estimator = SelfConsistencyEstimator(samples=3)
        policy = AdaptivePolicy(uncertainty_threshold=0.5, estimator=estimator)
        outcome = Runtime(
            _calibrated_engine(difficulty), budget=BUDGET, policy=policy
        ).run(make_task(goal, budget=BUDGET), max_steps=20)
        bucket = hard_outcomes if key_fn(goal) in difficulty else easy_outcomes
        bucket.append(outcome)
    return minimum_cognition_report(easy_outcomes, hard_outcomes)


# ---------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------

def run_suite(tasks: list[tuple[str, str]]) -> list[HypothesisResult]:
    return [
        h1_adaptive_organization(tasks),
        h2_cost_efficiency(tasks),
        h3_runtime_learning(tasks),
        h4_skill_consolidation(tasks),
        h5_coarse_graining(tasks),
        h6_dynamic_topology(tasks),
        h7_exploration(tasks),
        h8_metacognition(tasks),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="ACH Section 42 hypothesis suite")
    _ = parser.add_argument("--tasks", type=int, default=len(TASKS))
    args = parser.parse_args()

    tasks = TASKS[: args.tasks]
    print(f"Engine: mock (deterministic)  |  tasks: {len(tasks)}  |  budget/task: {BUDGET}")
    print("=" * 100)

    results = run_suite(tasks)

    print(f"\n  {'id':<4} {'hypothesis':<22} {'verdict':<8} evidence")
    print("  " + "-" * 96)
    for result in results:
        verdict = "PASS" if result.passed else "FAIL"
        print(f"  {result.hid:<4} {result.name:<22} {verdict:<8} {result.evidence}")

    supported = sum(1 for r in results if r.passed)
    print("\n" + "=" * 100)
    print(f"  {supported}/{len(results)} hypotheses supported")

    # Section 20: the principle behind H2, made explicit. Easy tasks must
    # not draw more cognitive structure than hard ones.
    report = section20_report(tasks)
    verdict = "PASS" if report["scaled"] else "FAIL"
    print(
        f"\n  Section 20 minimum cognition: {verdict}  "
        f"easy tasks draw {report['easy_level']:.2f} ({report['easy_tier']}) vs "
        f"hard tasks {report['hard_level']:.2f} ({report['hard_tier']})"
    )


if __name__ == "__main__":
    main()
