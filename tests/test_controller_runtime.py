"""controller contracts, without starting Lean or an inference service."""

import json
from collections import deque
from types import SimpleNamespace

import pytest

from ach.proving.decomposer import LemmaProposer
from ach.proving.syntax import declaration_name
from experiments.controller.memory import OrganizationMemory
from experiments.controller.runtime import (
    Action,
    Goal,
    Op,
    OrgConfig,
    OrgHarness,
    certificate_blocks,
    merge_certificates,
)

ROOT = "theorem main : 3 = 3 := by"
DOC_ROOT = "/-- The root goal. -/\ntheorem main : 3 = 3 := by"
PLAN = json.dumps({"lemmas": [
    "theorem a : 1 = 1 := by rfl",
    "theorem b : 2 = 2 := by rfl",
]})


class Engine:
    def __init__(self, replies=(), *, fallback=None, tokens=7):
        self.replies = deque(replies)
        self.fallback = fallback
        self.tokens = tokens
        self.prompts = []

    def infer(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if self.replies:
            reply = self.replies.popleft()
        else:
            assert self.fallback is not None, "unexpected inference call"
            reply = self.fallback(prompt)
        if isinstance(reply, BaseException):
            raise reply
        return SimpleNamespace(text=reply, stats=SimpleNamespace(total_tokens=self.tokens))


class Verifier:
    def __init__(self, verdicts=(), *, fallback=None):
        self.verdicts = deque(verdicts)
        self.fallback = fallback
        self.codes = []

    def check(self, code):
        self.codes.append(code)
        if self.verdicts:
            verdict = self.verdicts.popleft()
        else:
            assert self.fallback is not None, "unexpected verification"
            verdict = self.fallback(code)
        if isinstance(verdict, BaseException):
            raise verdict
        return SimpleNamespace(verified=verdict, errors=[] if verdict else ["rejected"])


def harness(engine, verifier, **overrides):
    settings = dict(policy="fixed", skills=False, shortcuts=False, learning=False,
                    max_width=2, total_calls=12)
    settings.update(overrides)
    return OrgHarness(engine, verifier, config=OrgConfig(**settings))


def solve(controller):
    return controller.solve("", ROOT, task_id="evaluation", family="arithmetic")


def events(controller, name):
    return [e for e in controller.trace.events if e["event"] == name]


def choose_script(monkeypatch, controller, instructions):
    """Control scheduling only; every requested action must actually be legal."""
    pending = deque(instructions)

    def choose(candidates):
        if not pending:
            return None
        node, op = pending.popleft()
        matches = [a for a in candidates if a.node == node and a.op is op]
        assert len(matches) == 1, (node, op, candidates)
        return matches[0]

    monkeypatch.setattr(controller, "_choose", choose)
    return pending


@pytest.mark.parametrize("policy", ["flat", "fixed", "adaptive"])
def test_direct_proof_checks_exact_fixed_target(policy):
    engine, verifier = Engine(["\n  rfl"]), Verifier([True])
    controller = harness(engine, verifier, policy=policy)
    result = solve(controller)
    assert result["solved"]
    assert result["proof_text"] == ROOT + "\n  rfl"
    assert verifier.codes == [result["proof_text"]]
    assert engine.prompts[0].endswith(ROOT)
    assert (result["calls"], result["checks"], result["tokens"]) == (1, 1, 7)
    assert result["resources"]["stop_reason"] == "proved"


@pytest.mark.parametrize("reply", ["\n  sorry", "\n  admit", "\n  axiom fake : False",
                                    "\n  theorem other : True := by trivial"])
def test_generated_body_cannot_replace_target_or_bypass_check(reply):
    engine, verifier = Engine([reply]), Verifier()
    result = solve(harness(engine, verifier, policy="flat", total_calls=1))
    assert not result["solved"]
    assert not verifier.codes
    assert result["calls"] == 1


@pytest.mark.parametrize("statement", [ROOT + " rfl", ROOT + "\n  sorry",
                                        "theorem main : True", "not a theorem := by",
                                        "import Mathlib\n" + ROOT])
def test_invalid_root_rejected_before_spending(statement):
    engine, verifier = Engine(), Verifier()
    controller = harness(engine, verifier)
    with pytest.raises(ValueError):
        controller.solve("", statement)
    assert not engine.prompts
    assert not verifier.codes


@pytest.mark.parametrize("limit,value,expected_calls,expected_checks", [
    ("total_calls", 2, 2, 2), ("max_checks", 1, 2, 1),
    ("max_steps", 2, 2, 2), ("max_tokens", 7, 1, 0),
])
def test_global_resource_limits(limit, value, expected_calls, expected_checks):
    engine = Engine(fallback=lambda _: "\n  fail")
    verifier = Verifier(fallback=lambda _: False)
    result = solve(harness(engine, verifier, policy="flat", **{limit: value}))
    assert not result["solved"]
    assert result["calls"] == len(engine.prompts) == expected_calls
    assert result["checks"] == len(verifier.codes) == expected_checks
    assert result["tokens"] == 7 * expected_calls
    assert len(result["actions"]) <= result["calls"]
    if limit == "max_steps":
        assert result["resources"]["stop_reason"] == "steps"
    if limit == "max_checks":
        assert result["resources"]["stop_reason"] == "checks"


@pytest.mark.parametrize("max_nodes", [1, 2, 3, 5])
def test_node_limit_is_total_created_not_only_active(max_nodes):
    engine = Engine(fallback=lambda p: PLAN if "-- Plan: first prove" in p else "\n  fail")
    controller = harness(engine, Verifier(fallback=lambda _: False), max_nodes=max_nodes)
    result = solve(controller)
    nodes = result["dag"]["nodes"]
    assert len(nodes) == result["resources"]["nodes_created"] <= max_nodes
    assert len(events(controller, "node_spawned")) == len(nodes) - 1
    assert result["calls"] == len(engine.prompts) <= 12
    if max_nodes < 3:
        assert not events(controller, "topology_replanned")
    else:
        assert events(controller, "topology_replanned")


@pytest.mark.parametrize("coarse_grain", [False, True])
def test_decomposition_assembly_and_certificate_retention(coarse_grain):
    engine = Engine(["\n  fail", PLAN, "\n  rfl"])
    verifier = Verifier([False, True, True, True])
    controller = harness(engine, verifier, coarse_grain=coarse_grain, learning=True)
    result = solve(controller)
    assert result["solved"]
    assert [a["op"] for a in result["actions"]] == ["sample", "decompose", "assemble"]
    assert (result["calls"], result["checks"], result["tokens"]) == (3, 4, 21)
    nodes = {n["id"]: n for n in result["dag"]["nodes"]}
    root = nodes["root"]
    members = root["archived_deps"] if coarse_grain else root["deps"]
    assert len(members) == 2
    assert root["deps"] == ([] if coarse_grain else members)
    assert result["resources"]["contractions"] == int(coarse_grain)
    assert result["proof_text"] == verifier.codes[-1] == root["proof_text"]
    for child_id in members:
        child = nodes[child_id]
        assert child["status"] == "proved"
        assert child["proof_text"] in result["proof_text"]
        assert child["proof_text"] in engine.prompts[-1]
    macro = controller.memory.lookup("", ROOT)
    assert macro["proof_text"] == result["proof_text"]
    assert macro["dependencies"] == [nodes[d]["macro_id"] for d in members]


def test_verified_dependencies_do_not_imply_verified_root():
    engine = Engine(["\n  fail", PLAN, "\n  fail"])
    result = solve(harness(engine, Verifier([False, True, True, False]), total_calls=3))
    assert not result["solved"]
    assert result["proof_text"] == ""
    assert sum(n["status"] == "proved" for n in result["dag"]["nodes"]) == 2


def test_multiple_revisions_preserve_unique_ids_and_paid_history(monkeypatch):
    engine = Engine(["\n  fail", PLAN, PLAN, PLAN])
    controller = harness(engine, Verifier(fallback=lambda _: False), policy="adaptive")
    pending = choose_script(monkeypatch, controller, [("root", Op.SAMPLE)] +
                            [("root", Op.DECOMPOSE)] * 3)
    result = solve(controller)
    assert not pending
    revisions = events(controller, "topology_replanned")
    assert [e["revision"] for e in revisions] == [1, 2, 3]
    nodes = result["dag"]["nodes"]
    assert len(nodes) == len({n["id"] for n in nodes}) == 7
    assert len({declaration_name(n["statement"]) for n in nodes}) == 7
    assert [n["id"] for n in nodes if n["status"] == "sleeping"] == ["n1", "n2", "n3", "n4"]
    assert controller.nodes["root"].deps == ["n5", "n6"]
    assert result["calls"] == 4 and result["checks"] == 7


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_max_depth_caps_decomposition(depth):
    engine = Engine(fallback=lambda p: PLAN if "-- Plan: first prove" in p else "\n  fail")
    result = solve(harness(engine, Verifier(fallback=lambda _: False),
                           max_depth=depth, total_calls=24, max_nodes=25))
    nodes = {n["id"]: n for n in result["dag"]["nodes"]}
    assert max(n["depth"] for n in nodes.values()) == depth
    for action in result["actions"]:
        if action["op"] == "decompose":
            assert nodes[action["node"]]["depth"] < depth


@pytest.mark.parametrize("enabled", [False, True])
def test_messages_control_feedback_and_action_energy(enabled):
    engine = Engine(["\n  fail", PLAN, "\n  rfl"])
    controller = harness(engine, Verifier([False, True, True, True]), messages=enabled)
    result = solve(controller)
    assert result["solved"]
    assert ("-- dependency " in engine.prompts[-1]) is enabled
    assert bool(events(controller, "message_delivered")) is enabled
    assert result["resources"]["messages"] == (2 if enabled else 0)
    node = controller.nodes["root"]
    node.inbox.clear()
    baseline = controller._candidate(node, Op.SAMPLE)
    node.inbox.append({"kind": "failed"})
    failed = controller._candidate(node, Op.SAMPLE)
    node.inbox.append({"kind": "proved"})
    proved = controller._candidate(node, Op.SAMPLE)
    if enabled:
        assert proved.score < baseline.score < failed.score
    else:
        assert proved.score == baseline.score == failed.score


def test_message_budget_and_wakeup():
    controller = harness(Engine(["\n  fail"]), Verifier([False]), max_steps=1, max_messages=1)
    solve(controller)
    root = controller.nodes["root"]
    child = Goal("child", "theorem child : True := by")
    controller.nodes[child.id] = child
    root.deps = [child.id]
    root.status = "sleeping"
    controller._message(child, "failed")
    assert root.status == "open"
    controller._message(child, "proved")
    assert controller.messages == len(root.inbox) == 1
    assert events(controller, "message_refused")


def test_skills_and_shortcuts_flags_remove_candidates():
    controller = harness(Engine(["\n  fail"]), Verifier([False]), max_steps=1)
    solve(controller)
    controller.nodes["known"] = Goal("known", "theorem known : True := by", status="proved")
    assert not {Op.REUSE, Op.SHORTCUT} & {a.op for a in controller._candidates()}
    controller.config = OrgConfig(policy="fixed", learning=False)
    assert {Op.REUSE, Op.SHORTCUT} <= {a.op for a in controller._candidates()}


@pytest.mark.parametrize("field", ["total_calls", "max_tokens", "max_checks", "max_nodes",
                                   "max_messages", "max_steps", "max_replans", "max_width"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_integer_config(field, value):
    with pytest.raises(ValueError):
        OrgConfig(**{field: value})


@pytest.mark.parametrize("field,value", [
    ("max_width", 1), ("max_depth", -1), ("max_depth", True), ("max_depth", 1.5),
    ("max_seconds", 0), ("max_seconds", float("inf")), ("alpha", float("nan")),
    ("beta", -1), ("gamma", True), ("delta", "1"), ("token_price", -1),
    ("verify_price", -1), ("policy", "unknown"), ("messages", 1),
    ("coarse_grain", None), ("skills", "yes"), ("shortcuts", 0), ("learning", 1),
])
def test_other_invalid_config(field, value):
    with pytest.raises(ValueError):
        OrgConfig(**{field: value})


@pytest.mark.parametrize("proof", [
    "theorem main : True := by trivial",
    ROOT + "\n  sorry",
    "set_option maxRecDepth 100\n" + ROOT + "\n  rfl",
    "axiom fake : False\n" + ROOT + "\n  rfl",
])
def test_untrusted_memory_cannot_change_target_or_introduce_commands(proof):
    memory = OrganizationMemory()
    memory.store("", ROOT, proof, "training", "train")
    engine, verifier = Engine(), Verifier()
    controller = harness(engine, verifier, skills=True, max_steps=1)
    controller.memory = memory
    result = solve(controller)
    assert not result["solved"]
    assert result["checks"] == 0
    assert not engine.prompts and not verifier.codes


@pytest.mark.parametrize("verified", [False, True])
def test_exact_memory_certificate_is_rechecked(verified):
    memory = OrganizationMemory()
    proof = ROOT + "\n  rfl"
    memory.store("", ROOT, proof, "training", "train")
    controller = harness(Engine(), Verifier([verified]), skills=True, max_steps=1)
    controller.memory = memory
    result = solve(controller)
    assert result["solved"] is verified
    assert result["calls"] == 0 and result["checks"] == 1
    assert controller.verifier.codes == [proof]


def test_cycle_rejected_for_shortcut_and_existing_decomposition():
    controller = harness(Engine(["\n  fail"]), Verifier([False]), max_steps=1)
    solve(controller)
    child = Goal("child", "theorem child : 1 = 1 := by")
    controller.nodes["child"] = child
    controller.nodes["root"].deps = ["child"]
    assert not controller._execute(Action(Op.SHORTCUT, "child", 0, {}, target="root"))
    assert child.deps == []

    class AncestorProposer:
        tries = 1
        last_tokens = last_draws = 0

        def propose(self, *args, before_draw, **kwargs):
            before_draw()
            return [ROOT + "\n  rfl", child.statement + "\n  rfl"]

    controller.proposer = AncestorProposer()
    assert not controller._decompose(child, 2)
    assert child.deps == []
    assert controller.nodes["root"].deps == ["child"]
    assert len(controller.verifier.codes) == 1


def test_planner_retries_are_charged_in_calls_tokens_and_trace():
    engine = Engine(["\n  fail", '{"lemmas": []}', PLAN, "\n  rfl"])
    controller = harness(engine, Verifier([False, True, True, True]), total_calls=4)
    controller.proposer = LemmaProposer(engine, max_width=2, tries=2)
    result = solve(controller)
    assert result["solved"]
    assert result["calls"] == len(engine.prompts) == 4
    assert result["tokens"] == 28
    accounted, = events(controller, "planner_accounted")
    assert accounted["completed_draws"] == 2 and accounted["tokens"] == 14
    assert len(events(controller, "inference_started")) == 4


@pytest.mark.parametrize("where", ["sample", "planner", "verifier"])
def test_exception_trace_preserves_known_cost_and_marks_unknown_spend(where):
    error = RuntimeError("backend failed")
    if where == "planner":
        engine, verifier = Engine(["\n  fail", '{"lemmas": []}', error]), Verifier([False])
    elif where == "verifier":
        engine, verifier = Engine(["\n  rfl"]), Verifier([error])
    else:
        engine, verifier = Engine([error]), Verifier()
    controller = harness(engine, verifier)
    controller.proposer = LemmaProposer(engine, max_width=2, tries=2)
    with pytest.raises(RuntimeError, match="backend failed"):
        solve(controller)
    aborted, = events(controller, "solve_aborted")
    assert aborted["expenditure_uncertain"] is True
    assert aborted["error_type"] == "RuntimeError"
    assert aborted["calls"] == len(engine.prompts) == (3 if where == "planner" else 1)
    assert aborted["tokens"] == {"sample": 0, "planner": 14, "verifier": 7}[where]
    assert not events(controller, "solve_completed")
    if where == "planner":
        accounted, = events(controller, "planner_accounted")
        assert accounted["tokens"] == 7 and accounted["completed_draws"] == 1


@pytest.mark.parametrize("learning,frozen", [(False, False), (True, True)])
def test_frozen_learning_preserves_memory(learning, frozen):
    memory = OrganizationMemory()
    memory.observe("arithmetic", "sample", True)
    memory = OrganizationMemory.from_snapshot(memory.snapshot(), frozen=frozen)
    before = memory.snapshot()
    controller = harness(Engine(["\n  rfl"]), Verifier([True]), learning=learning)
    controller.memory = memory
    assert solve(controller)["solved"]
    assert memory.snapshot() == before
    if not learning:
        assert controller._probability(controller.nodes["root"], Op.SAMPLE) == .5


def test_learning_accepts_verified_non_allowlisted_proof_without_aborting():
    # A valid proof need not be a reusable, single allowlisted tactic.
    controller = harness(Engine(["\n  exact rfl"]), Verifier([True]), learning=True)
    result = solve(controller)
    assert result["solved"]
    assert result["proof_text"] == ROOT + "\n  exact rfl"
    assert controller.memory.lookup("", ROOT)["proof_text"] == result["proof_text"]
    assert not controller.memory.candidates("", exclude_task="other")


def test_default_adaptive_replans_root_after_verified_helpers_fail_to_help():
    engine = Engine(fallback=lambda p: PLAN if "-- Plan: first prove" in p else "\n  fail")
    verifier = Verifier(fallback=lambda code: ROOT not in code)
    controller = OrgHarness(
        engine, verifier,
        config=OrgConfig(total_calls=12, learning=False, skills=False),
    )
    result = solve(controller)
    assert controller.config.policy == "adaptive"
    assert not result["solved"]
    assert result["calls"] == len(engine.prompts) <= 12
    assert result["checks"] == len(verifier.codes)
    revisions = [e for e in events(controller, "topology_replanned") if e["node"] == "root"]
    assert len(revisions) >= 2
    assert [e["revision"] for e in revisions] == list(range(1, len(revisions) + 1))
    nodes = {n["id"]: n for n in result["dag"]["nodes"]}
    for revision in revisions:
        assert len(revision["new"]) == 2
        assert all(nodes[d]["status"] == "proved" for d in revision["new"])
    assert any(a["node"] == "root" and a["op"] == "assemble" for a in result["actions"])


def test_merge_certificates_deduplicates_shared_dependency_in_order():
    shared = "theorem shared : 1 = 1 := by rfl"
    left = "theorem left : 1 = 1 := by exact shared"
    right = "theorem right : 1 = 1 := by exact shared"
    groups = [[shared, left], [shared, right]]
    merged = merge_certificates(groups)
    assert merged == [shared, left, right]
    assert len({declaration_name(block) for block in merged}) == 3
    assert groups == [[shared, left], [shared, right]]


def test_merge_certificates_rejects_conflicting_shared_declarations():
    first = "theorem shared : 1 = 1 := by rfl"
    conflicting = "theorem shared : 2 = 2 := by rfl"
    with pytest.raises(ValueError):
        merge_certificates([[first], [conflicting]])


def test_docstring_prefixed_root_is_proved_after_the_kernel_check():
    engine, verifier = Engine(["\n  rfl"]), Verifier([True])
    result = harness(engine, verifier, policy="flat").solve("", DOC_ROOT, task_id="evaluation")
    assert result["solved"]
    assert verifier.codes == [DOC_ROOT + "\n  rfl"]
    assert result["proof_text"] == DOC_ROOT + "\n  rfl"


def test_certificate_blocks_accept_docstring_but_keep_only_declarations():
    assert certificate_blocks(DOC_ROOT + "\n  rfl") == [ROOT + "\n  rfl"]


@pytest.mark.parametrize("code", [
    "set_option maxRecDepth 100\n" + ROOT + "\n  rfl",
    "import Mathlib\n" + ROOT + "\n  rfl",
    "/-- doc -/ set_option maxRecDepth 100\n" + ROOT + "\n  rfl",
])
def test_certificate_blocks_reject_commands_before_the_declaration(code):
    with pytest.raises(ValueError):
        certificate_blocks(code)


@pytest.mark.parametrize("comment", ["-- " + ROOT + " rfl", "/- " + ROOT + " rfl -/"])
def test_memory_target_mentioned_only_in_comment_is_not_a_certificate(comment):
    memory = OrganizationMemory()
    proof = "theorem unrelated : 1 = 1 := by rfl\n" + comment
    memory.store("", ROOT, proof, "training", "train")
    # Checking an unrelated but valid file cannot establish the target theorem.
    verifier = Verifier(fallback=lambda _: True)
    controller = harness(Engine(), verifier, skills=True, max_steps=1)
    controller.memory = memory
    result = solve(controller)
    assert not result["solved"]
    assert result["proof_text"] == ""
    assert result["calls"] == result["checks"] == 0
    assert not verifier.codes
