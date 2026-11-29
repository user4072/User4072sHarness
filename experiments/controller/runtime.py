"""Experimental proof-organization controller; no service starts on import.

Energy is a one-step surrogate, not an optimal proof-distance estimator.
Proof states are declarations, NOT snapshots of Lean tactic metavariables.
Only the verifier can establish success; predictions never establish proofs.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass, field
from enum import Enum

from ach.proving.decomposer import LemmaProposer
from ach.proving.harness import PROMPT_PREFIX
from ach.proving.syntax import (
    clean_completion,
    declaration_name,
    join_declarations,
    signature_key,
)
from ach.proving.trace import EventTrace
from experiments.controller.memory import OrganizationMemory


class Op(str, Enum):
    SAMPLE = "sample"
    DECOMPOSE = "decompose"
    ASSEMBLE = "assemble"
    REUSE = "reuse"
    SHORTCUT = "shortcut"
    STOP = "stop"


@dataclass(frozen=True)
class OrgConfig:
    total_calls: int = 24
    max_tokens: int = 200000
    max_checks: int = 128
    max_nodes: int = 64
    max_messages: int = 256
    max_steps: int = 256
    max_seconds: float = 1800.0
    max_depth: int | None = None
    max_replans: int = 3
    max_width: int = 3
    alpha: float = 1.0
    beta: float = 24.0
    gamma: float = .01
    delta: float = .1
    token_price: float = .0001
    verify_price: float = .001
    policy: str = "adaptive"
    messages: bool = True
    coarse_grain: bool = True
    skills: bool = True
    shortcuts: bool = True
    learning: bool = True

    def __post_init__(self):
        for name in ("total_calls", "max_tokens", "max_checks", "max_nodes",
                     "max_messages", "max_steps", "max_replans", "max_width"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_width < 2:
            raise ValueError("max_width must be at least two")
        if self.max_depth is not None and (type(self.max_depth) is not int or self.max_depth < 0):
            raise ValueError("max_depth must be nonnegative or None")
        for name in ("max_seconds", "alpha", "beta", "gamma", "delta", "token_price", "verify_price"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid {name}")
        if self.max_seconds == 0 or self.policy not in ("flat", "fixed", "adaptive"):
            raise ValueError("invalid policy or deadline")
        for name in ("messages", "coarse_grain", "skills", "shortcuts", "learning"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")


@dataclass
class Goal:
    id: str
    statement: str
    depth: int = 0
    status: str = "open"
    deps: list[str] = field(default_factory=list)
    proof_text: str = ""
    supplied_body: str = ""
    samples: int = 0
    plans: int = 0
    failures: int = 0
    reuse_tried: bool = False
    tried_links: list[str] = field(default_factory=list)
    inbox: list[dict] = field(default_factory=list)
    archived_deps: list[str] = field(default_factory=list)
    macro_id: str | None = None
    certificate: list[str] = field(default_factory=list)
    plan_at_samples: int = 0


@dataclass(frozen=True)
class Action:
    op: Op
    node: str
    score: float
    terms: dict
    target: str = ""
    width: int = 0


# Conservative generated-code guard, not an OS sandbox. Lean itself should run
# without credentials/network and under a limited account for untrusted models.
_FORBIDDEN = re.compile(r"\b(sorry|admit|axiom|constant|opaque|unsafe|run_tac|run_elab|elab|macro|syntax|set_option|import)\b|#")
_DECL = re.compile(r"\b(theorem|lemma|def|example|namespace|section|end)\b")


def safe_body(body):
    return bool(body.strip()) and not _FORBIDDEN.search(body) and not _DECL.search(body)


def split_statement(text):
    marker = ":= by"
    if marker not in text:
        raise ValueError("expected a Lean theorem ending in := by")
    head, body = text.split(marker, 1)
    # miniF2F statements carry a leading /-- docstring -/ before the theorem
    # keyword; strip leading prose so the declaration itself is validated.
    stripped = re.sub(r"\A(?:\s|/-.*?-/)*", "", head, flags=re.DOTALL)
    if not declaration_name(stripped) or _FORBIDDEN.search(stripped) or len(_DECL.findall(stripped)) != 1:
        raise ValueError("invalid theorem declaration")
    return head + marker, body


def certificate_blocks(code):
    """Conservatively parse only declaration blocks, never arbitrary commands.

    A leading docstring/comment prefix is tolerated because miniF2F statements
    carry ``/-- ... -/`` before the keyword; only the declarations themselves
    are returned and validated, so no arbitrary command can ride along.
    """
    starts = list(re.finditer(r"(?m)^(?:theorem|lemma)\s+", code))
    if not starts:
        raise ValueError("certificate must start with a declaration")
    if not re.fullmatch(r"(?:\s|/-.*?-/)*", code[:starts[0].start()], flags=re.DOTALL):
        raise ValueError("certificate must start with a declaration")
    blocks = []
    names = set()
    for i, match in enumerate(starts):
        block = code[match.start():starts[i + 1].start() if i + 1 < len(starts) else len(code)].strip()
        head, body = split_statement(block)
        name = declaration_name(head)
        if not safe_body(body) or name in names:
            raise ValueError("unsafe or duplicate declaration in certificate")
        names.add(name)
        blocks.append(block)
    return blocks


def merge_certificates(groups):
    result, seen = [], {}
    for group in groups:
        for block in group:
            name = declaration_name(block)
            if name in seen and seen[name] != block:
                raise ValueError("conflicting proof declarations")
            if name not in seen:
                seen[name] = block
                result.append(block)
    return result


class LimitReached(RuntimeError):
    pass


class OrgHarness:
    """Global frontier actions with bounded replanning and kernel-backed macros.

    The caller loads the trusted context into the verifier. No web search,
    reference proofs, training labels, or external agent tools are used.
    """

    def __init__(self, engine, verifier, *, config=None, proposer=None, memory=None, trace=None):
        self.config = config or OrgConfig()
        self.engine, self.verifier = engine, verifier
        self.proposer = proposer or LemmaProposer(engine, max_width=self.config.max_width, tries=1)
        self.memory = memory if memory is not None else OrganizationMemory()
        self.trace = trace if trace is not None else EventTrace()

    def _emit(self, event, **fields):
        self.trace.emit(event, task_id=self.task_id, policy=self.config.policy, **fields)

    def _guard(self, *, call=False, check=False):
        c = self.config
        if time.monotonic() - self.started >= c.max_seconds:
            raise LimitReached("deadline")
        if self.tokens >= c.max_tokens:
            raise LimitReached("tokens")
        if call and self.calls >= c.total_calls:
            raise LimitReached("calls")
        if check and self.checks >= c.max_checks:
            raise LimitReached("checks")

    def _pay(self):
        self._guard(call=True)
        self.calls += 1
        self._emit("inference_started", calls=self.calls)
        return True

    def _check(self, code):
        self._guard(check=True)
        self.checks += 1
        start = time.monotonic()
        try:
            result = self.verifier.check(code)
        finally:
            self.verify_seconds += time.monotonic() - start
        self._emit("verification_completed", success=bool(result.verified), checks=self.checks)
        return result

    def _reachable(self, start, target):
        pending, seen = [start], set()
        while pending:
            current = pending.pop()
            if current == target:
                return True
            if current not in seen:
                seen.add(current)
                pending.extend(self.nodes[current].deps)
        return False

    def _active(self):
        pending, found = ["root"], set()
        while pending:
            current = pending.pop()
            if current in found:
                continue
            found.add(current)
            if self.nodes[current].status != "proved":
                pending.extend(self.nodes[current].deps)
        return found

    def _probability(self, node, op):
        base = self.memory.probability(self.family, op.value)
        if not self.config.learning:
            base = .5
        # Local failures temper a family prior; no theorem-name difficulty label.
        return base / (1 + .25 * node.failures)

    def _candidate(self, node, op, *, target="", width=0):
        c = self.config
        p = self._probability(node, op)
        calls = 1 if op in (Op.SAMPLE, Op.ASSEMBLE, Op.DECOMPOSE) else 0
        checks = 1
        structure = width if op is Op.DECOMPOSE else (1 if op is Op.SHORTCUT else 0)
        communication = len(node.deps) if op is Op.ASSEMBLE else (1 if op is Op.SHORTCUT else 0)
        if op is Op.DECOMPOSE:
            # Planner benefit is calibrated against eventual parent proof, not
            # syntactic admission. One assembly call is priced as future work.
            calls = self.proposer.tries + 1
            checks = width + 1
        if op in (Op.REUSE, Op.SHORTCUT):
            p = .75  # explicit uncalibrated retrieval prior
        gain = p / (1 + node.depth)
        if c.messages and node.inbox:
            last = node.inbox[-1]
            gain *= 1.1 if last["kind"] == "proved" else .75
        gain = min(1., gain)
        estimated_tokens = (self.tokens / self.calls if self.calls else 1024) * calls
        terms = {"C": calls + c.token_price * estimated_tokens + c.verify_price * checks,
                 "U": -gain, "R": float(communication), "S": float(structure)}
        score = c.alpha * terms["C"] + c.beta * terms["U"] + c.gamma * terms["R"] + c.delta * terms["S"]
        return Action(op, node.id, score, terms, target, width)

    def _candidates(self):
        out = []
        c = self.config
        active = self._active()
        for key in sorted(active):
            node = self.nodes[key]
            if node.status == "proved":
                continue
            if c.policy == "flat":
                if key == "root" and self.calls < c.total_calls:
                    out.append(self._candidate(node, Op.SAMPLE))
                continue
            if c.skills and not node.reuse_tried:
                out.append(self._candidate(node, Op.REUSE))
            has_proof = any(self.nodes[d].status == "proved" for d in node.deps)
            if self.calls < c.total_calls:
                out.append(self._candidate(node, Op.ASSEMBLE if has_proof else Op.SAMPLE))
            cap = 1 if c.policy == "fixed" else c.max_replans
            width = min(c.max_width, c.max_nodes - len(self.nodes))
            if (node.samples and node.plans < cap and width >= 2
                    and self.calls + self.proposer.tries + 1 <= c.total_calls
                    and (c.max_depth is None or node.depth < c.max_depth)):
                out.append(self._candidate(node, Op.DECOMPOSE, width=width))
            if c.shortcuts:
                for other in self.nodes.values():
                    if (other.id != key and other.status == "proved" and other.id not in node.deps
                            and other.id not in node.tried_links and not self._reachable(other.id, key)):
                        out.append(self._candidate(node, Op.SHORTCUT, target=other.id))
        return out

    def _choose(self, candidates):
        self.decision_reason = "energy"
        if not candidates:
            return None
        c = self.config
        if c.policy == "flat":
            self.decision_reason = "flat_control"
            return candidates[0]
        if c.policy == "fixed":
            self.decision_reason = "fixed_control"
            # Deterministic breadth-first baseline: reuse, fresh leaves, assemble,
            # one split, then repeated root sampling. No learned action pricing.
            def rank(a):
                n = self.nodes[a.node]
                priority = (0 if a.op is Op.REUSE else 1 if a.op is Op.SAMPLE and not n.samples
                            else 2 if a.op is Op.ASSEMBLE else 3 if a.op is Op.DECOMPOSE else 4)
                return priority, n.depth, n.id
            return min(candidates, key=rank)
        # Give decomposition an explicit paid information-gathering trial after
        # two failed samples, otherwise a cold start can forever prefer samples.
        explore = [a for a in candidates if a.op is Op.DECOMPOSE
                   and self.nodes[a.node].samples - self.nodes[a.node].plan_at_samples >= 2
                   and (not self.nodes[a.node].deps or all(
                       self.nodes[d].status == "proved" or self.nodes[d].samples > 0
                       for d in self.nodes[a.node].deps))]
        if explore:
            self.decision_reason = "bounded_structural_exploration"
            self.exploration += 1
            return min(explore, key=lambda a: (self.nodes[a.node].depth, a.node))
        best = min(candidates, key=lambda a: (a.score, a.node, a.op.value, a.target))
        return best if best.score < 0 else None

    def _message(self, source, kind):
        if not self.config.messages:
            return
        for parent in self.nodes.values():
            if source.id not in parent.deps or parent.status == "proved":
                continue
            if self.messages >= self.config.max_messages:
                self._emit("message_refused", reason="message_limit")
                return
            msg = {"source": source.id, "target": parent.id, "kind": kind,
                   "failures": source.failures}
            parent.inbox.append(msg)
            parent.inbox[:] = parent.inbox[-4:]
            self.messages += 1
            parent.status = "open"  # wake after dependency evidence
            self._emit("message_delivered", message=msg)

    def _prove(self, node, code, tactic=""):
        node.certificate = certificate_blocks(code)
        node.status, node.proof_text = "proved", code
        self._message(node, "proved")
        if self.config.coarse_grain and node.deps:
            # Hide a verified subgraph behind its proved declaration, retaining
            # the full checked certificate and hierarchy in the audit record.
            node.archived_deps = list(node.deps)
            node.deps = []
            self.contractions += 1
            self._emit("subgraph_contracted", node=node.id, members=node.archived_deps)
        if self.config.learning:
            deps = [self.nodes[d].macro_id or d for d in node.archived_deps or node.deps]
            entry = self.memory.store(self.context, node.statement, code, self.task_id,
                                      self.split, dependencies=deps)
            if entry:
                node.macro_id = entry["id"]
            if tactic.strip():
                try:
                    self.memory.record_tactic(self.context, tactic.strip(), self.task_id, self.split)
                except ValueError:
                    # Valid proofs need not belong to the deliberately small
                    # procedural compilation language; the macro remains valid.
                    pass

    def _sample(self, node, *, assemble=False):
        blocks = merge_certificates([
            self.nodes[d].certificate or certificate_blocks(self.nodes[d].proof_text)
            for d in node.deps if self.nodes[d].status == "proved"
        ]) if assemble else []
        prefix = join_declarations([*blocks, node.statement])
        feedback = ""
        if self.config.messages and node.inbox:
            feedback = "\n".join("-- dependency " + m["source"] + " " + m["kind"] for m in node.inbox) + "\n"
        self._pay()
        response = self.engine.infer(PROMPT_PREFIX + self.context + feedback + prefix)
        self.tokens += response.stats.total_tokens
        self._emit("inference_completed", tokens=response.stats.total_tokens)
        node.samples += 1
        body = clean_completion(response.text)
        code = join_declarations([*blocks, node.statement + body])
        ok = safe_body(body) and self._check(code).verified
        if self.config.learning:
            self.memory.observe(self.family, (Op.ASSEMBLE if assemble else Op.SAMPLE).value, bool(ok))
        if ok:
            self._prove(node, code, body if not blocks else "")
        else:
            node.failures += 1
            node.status = "open"
            self._message(node, "failed")
        return bool(ok)

    def _reuse(self, node):
        node.reuse_tried = True
        entry = self.memory.lookup(self.context, node.statement, exclude_task=self.task_id)
        if entry:
            code = entry["proof_text"]
            # Memory cannot replace the target statement. Only accept a block
            # ending in this exact declaration and a guarded tactic suffix.
            try:
                blocks = certificate_blocks(code)
                head, body = split_statement(blocks[-1])
                valid = head == node.statement
            except ValueError:
                valid = False
            if valid:
                # Reconstruct the unchanged target; only guarded declarations
                # precede it. Never accept a target found inside a comment.
                code = join_declarations([*blocks[:-1], node.statement + body])
                if self._check(code).verified:
                    self._prove(node, code)
                    return True
        for candidate in self.memory.candidates(self.context, exclude_task=self.task_id):
            tactic = candidate["tactic"]
            if safe_body(tactic) and self._check(node.statement + "\n  " + tactic).verified:
                self._prove(node, node.statement + "\n  " + tactic, tactic)
                return True
        return False

    def _decompose(self, node, width):
        node.plans += 1
        node.plan_at_samples = node.samples
        base = (declaration_name(node.statement) or "goal") + f"_p{node.plans}"
        context = "-- Outer goal: " + " ".join(self.nodes["root"].statement.split())[:400] + "\n"
        if self.config.messages:
            context += "".join("-- Prior dependency " + m["source"] + " " + m["kind"] + "\n" for m in node.inbox)
        old = list(node.deps)
        try:
            proposals = self.proposer.propose(node.statement, base, width=width,
                goal_context=context, parent_key=signature_key(node.statement),
                strict=False, before_draw=self._pay)
        finally:
            self.tokens += self.proposer.last_tokens
            self._emit("planner_accounted", tokens=self.proposer.last_tokens,
                       completed_draws=self.proposer.last_draws)
        deps = []
        for statement in proposals[:width]:
            head, body = split_statement(statement)
            if signature_key(head) == signature_key(node.statement) or not safe_body(body):
                continue
            # Exact declaration identity only. Alpha-normalized text is useful
            # for ranking but is not sufficient to prove semantic equivalence.
            existing = next((n for n in self.nodes.values() if n.statement == head), None)
            if existing:
                if existing.id != node.id and not self._reachable(existing.id, node.id):
                    deps.append(existing.id)
                continue
            if len(self.nodes) >= self.config.max_nodes:
                break
            child = Goal(f"n{len(self.nodes)}", head, node.depth + 1, supplied_body=body)
            self.nodes[child.id] = child
            deps.append(child.id)
            self._emit("node_spawned", node=child.id, parent=node.id, depth=child.depth)
            if self._check(head + body).verified:
                self._prove(child, head + body, body)
        node.deps = list(dict.fromkeys(deps))
        self.plan_trials.append({"node": node.id, "revision": node.plans, "deps": list(node.deps)})
        # Detached nodes are asleep, never deleted: shared or shortcut-linked
        # goals remain available; their paid history remains in the result.
        active = self._active()
        for child in old:
            if child not in active and self.nodes[child].status != "proved":
                self.nodes[child].status = "sleeping"
                self._emit("node_slept", node=child)
        for child in node.deps:
            if self.nodes[child].status != "proved":
                self.nodes[child].status = "open"
            else:
                self._message(self.nodes[child], "proved")
        self._emit("topology_replanned", node=node.id, old=old, new=node.deps, revision=node.plans)
        return bool(deps)

    def _execute(self, action):
        node = self.nodes[action.node]
        if action.op is Op.REUSE:
            return self._reuse(node)
        if action.op is Op.DECOMPOSE:
            return self._decompose(node, action.width)
        if action.op is Op.SHORTCUT:
            node.tried_links.append(action.target)
            if self._reachable(action.target, node.id):
                return False
            node.deps.append(action.target)
            self._message(self.nodes[action.target], "proved")
            self._emit("shortcut_added", node=node.id, target=action.target)
            return True
        if action.op in (Op.SAMPLE, Op.ASSEMBLE):
            return self._sample(node, assemble=action.op is Op.ASSEMBLE)
        raise ValueError("unsupported instruction")

    def solve(self, context, statement, task_id="", family="", split="test"):
        head, body = split_statement(statement)
        if body.strip():
            raise ValueError("benchmark root must not contain a supplied proof")
        self.context, self.task_id = context, task_id or "anonymous"
        self.family, self.split = family or "default", split
        self.nodes = {"root": Goal("root", head)}
        self.started = time.monotonic()
        self.calls = self.tokens = self.checks = self.messages = self.contractions = self.exploration = 0
        self.verify_seconds = 0.
        self.plan_trials, actions = [], []
        stop_reason = "steps"
        self._emit("solve_started", config=asdict(self.config))
        try:
            for _ in range(self.config.max_steps):
                self._guard()
                if self.nodes["root"].status == "proved":
                    stop_reason = "proved"
                    break
                candidates = self._candidates()
                action = self._choose(candidates)
                if action is None:
                    stop_reason = "energy_or_no_affordable_action"
                    break
                decision = {**asdict(action), "op": action.op.value,
                            "reason": getattr(self, "decision_reason", "injected_policy"),
                            "candidates": [{**asdict(a), "op": a.op.value} for a in candidates]}
                actions.append(decision)
                self._emit("action_selected", decision=decision)
                self._execute(action)
        except LimitReached as exc:
            stop_reason = str(exc)
        except BaseException as exc:
            self._emit("solve_aborted", error_type=type(exc).__name__, calls=self.calls,
                       tokens=self.tokens, expenditure_uncertain=True)
            raise
        # Delayed observational credit, not causal credit: a later parent proof
        # may be direct. Each revision gets its own outcome, never admission.
        if self.config.learning:
            for trial in self.plan_trials:
                used = self.nodes[trial["node"]]
                success = (used.status == "proved" and bool(trial["deps"])
                           and trial["deps"] == (used.archived_deps or used.deps))
                self.memory.observe(self.family, Op.DECOMPOSE.value, success)
        solved = self.nodes["root"].status == "proved"
        for node in self.nodes.values():
            if node.status == "open":
                node.status = "pruned"
        elapsed = time.monotonic() - self.started
        terms = {"C": self.calls + self.config.token_price * self.tokens + self.config.verify_price * self.checks,
                 "U": float(not solved), "R": self.messages,
                 "S": len(self._active())}
        terms["S"] = max(1, terms["S"])
        c = self.config
        result = {"version": 22, "task_id": self.task_id, "solved": solved,
                  "proof_text": self.nodes["root"].proof_text, "calls": self.calls,
                  "tokens": self.tokens, "checks": self.checks, "actions": actions,
                  "dag": {"nodes": [asdict(n) for n in self.nodes.values()]},
                  "energy": {"terms": terms, "value": c.alpha * terms["C"] + c.beta * terms["U"] + c.gamma * terms["R"] + c.delta * terms["S"]},
                  "resources": {"messages": self.messages, "nodes_created": len(self.nodes),
                                "contractions": self.contractions, "exploration_purchases": self.exploration,
                                "elapsed_seconds": elapsed, "verifier_seconds": self.verify_seconds,
                                "stop_reason": "proved" if solved else stop_reason,
                                "token_limit_semantics": "stop before next call/check; final response can overshoot",
                                "time_limit_semantics": "between operations; backend timeouts bound in-flight work"}}
        self._emit("solve_completed", solved=solved, calls=self.calls, tokens=self.tokens)
        return result
