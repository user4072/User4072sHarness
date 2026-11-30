"""Controlled pilot policies over the existing kernel-gated proof DAG.

Reservations protect unfinished siblings and ancestor assembly windows. They
are not expenditure: only an authorized inference draw spends the shared pool.
The allocator is a greedy whole-window surrogate, not an optimal energy solver.
"""

from __future__ import annotations

import math
import uuid

from ach.proving.dag import NodeStatus, ProofNode
from ach.proving.harness import ProofHarness
from ach.proving.stage_allocator import StageAllocator
from ach.proving.syntax import clean_completion, signature_key
from ach.proving.trace import EventTrace


class PilotHarness(ProofHarness):
    """Flat continuation, fixed structure, or stage-priced adaptive structure.

    Controlled experiments deliberately disable libraries, similarity retrieval,
    and the legacy allocator. Non-root goals receive one reserved child window;
    after failure they may split, but do not buy direct-posterior continuations.
    Root continuations use the same no-feedback prompt as the common prefix.
    """

    def __init__(self, engine, verifier, *, policy="adaptive",
                 stage_allocator=None, trace=None, max_depth=None,
                 exploration_proposals=0, **kwargs):
        if policy not in ("adaptive", "fixed", "flat"):
            raise ValueError("policy must be adaptive, fixed, or flat")
        for name in ("library", "allocator"):
            if kwargs.get(name) is not None:
                raise ValueError(f"v21 controlled policies require {name}=None")
        for name in ("premise_similarity", "library_similarity"):
            if kwargs.get(name, 0) != 0:
                raise ValueError(f"v21 controlled policies require {name}=0")
        super().__init__(engine, verifier, max_depth=max_depth, **kwargs)
        for name in ("total_budget", "sample_cost", "plan_cost"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("k_direct", "node_samples", "max_width"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if self.max_depth is not None and type(self.max_depth) is not int:
            raise ValueError("max_depth must be an integer or None")
        if type(exploration_proposals) is not int or exploration_proposals < 0:
            raise ValueError("exploration_proposals must be a non-negative integer")
        if self.k_direct != self.node_samples:
            raise ValueError("k_direct must equal node_samples for window calibration")
        if self.total_budget < self.k_direct * self.sample_cost:
            raise ValueError("total_budget cannot fund the common prefix")
        if type(self.proposer.tries) is not int or self.proposer.tries < 1:
            raise ValueError("planner tries must be a positive integer")
        if type(exploration_proposals) is not int or exploration_proposals < 0:
            raise ValueError("exploration_proposals must be a non-negative integer")
        self.exploration_proposals = exploration_proposals
        self.policy = policy
        self.stage_allocator = stage_allocator if stage_allocator is not None else StageAllocator(
            value=self.total_budget, sample_cost=self.sample_cost, plan_cost=self.plan_cost)
        parameters = self.stage_allocator.report()["parameters"]
        if parameters["sample_cost"] != self.sample_cost or parameters["plan_cost"] != self.plan_cost:
            raise ValueError("allocator and harness costs must agree")
        self.trace = trace if trace is not None else EventTrace()

    def _emit(self, event, **fields):
        self.trace.emit(event, attempt_id=self._attempt_id, task_id=self._task_id,
                        policy=self.policy, **fields)

    def solve(self, *, context, statement, task_id="", theorem_name="",
              domain="", source="", replay_direct=None, replay_proof_text=None):
        if replay_direct is not None:
            if (not isinstance(replay_direct, list) or not replay_direct
                    or len(replay_direct) > self.k_direct
                    or any(type(x) is not bool for x in replay_direct)):
                raise ValueError("invalid replay prefix")
            if any(replay_direct):
                if (sum(replay_direct) != 1 or not replay_direct[-1]
                        or not isinstance(replay_proof_text, str) or not replay_proof_text.strip()):
                    raise ValueError("successful replay needs a final success and accepted proof")
            elif len(replay_direct) != self.k_direct:
                raise ValueError("failed replay must exhaust the prefix")
        self._attempt_id = uuid.uuid4().hex
        self._task_id = task_id
        self._held = 0.0
        self._exploration_purchases = 0
        self._stage = "direct"
        self._node_id = "root"
        self._stage_tokens = dict.fromkeys(("direct", "planner", "child", "assembly"), 0)
        self._stage_calls = dict.fromkeys(self._stage_tokens, 0)
        self._prefix_replayed = replay_direct is not None
        self._prefix_tokens = 0
        self._emit("attempt_started", prefix_replayed=self._prefix_replayed,
                   total_budget=self.total_budget)
        try:
            result = super().solve(
                context=context, statement=statement, task_id=task_id,
                theorem_name=theorem_name, domain=domain, source=source,
                replay_direct=replay_direct, replay_proof_text=replay_proof_text)
        except BaseException as exc:
            self._emit("attempt_aborted", error_type=type(exc).__name__,
                       stage_tokens=dict(self._stage_tokens), stage_calls=dict(self._stage_calls),
                       expenditure_uncertain=True)
            raise
        self._emit("attempt_completed", solved=result["outcomes"]["D"],
                   budget_spent=result["budget_spent"], tokens=result["tokens"])
        return result

    def _sample(self, prompt):
        self._stage_calls[self._stage] += 1
        self._emit("inference_started", stage=self._stage, node_id=self._node_id)
        result = self.engine.infer(prompt)
        completion, tokens = clean_completion(result.text), result.stats.total_tokens
        self._stage_tokens[self._stage] += tokens
        meta = getattr(result, "meta", {})
        # Whitelist scalar diagnostics, never raw backend payloads or prompts.
        diagnostics = {"empty_completion": not bool(completion.strip())}
        reason = meta.get("done_reason")
        if reason in ("stop", "length", "load", "unload"):
            diagnostics["done_reason"] = reason
        for field in ("block_found", "header_found", "multi_decl"):
            if type(meta.get(field)) is bool:
                diagnostics[field] = meta[field]
        for field in ("prompt_tokens", "completion_tokens"):
            value = getattr(result.stats, field, None)
            if type(value) is int:
                diagnostics[field] = value
        self._emit("inference_completed", stage=self._stage, node_id=self._node_id,
                   tokens=tokens, **diagnostics)
        return completion, tokens

    def _afford(self, pool, amount, record, state, tag):
        if pool.remaining - self._held + 1e-9 < amount:
            state["guards"].append(tag)
            return False
        return True

    def _direct_phase(self, state, record, pool, context, statement, *, replay=None, replay_text=None):
        self._emit("window_started", stage="direct", node_id="root", replayed=replay is not None)
        try:
            solved = super()._direct_phase(state, record, pool, context, statement,
                                          replay=replay, replay_text=replay_text)
        except BaseException:
            self._emit("window_aborted", stage="direct", node_id="root")
            raise
        self._prefix_tokens = state["tokens"]
        self.stage_allocator.observe("direct", solved)
        self._emit("window_completed", stage="direct", node_id="root", success=solved,
                   samples=record["direct"]["n_samples"], replayed=replay is not None)
        return solved

    def _window(self, dag, node, context, record, state, pool, stage):
        cost = self.node_samples * self.sample_cost
        if not self._afford(pool, cost, record, state, "window"):
            node.status = NodeStatus.PRUNED
            self._emit("window_refused", node_id=node.id, stage=stage)
            return
        before_samples, before_tokens = state["samples"], state["tokens"]
        previous_stage, previous_node = self._stage, self._node_id
        previous_feedback = self.error_feedback
        self._stage, self._node_id = stage, node.id
        # Preserve the common-prefix sampling distribution for direct estimates.
        if stage == "direct":
            self.error_feedback = False
        self._emit("window_started", stage=stage, node_id=node.id, replayed=False)
        try:
            super()._prove_directly(dag, node, context, record, state, pool)
        except BaseException:
            self._emit("window_aborted", stage=stage, node_id=node.id)
            raise
        finally:
            self._stage, self._node_id = previous_stage, previous_node
            self.error_feedback = previous_feedback
        samples = state["samples"] - before_samples
        node.tokens += state["tokens"] - before_tokens
        solved = node.status is NodeStatus.PROVED
        if samples:
            if solved or samples == self.node_samples:
                self.stage_allocator.observe(stage, solved)
                self._emit("window_completed", stage=stage, node_id=node.id,
                           success=solved, samples=samples, replayed=False)
            else:
                self._emit("window_censored", stage=stage, node_id=node.id, samples=samples)
        else:
            self._emit("body_checked", stage=stage, node_id=node.id, success=solved,
                       paid_samples=0)

    def _decision(self, node, pool, *, split_attempted):
        available = max(0.0, pool.remaining - self._held)
        width = min(self.proposer.max_width, max(2, self.max_width - node.depth))
        can_split = (self.policy != "flat" and not split_attempted
                     and (self.max_depth is None or node.depth < self.max_depth))
        continuation = self.node_samples if node.id == "root" else 0
        decision = self.stage_allocator.choose(
            budget_left=available, width=width, node_samples=self.node_samples,
            planner_tries=self.proposer.tries, can_decompose=can_split,
            continuation_samples=continuation)
        decision["greedy_action"] = decision["action"]
        decision["reason"] = "energy" if self.policy == "adaptive" else self.policy
        observed_proposals = sum(self.stage_allocator.report()["counts"]["planner"].values())
        decision["exploration"] = {"proposal_cap": self.exploration_proposals,
                                   "observed_proposals": observed_proposals}
        # Root-only, smallest-package warm-up. Use completed proposal counts,
        # already checkpointed per arm; neither fabricated successes nor an
        # uncheckpointed exploration counter is needed across theorems.
        if (self.policy == "adaptive" and node.id == "root"
                and observed_proposals < self.exploration_proposals
                and "decompose:2" in decision["margins"]
                and decision["action"] != "decompose"):
            decision.update(action="decompose", width=2,
                            reserved_cost=self.proposer.tries * self.plan_cost
                            + 3 * self.node_samples * self.sample_cost,
                            reason="cold_start_exploration")
        if self.policy != "adaptive":
            # Fixed: widest affordable split once, then flat root continuation.
            packages = [w for w in range(2, width + 1)
                        if f"decompose:{w}" in decision["margins"]]
            if self.policy == "fixed" and packages:
                w = max(packages)
                decision.update(action="decompose", width=w,
                                reserved_cost=self.proposer.tries * self.plan_cost
                                + (w + 1) * self.node_samples * self.sample_cost)
            elif "sample" in decision["margins"]:
                decision.update(action="sample", width=1,
                                reserved_cost=self.node_samples * self.sample_cost)
            else:
                decision.update(action="stop", width=0, reserved_cost=0.0)
        self._emit("allocation_decision", node_id=node.id, depth=node.depth,
                   held_cost=self._held, decision=decision)
        return decision

    def _solve_node(self, dag, node, context, record, state, pool):
        split_attempted = False
        if node.id != "root":
            self._window(dag, node, context, record, state, pool, "child")
        while node.status is not NodeStatus.PROVED:
            decision = self._decision(node, pool, split_attempted=split_attempted)
            if decision["action"] == "stop":
                node.status = NodeStatus.FAILED
                break
            if decision["action"] == "sample":
                # A continuation is genuinely flat even after a failed assembly;
                # otherwise premise-conditioned samples would train the direct prior.
                dependencies = node.deps
                node.deps = []
                try:
                    self._window(dag, node, context, record, state, pool, "direct")
                finally:
                    node.deps = dependencies
            else:
                split_attempted = True
                self._package(dag, node, context, record, state, pool, decision)
        if node.id == "root" and node.status is NodeStatus.PROVED:
            # Structural proof is a complete kernel-checked declaration block,
            # unlike the suffix returned by the direct-prefix path.
            record["accepted_completion"] = node.proof_text

    def _package(self, dag, node, context, record, state, pool, decision):
        reserve = decision["reserved_cost"]
        if not self._afford(pool, reserve, record, state, "package"):
            raise RuntimeError("allocation exceeded available package budget")
        width = decision["width"]
        if decision.get("reason") == "cold_start_exploration":
            self._exploration_purchases += 1
        window_cost = self.node_samples * self.sample_cost
        outer_held = self._held
        self._held += (width + 1) * window_cost
        self._emit("package_reserved", node_id=node.id, reserved_cost=reserve,
                   held_cost=self._held, width=width)
        draws = 0

        def pay_draw():
            nonlocal draws
            if draws >= self.proposer.tries:
                return False
            if not self._charge(pool, self.plan_cost, record, state, tag="plan_draw"):
                return False
            draws += 1
            self._stage_calls["planner"] += 1
            self._emit("inference_started", stage="planner", node_id=node.id, draw=draws)
            return True

        try:
            try:
                lemmas = self.proposer.propose(
                    node.statement, self._planner_base(dag, node, record), width=width,
                    goal_context=self._planner_context(dag, node),
                    parent_key=signature_key(node.statement), strict=node.depth >= 1,
                    before_draw=pay_draw)
            except BaseException:
                self._emit("proposal_aborted", node_id=node.id, charged_draws=draws)
                raise
            finally:
                state["tokens"] += self.proposer.last_tokens
                state["plan_calls"] += draws
                self._stage_tokens["planner"] += self.proposer.last_tokens
                self._emit("planner_accounted", node_id=node.id, charged_draws=draws,
                           completed_draws=self.proposer.last_draws,
                           tokens=self.proposer.last_tokens)
            children = []
            deps = []
            if self.relevance_gate:
                # The audited spend rule, applied to the pilot's own
                # proposal path: composition against children whose
                # conclusions share no symbol with the parent converted
                # zero of seventeen near-miss roots.
                lemmas = self._filter_relevant(lemmas, node, state)
            for lemma in lemmas[:width]:
                key = signature_key(lemma)
                existing = state["sig_index"].get(key) if key else None
                if existing is not None:
                    # A DAG reachability check, not just node-id ancestry:
                    # sibling merges can otherwise introduce indirect cycles.
                    if existing == node.id or self._reaches(dag, existing, node.id):
                        continue
                    if existing not in deps:
                        deps.append(existing)
                        state["merges"] += 1
                    continue
                child = ProofNode(id=f"{node.id}.c{len(children) + 1}",
                                  statement=lemma, depth=node.depth + 1)
                dag.add(child)
                if key is not None:
                    state["sig_index"][key] = child.id
                children.append(child)
                deps.append(child.id)
            node.deps = deps
            self.stage_allocator.observe("planner", bool(deps))
            self._emit("proposal_completed", node_id=node.id, children=[c.id for c in children],
                       dependencies=deps, admitted=bool(deps))
            if not deps:
                return
            state["sm"].begin_decomposition(node_id=node.id, depth=node.depth,
                                            width=len(children), merged=state["merges"])
            # Unused width and unused retries become slack. Each child can use
            # slack recursively, but never a sibling or ancestor's window.
            self._held = outer_held + (len(children) + 1) * window_cost
            for child in children:
                self._held -= window_cost
                self._solve_node(dag, child, context, record, state, pool)
            self._held -= window_cost
            if dag.dep_proofs(node):
                node.status = NodeStatus.OPEN
                self._window(dag, node, context, record, state, pool, "assembly")
            else:
                node.status = NodeStatus.FAILED
                self._emit("assembly_skipped", node_id=node.id, reason="no_proved_dependency")
        finally:
            self._held = outer_held
            self._emit("package_released", node_id=node.id, held_cost=self._held,
                       budget_left=pool.remaining)

    @staticmethod
    def _reaches(dag, start, target):
        pending, seen = [start], set()
        while pending:
            current = pending.pop()
            if current == target:
                return True
            if current not in seen:
                seen.add(current)
                pending.extend(dag.nodes[current].deps)
        return False

    def _finalize(self, record, state, pool, *, unresolved, size):
        record = super()._finalize(record, state, pool, unresolved=unresolved, size=size)
        record["stage_allocator"] = self.stage_allocator.report()
        record["pilot"] = {
            "attempt_id": self._attempt_id, "policy": self.policy,
            "stage_tokens": dict(self._stage_tokens), "stage_calls": dict(self._stage_calls),
            "prefix_tokens": self._prefix_tokens, "prefix_replayed": self._prefix_replayed,
            "exploration_proposals": self.exploration_proposals,
            "exploration_purchases": self._exploration_purchases,
        }
        return record
