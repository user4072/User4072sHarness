"""Verification-gated proof DAG orchestration (Sections 7, 17, 20, 21, 27, 32, 33).

The ProofHarness turns one theorem into a run of the multi-state DAG:

    skill lookup          cached kernel-verified proof reused (Section 16 bottom)
    direct sampling       k flat prover calls, kernel-gated as they arrive;
                          this stream defines baselines A/B/C exactly as v15
    decomposition         on failure the engine proposes auxiliary lemmas,
                          each becoming a DAG node (Sections 21, 25, 32);
                          ``max_depth=None`` makes depth adaptive: a chain
                          descends until a trivial (kernel-proved) state,
                          the shared budget, or an allocator refusal stops it
    frontier scheduling   ready nodes are proved shallowest-first under a
                          shared budget (Sections 17-18); a node that cannot
                          be paid for is pruned, not started (Section 27)
    composition           a parent is verified against its proved children as
                          ONE kernel command block, so soundness is checked,
                          never assumed
    consolidation         every proved node enters the lemma library

Structure is spent only where flat sampling failed (Section 20): easy
theorems never leave the root. Every structural decision is attributable:
the sampler and the decomposer share one frozen engine, and every sample and
planning call is counted in one budget pool.

The verifier must already hold the theorem's import context (``load_context``);
the experiment batches theorems by context so each expensive Mathlib load is
amortized across the whole group.
"""

from __future__ import annotations

from typing import Any

from ach.core.energy import energy
from ach.inference.base import InferenceEngine
from ach.inference.lean_repl import LeanReplVerifier
from ach.proving.allocator import EnergyAllocator
from ach.proving.binders import (
    AUTO_IMPLICIT_OFF,
    lift_child,
    shares_symbols,
)
from ach.proving.dag import NodeStatus, ProofDAG, ProofNode
from ach.proving.decomposer import LemmaProposer
from ach.proving.library import LemmaLibrary
from ach.proving.states import ProofStateMachine
from ach.proving.syntax import (
    body_after_by,
    clean_completion,
    declaration_name,
    join_declarations,
    sanitize_name,
    signature_key,
)
from ach.scheduling.resource_manager import Budget
from ach.topology.similarity import similarity

# Same official completion prompt as experiments.benchmarks.formalmath;
# duplicated here so the ach package does not import from experiments.
PROMPT_PREFIX = "\nComplete the following Lean 4 code:\n```lean4\n"

# Assembly prompt note (the composition audit's mechanism): proved children
# were offered as preceding declarations but never cited -- 102 model draws
# produced zero child citations. The comment tells the completer the lemmas
# are real, named, and meant to be used; it rides in the prompt only and is
# never part of the checked code.
COMPOSE_NOTE = (
    "-- The lemmas above are already proved and kernel-checked.  Use one\n"
    "-- with its name when it applies (e.g. `exact thm_aux1 ...`).  Ignore\n"
    "-- any lemma that does not apply: prove the theorem directly then.\n"
    "-- Do not restate or reprove the lemmas.\n"
)


def feedback_digest(errors: list[str], *, cap: int = 3, width: int = 200) -> str:
    """Compact Lean comment of prior kernel rejections (v19 mechanism B).

    Rendered as a block comment so it can sit between the import context
    and the declarations without elaborating: the model is *told* what the
    kernel rejected, the checked code is untouched. Whitespace-normalized
    and capped so the note cannot crowd out the goal it annotates.
    """
    if not errors:
        return ""
    shown = errors[-cap:]
    lines = [
        " ".join(str(e).split())[:width] or "(kernel gave no message)"
        for e in shown
    ]
    body = "\n".join(f"  error: {line}" for line in lines)
    return (
        f"/- kernel rejected earlier attempts on this goal "
        f"(last {len(shown)}):\n{body}\n-/\n"
    )


class ProofHarness:
    """Runs one theorem through skill reuse, sampling, and lemma decomposition."""

    def __init__(
        self,
        engine: InferenceEngine,
        verifier: LeanReplVerifier,
        *,
        total_budget: float = 24.0,
        sample_cost: float = 1.0,
        plan_cost: float = 1.0,
        skill_cost: float = 0.1,
        k_direct: int = 8,
        node_samples: int = 4,
        max_width: int = 4,
        max_depth: int | None = 1,
        library: LemmaLibrary | None = None,
        proposer: LemmaProposer | None = None,
        premise_similarity: float = 0.0,
        max_extra_premises: int = 2,
        library_similarity: float = 0.0,
        error_feedback: bool = False,
        allocator: EnergyAllocator | None = None,
        strict_children: bool = True,
        auto_lift: bool = True,
        relevance_gate: bool = True,
        compose_note: bool = True,
    ):
        if k_direct < 1:
            raise ValueError("k_direct must be at least 1")
        if node_samples < 1:
            raise ValueError("node_samples must be at least 1")
        if max_width < 2:
            raise ValueError("max_width must be at least 2")
        if max_depth is not None and max_depth < 0:
            raise ValueError("max_depth must be non-negative")
        if not 0.0 <= premise_similarity <= 1.0:
            raise ValueError("premise_similarity must be in [0, 1]")
        self.engine = engine
        self.verifier = verifier
        self.library = library
        self.total_budget = total_budget
        self.sample_cost = sample_cost
        self.plan_cost = plan_cost
        self.skill_cost = skill_cost
        self.k_direct = k_direct
        self.node_samples = node_samples
        self.max_width = max_width
        # None = adaptive depth (Section 20): no fixed cap. Termination is
        # still guaranteed — chains strictly shrink at depth >= 1, the budget
        # must cover each layer before it starts, and the allocator (when
        # enabled) refuses positive-marginal-energy escalation.
        self.max_depth = max_depth
        self.proposer = proposer or LemmaProposer(engine, max_width=max_width)
        # Section 9.2 similarity interaction between proof nodes: proved
        # lemmas may be offered as extra premises to unrelated open goals.
        # Off by default — every extra premise is elaborated on every kernel
        # check, so the kernel-time cost must be worth it.
        self.premise_similarity = premise_similarity
        self.max_extra_premises = max_extra_premises
        # Cross-theorem reuse (Sections 14-16 via Section 9.2): stored lemma
        # library entries may be offered as extra premises to later goals.
        # 0.0 disables. Every candidate is kernel-checked, so a wrong hit
        # costs time, never soundness.
        self.library_similarity = library_similarity
        # v19 mechanism B (Section 9.1 local interaction): from a structural
        # node's second sample on, a digest of the kernel's previous
        # rejections rides in the prompt as a Lean comment. Off by default;
        # the direct phase (arms A/B/C) never uses it, so the paired B-vs-D
        # stream invariant is preserved. Prompt tokens are charged by the
        # engine (prompt_eval + eval), so the digest is never free.
        self.error_feedback = error_feedback
        # Gap #2: Section 19 as the controller. When set, every structural
        # purchase — a planning call, another node sample — must show a
        # negative marginal energy against the allocator's running success
        # estimate, or it is refused before it starts. ``value`` should equal
        # ``total_budget`` for a budget-equivalent valuation (the allocator's
        # own default matches this harness's default). None preserves the
        # v19 fixed policy exactly.
        self.allocator = allocator
        # Composition-audit repairs (the depth/children bottleneck).  With
        # ``autoImplicit`` on, a proposed child that mentions a parent
        # variable without binding it still compiles --- as a fresh
        # implicitly quantified lemma that says nothing about its goal (33
        # of 53 audited near-miss children were disconnected this way).
        # ``strict_children`` checks every non-root declaration under
        # ``autoImplicit false`` (scoped per check), so disconnection
        # becomes a kernel error instead of a false "PROVED".
        # ``auto_lift`` answers those errors mechanically: the child is
        # closed over the parent's binders and its proof replayed after the
        # matching ``intro`` (47 of 53 audited children lift cleanly, at
        # zero model cost; the kernel still judges the replay).  The
        # ``relevance_gate`` drops proposals whose conclusion shares no
        # identifier with the parent's conclusion (measured: 0 conversions
        # from irrelevant children, 24 wasted assembly draws), and
        # ``compose_note`` tells the completer the proved lemmas are there
        # to be used (102 audited draws cited none).
        self.strict_children = strict_children
        self.auto_lift = auto_lift
        self.relevance_gate = relevance_gate
        self.compose_note = compose_note

    # -- public API -------------------------------------------------------

    def solve(
        self,
        *,
        context: str,
        statement: str,
        task_id: str = "",
        theorem_name: str = "",
        domain: str = "",
        source: str = "",
        replay_direct: list[bool] | None = None,
        replay_proof_text: str | None = None,
    ) -> dict[str, Any]:
        """Prove one theorem; returns a record for checkpointing/summaries.

        ``replay_direct`` re-plays a previous run's direct-phase outcomes
        without touching the engine (the paired-stream device that lets two
        policies share one generation budget); ``replay_proof_text`` is the
        kernel-accepted completion to consolidate when the replay succeeds.
        """
        pool = Budget(total=self.total_budget)
        sm = ProofStateMachine()
        if self.allocator is not None:
            self.allocator.begin_theorem(task_id)
        # Proposition signature -> node id, so a re-proposed lemma links to
        # the node that already owns it (Section 26 merge) instead of being
        # sampled twice. Root included: a lemma restating the goal is dropped.
        sig_index: dict[str, str] = {}
        state = {
            "tokens": 0,
            "plan_calls": 0,
            "guards": [],
            "library_hits": 0,
            "premise_offers": 0,
            "samples": 0,
            "merges": 0,
            "skill_reuses": 0,
            "skill_sources": [],
            "feedback_uses": 0,
            "node_errors": {},
            "irrelevant_dropped": 0,
            "lifted_children": 0,
            "sm": sm,
            "sig_index": sig_index,
        }
        record = {
            "task_id": task_id,
            "theorem_name": theorem_name,
            "domain": domain,
            "source": source,
            "statement": " ".join(statement.split())[:200],
            "outcomes": {"A": False, "B": False, "C": False, "D": False},
            "skill_hit": False,
            "library_hits": 0,
            "premise_offers": 0,
            "skill_reuses": 0,
            "skill_sources": [],
            "feedback_uses": 0,
            "direct": {"n_samples": 0, "first_success": None},
            "dag": None,
            "structure": "failed",
            "samples": 0,
            "tokens": 0,
            "plan_calls": 0,
            "merges": 0,
            "irrelevant_dropped": 0,
            "lifted_children": 0,
            "budget_spent": 0.0,
            "guards": [],
            "states": sm.report(),
            "energy_terms": None,
            "energy": None,
            "allocator": None,
        }

        if self._try_skill(state, record, pool, context, statement):
            record["skill_hit"] = True
            record["structure"] = "skill"
            record["outcomes"]["D"] = True
            sm.resolve("skill_reused", key=state.get("skill_key", ""))
            return self._finalize(record, state, pool, unresolved=0.0, size=1)

        if self._direct_phase(
            state, record, pool, context, statement,
            replay=replay_direct, replay_text=replay_proof_text,
        ):
            record["structure"] = "sampling"
            sm.resolve("kernel_verified", flat_samples=record["direct"]["n_samples"])
            return self._finalize(record, state, pool, unresolved=0.0, size=1)

        dag = ProofDAG()
        dag.add(ProofNode(id="root", statement=statement, depth=0))
        root_key = signature_key(statement)
        if root_key is not None:
            sig_index[root_key] = "root"
        self._solve_node(dag, dag.root, context, record, state, pool)
        record["dag"] = dag.to_dict()
        solved = dag.root.status is NodeStatus.PROVED
        record["outcomes"]["D"] = solved
        record["structure"] = "decomposition" if len(dag.nodes) > 1 else "sampling"
        proved = sum(
            1 for n in dag.nodes.values() if n.status is NodeStatus.PROVED
        )
        unresolved = 1.0 - (proved / len(dag.nodes))
        if solved:
            sm.resolve("kernel_verified", composed=True)
        elif state["guards"]:
            sm.resolve("budget_guard", tags=list(state["guards"]))
        elif state["plan_calls"] and len(dag.nodes) == 1:
            sm.resolve("planner_unhelpful")
        else:
            sm.resolve("unsolved", size=len(dag.nodes))
        return self._finalize(record, state, pool, unresolved=unresolved, size=len(dag.nodes))

    # -- phases -------------------------------------------------------------

    def _try_skill(
        self,
        state: dict[str, Any],
        record: dict[str, Any],
        pool: Budget,
        context: str,
        statement: str,
    ) -> bool:
        """Reuse a stored kernel-verified proof, re-checked before trusting it."""
        if self.library is None:
            return False
        entry = self.library.lookup(context, statement)
        if entry is None:
            return False
        if not self._charge(pool, self.skill_cost, record, state, tag="skill"):
            return False
        state["library_hits"] += 1
        key = entry["key"]
        check = self.verifier.check(entry["proof_text"])
        self.library.record_use(key, check.verified)
        if not check.verified:
            # A stored block that no longer verifies is dead weight; drop it
            # instead of paying for the same rejection on every later task.
            self.library.remove(key)
            return False
        state["skill_key"] = key
        state["sm"].begin_skill(key=key)
        return True

    def _direct_phase(
        self,
        state: dict[str, Any],
        record: dict[str, Any],
        pool: Budget,
        context: str,
        statement: str,
        *,
        replay: list[bool] | None = None,
        replay_text: str | None = None,
    ) -> bool:
        """The paired flat-sampling stream (v15 semantics); A/B/C live here.

        With ``replay`` the stream's outcomes come from an earlier run and no
        engine call is made — the sample budget is still charged, so cost
        accounting stays exact.
        """
        samples: list[dict[str, Any]] = []
        first_success: int | None = None
        prompt = PROMPT_PREFIX + context + statement
        for index in range(self.k_direct):
            if not self._charge(pool, self.sample_cost, record, state, tag="sample"):
                break
            if replay is not None:
                verified = bool(index < len(replay) and replay[index])
                completion = replay_text if verified else ""
                tokens = 0
            else:
                completion, tokens = self._sample(prompt)
                state["tokens"] += tokens
                verified = self.verifier.check(statement + completion).verified
            if self.allocator is not None:
                # Observation only, never gating: the direct phase defines
                # the paired A/B/C stream and must stay identical with or
                # without an allocator. Replay outcomes count exactly as
                # live ones did.
                self.allocator.observe("root", verified)
            state["samples"] += 1
            samples.append({"verified": verified, "text": completion})
            if verified:
                first_success = index
                break
        record["direct"] = {
            "n_samples": len(samples),
            "first_success": first_success,
        }
        solved = first_success is not None
        if solved:
            # D subsumes B/C by construction: the theorem is proved.
            record["outcomes"]["A"] = first_success == 0
            record["outcomes"]["B"] = True
            record["outcomes"]["C"] = True
            record["outcomes"]["D"] = True
            # The accepted completion, so later phases can replay this
            # stream without regenerating it.
            record["accepted_completion"] = samples[first_success]["text"]
            if self.library is not None:
                # Consolidate the accepted root proof for later tasks
                # (Sections 14-16): reuse is re-verified on every lookup.
                self.library.add(
                    context,
                    statement,
                    statement + samples[first_success]["text"],
                    source_task=record["task_id"],
                )
        return solved

    def _solve_node(
        self,
        dag: ProofDAG,
        node: ProofNode,
        context: str,
        record: dict[str, Any],
        state: dict[str, Any],
        pool: Budget,
    ) -> None:
        """Prove one node whose dependencies are satisfied.

        The root is special: its flat attempts already failed in the direct
        phase, so structure comes first (Sections 21/32). Every deeper node
        tries direct sampling first and only earns a decomposition attempt by
        failing (Section 33 dynamic replanning) — planning calls are never
        spent on goals that were never hard.
        """
        if node.depth == 0:
            children = self._try_decompose(dag, node, record, state, pool)
            if children is None:
                return  # no usable structure; nothing left to buy
            for child in children:
                self._solve_node(dag, child, context, record, state, pool)
            # Compose upward only when at least one premise exists; with all
            # children failed the assembly would just repurchase the flat
            # phase's failure at full sample price (Section 17).
            if dag.dep_proofs(node):
                self._prove_directly(dag, node, context, record, state, pool)
            else:
                node.status = NodeStatus.FAILED
            return

        # v19 mechanism A: cross-theorem skill reuse answers a non-root goal
        # before any sampling is spent on it (zero samples on a hit).
        if self._try_node_skill(dag, node, context, record, state, pool):
            return
        self._prove_directly(dag, node, context, record, state, pool)
        if node.status is not NodeStatus.FAILED or (
            self.max_depth is not None and node.depth >= self.max_depth
        ):
            return
        # Replan once per level: the failed goal becomes a parent of smaller
        # goals; if they resolve, the node reopens for an assembly pass.
        children = self._try_decompose(dag, node, record, state, pool)
        if children is None:
            return
        for child in children:
            self._solve_node(dag, child, context, record, state, pool)
        if dag.dep_proofs(node):
            node.status = NodeStatus.OPEN
            self._prove_directly(dag, node, context, record, state, pool)

    def _try_node_skill(
        self,
        dag: ProofDAG,
        node: ProofNode,
        context: str,
        record: dict[str, Any],
        state: dict[str, Any],
        pool: Budget,
    ) -> bool:
        """mechanism A: reuse a stored proof for a *non-root* goal.

        The root's skill path is ``_try_skill``; this is the cross-theorem
        channel — a subgoal proposed during theorem B whose proposition
        matches a lemma proved during theorem A is answered from the library
        (re-verified by the kernel) instead of being re-sampled from
        scratch. Keys are name-independent proposition signatures, so the
        stored statement may carry a different theorem name.
        """
        if self.library is None or node.depth == 0:
            return False
        entry = self.library.lookup(context, node.statement)
        if entry is None:
            return False
        if not self._charge(pool, self.skill_cost, record, state, tag="skill"):
            return False
        state["library_hits"] += 1
        key = entry["key"]
        check = self.verifier.check(entry["proof_text"])
        self.library.record_use(key, check.verified)
        if not check.verified:
            # Same discipline as the root path: a stored block that no
            # longer verifies is dead weight, dropped on first contact.
            self.library.remove(key)
            return False
        node.status = NodeStatus.PROVED
        node.proof_text = entry["proof_text"]
        state["skill_reuses"] += 1
        state["skill_sources"].append(
            {"node": node.id, "source_task": entry.get("source_task", "")}
        )
        # Mid-path skill is a tier-0 transition; the structural run level
        # stays as-is (the decomposition that produced this node is real).
        state["sm"].begin_skill(node_id=node.id, key=key)
        return True

    def _try_decompose(
        self,
        dag: ProofDAG,
        node: ProofNode,
        record: dict[str, Any],
        state: dict[str, Any],
        pool: Budget,
    ) -> list[ProofNode] | None:
        """Spend one planning call to give ``node`` auxiliary children.

        Deeper splits are informed and constrained (H6 anti-degeneration):
        the planner sees the ancestor chain and proved siblings as ``--``
        comment context, width decays with depth (``max(2, max_width -
        depth)``), and children of depth ≥ 1 must be strictly smaller than
        their parent — a split that does not shrink the goal is refused.
        """
        sm: ProofStateMachine = state["sm"]
        node_id = node.id
        if self.max_depth is not None and node.depth >= self.max_depth:
            return None
        if self.allocator is not None:
            decision = self.allocator.decide(
                can_decompose=True,
                node_id=node_id,
                width=max(2, self.max_width - node.depth),
                samples_per_child=self.node_samples,
                node_count=len(dag.nodes),
                budget_left=pool.remaining,
            )
            if decision.action != "decompose":
                # Refused structure is counted, never started (Section 17).
                sm.guard("energy_refused", node_id)
                return None
        # Section 17: never begin structure the budget cannot finish.
        reserve = self.plan_cost + self.node_samples * self.sample_cost
        if not self._afford(pool, reserve, record, state, tag="decompose"):
            sm.guard("decompose", node_id)
            return None
        # Charge per planner draw, not per proposal: retries must pay from
        # the same pool and cannot start unpaid (offline audit, §3.3).
        def pay_draw() -> bool:
            return self._charge(pool, self.plan_cost, record, state,
                                tag="plan_draw")

        lemmas = self.proposer.propose(
            node.statement,
            self._planner_base(dag, node, record),
            width=max(2, self.max_width - node.depth),
            goal_context=self._planner_context(dag, node),
            parent_key=signature_key(node.statement),
            strict=node.depth >= 1,
            before_draw=pay_draw,
        )
        state["tokens"] += self.proposer.last_tokens
        # plan_calls counts model draws, not proposals: a retried planner
        # (tries > 1) must account every draw it spent.
        state["plan_calls"] += self.proposer.last_draws
        if not lemmas:
            return None
        if self.relevance_gate:
            lemmas = self._filter_relevant(lemmas, node, state)
            if not lemmas:
                return None
        # Section 26 merge / Section 9.2 similarity edges: a proposed lemma
        # restating an existing node's proposition links to that node instead
        # of being sampled again. Self-, ancestor-, and descendant-links are
        # dropped: they would be trivial or cyclic dependencies.
        sig_index = state["sig_index"]
        children: list[ProofNode] = []
        deps: list[str] = []
        for lemma in lemmas:
            key = signature_key(lemma)
            existing = sig_index.get(key) if key else None
            if existing is not None:
                if (
                    existing == node.id
                    or existing.startswith(node.id + ".")
                    or node.id.startswith(existing + ".")
                ):
                    continue  # would be a cycle, not a premise
                deps.append(existing)
                state["merges"] += 1
                continue
            child = ProofNode(
                id=f"{node.id}.c{len(children) + 1}",
                statement=lemma,
                depth=node.depth + 1,
            )
            dag.add(child)
            if key is not None:
                sig_index[key] = child.id
            children.append(child)
            deps.append(child.id)
        node.deps = deps
        sm.begin_decomposition(
            node_id=node_id,
            depth=node.depth,
            width=len(children),
            merged=state["merges"],
        )
        return children

    def _filter_relevant(
        self, lemmas: list[str], node: ProofNode, state: dict[str, Any]
    ) -> list[str]:
        """Drop proposals whose conclusion shares no parent-conclusion symbol.

        The audited spend rule (composition near-miss analysis): irrelevant
        children converted zero of seventeen roots, so their sampling and
        assembly windows are refused, not spent.  Partial drops are counted;
        a round that is entirely irrelevant returns an empty list and the
        decomposition attempt ends here --- the planning draws stay charged,
        because they were spent.
        """
        relevant = [
            lemma for lemma in lemmas if shares_symbols(lemma, node.statement)
        ]
        dropped = len(lemmas) - len(relevant)
        if dropped:
            state["sm"].guard("irrelevant_children", node.id)
            state["guards"].append("irrelevant_children")
        state["irrelevant_dropped"] = (
            state.get("irrelevant_dropped", 0) + dropped
        )
        return relevant

    def _parent_statement(self, dag: ProofDAG, node: ProofNode) -> str | None:
        """The declaration of ``node``'s immediate parent, if any."""
        if node.id == "root" or "." not in node.id:
            return None
        parent = dag.nodes.get(node.id.rsplit(".", 1)[0])
        return parent.statement if parent is not None else None

    def _ancestors(self, dag: ProofDAG, node: ProofNode) -> list[ProofNode]:
        """The chain root -> ... -> parent of ``node`` (deps point downward)."""
        chain: list[ProofNode] = []
        current = node
        seen = {node.id}
        while current.id != "root":
            parent = next(
                (
                    other
                    for other in dag.nodes.values()
                    if current.id in other.deps
                ),
                None,
            )
            if parent is None or parent.id in seen:
                break
            chain.append(parent)
            seen.add(parent.id)
            current = parent
        return list(reversed(chain))

    def _planner_base(self, dag: ProofDAG, node: ProofNode, record: dict[str, Any]) -> str:
        """A declaration-name base unique across the whole DAG.

        Depth-2+ proposals rename to ``<base>_aux<n>`` per call, so the base
        must differ per *node*, not per theorem: two depth-1 siblings both
        proposing ``thm_aux1`` would collide inside one composed kernel
        block. Node-id suffixes make every call's namespace disjoint.
        """
        root_name = (
            record.get("theorem_name")
            or declaration_name(dag.root.statement)
            or "thm"
        )
        base = sanitize_name(root_name)
        if node.id != "root":
            base = f"{base}_{node.id.removeprefix('root.').replace('.', '_')}"
        return base

    def _planner_context(self, dag: ProofDAG, node: ProofNode) -> str:
        """Informed deep-decomposition context as ``--`` comment lines.

        A depth-2 split sees: the ancestor chain (so the lemma serves the
        outer theorem, not an unrelated restatement) and every proved node's
        proposition (usable premises). Propositions are shown as α-keys —
        one line, name-independent — because this is context for planning,
        not code the model continues.
        """
        if node.id == "root":
            return ""
        parts: list[str] = []
        ancestors = self._ancestors(dag, node)
        if ancestors:
            parts.append(
                "-- This goal arose inside a larger proof; the outermost goal is:"
            )
            for ancestor in ancestors:
                key = signature_key(ancestor.statement)
                if key:
                    parts.append(f"--   {key[:240]}")
        proved = [
            other
            for other in dag.nodes.values()
            if other.status is NodeStatus.PROVED and other.id != node.id
        ]
        if proved:
            parts.append("-- Already proved inside this proof, usable as premises:")
            for other in proved[:4]:
                key = signature_key(other.statement)
                if key:
                    parts.append(f"--   {key[:240]}")
        if not parts:
            return ""
        return "\n".join(parts) + "\n"

    def _prove_directly(
        self,
        dag: ProofDAG,
        node: ProofNode,
        context: str,
        record: dict[str, Any],
        state: dict[str, Any],
        pool: Budget,
    ) -> None:
        """Sample tactic bodies until the kernel accepts node against its deps."""
        sm: ProofStateMachine = state["sm"]
        # A proposal may arrive already carrying a tactic body. Try it
        # verbatim first — a kernel check costs no prover budget — and if it
        # fails, keep only the signature so sampled tactics have somewhere
        # to land.
        if body_after_by(node.statement):
            blocks, _hits = self._select_extras(dag, node, context)
            # § 9.2 telemetry: every within-DAG premise offer is counted so
            # an ablation can tell a silent channel from a useless one.
            state["premise_offers"] += max(0, len(blocks) - _hits)
            blocks = [*blocks, *dag.dep_proofs(node)]
            code = join_declarations([*blocks, self._strict_stmt(node)])
            if self.verifier.check(code).verified:
                node.status = NodeStatus.PROVED
                node.proof_text = code
                self._consolidate(context, node, record)
                return
            lifted = self._attempt_lift(dag, node, node.statement, state)
            if lifted is not None:
                code = join_declarations([*blocks, lifted])
                node.status = NodeStatus.PROVED
                node.proof_text = code
                self._consolidate(context, node, record)
                return
            marker = ":= by"
            node.statement = node.statement[
                : node.statement.rfind(marker) + len(marker)
            ]
        deps = dag.dep_proofs(node)
        extras, lib_hits = self._select_extras(dag, node, context)
        if lib_hits:
            state["library_hits"] += lib_hits
        state["premise_offers"] += max(0, len(extras) - lib_hits)
        # The audited spend rule: composition against children whose
        # conclusions share no identifier with this goal's conclusion
        # converted zero of seventeen near-miss roots, so refuse the window
        # instead of buying it (the planner's draws are already spent).
        if (
            self.relevance_gate
            and node.deps
            and not any(
                dep in dag.nodes
                and shares_symbols(
                    dag.nodes[dep].statement, node.statement
                )
                for dep in node.deps
            )
        ):
            sm.guard("irrelevant_children", node.id)
            state["guards"].append("irrelevant_children")
            node.status = NodeStatus.FAILED
            return
        if deps or extras:
            sm.begin_compose(node_id=node.id, premises=len(deps) + len(extras))
        # The completer must see the proved lemmas it may reference: they are
        # shown as preceding declarations, exactly as they will be checked.
        prefix = join_declarations([*extras, *deps, node.statement])
        # v19 mechanism B: prior rejections of *this goal*, accumulated per
        # node (a reopened node remembers its earlier samples too). The
        # digest rides between the import context and the declarations; it
        # is never part of check_code, so verification is untouched.
        node_errors = state["node_errors"].setdefault(node.id, [])
        for _ in range(self.node_samples):
            if self.allocator is not None:
                decision = self.allocator.decide(
                    can_sample=True,
                    node_id=node.id,
                    node_count=len(dag.nodes),
                    budget_left=pool.remaining,
                    samples_spent=node.samples_spent,
                    max_samples=self.node_samples,
                )
                if decision.action != "sample":
                    # The window stops while budget remains: another sample's
                    # marginal energy is positive, so the node fails honestly
                    # instead of draining the pool.
                    node.status = NodeStatus.FAILED
                    return
            if not self._charge(
                pool, self.sample_cost, record, state, tag="node_sample"
            ):
                node.status = NodeStatus.PRUNED
                return
            prompt = PROMPT_PREFIX + context
            if self.error_feedback and node_errors:
                prompt += feedback_digest(node_errors)
                state["feedback_uses"] += 1
            if self.compose_note and (deps or extras):
                prompt += COMPOSE_NOTE
            prompt += prefix
            completion, tokens = self._sample(prompt)
            state["tokens"] += tokens
            node.samples_spent += 1
            state["samples"] += 1
            check_code = join_declarations(
                [*extras, *deps, self._strict_stmt(node) + completion]
            )
            check = self.verifier.check(check_code)
            if not check.verified:
                # The strict check is the primary verdict; the mechanical
                # lift is the repair channel for a child that failed it by
                # mentioning parent variables without binding them.
                lifted = self._attempt_lift(
                    dag, node, node.statement + completion, state
                )
                if lifted is not None:
                    node.status = NodeStatus.PROVED
                    node.proof_text = join_declarations(
                        [*extras, *deps, lifted]
                    )
                    self._consolidate(context, node, record)
                    if self.allocator is not None:
                        self.allocator.observe(node.id, True)
                    return
            if self.allocator is not None:
                # Every structural kernel verdict trains the estimate —
                # successes included. The free verbatim-body check above
                # prices no sample and is deliberately not observed.
                self.allocator.observe(node.id, check.verified)
            if check.verified:
                node.status = NodeStatus.PROVED
                node.proof_text = check_code
                self._consolidate(context, node, record)
                return
            if self.error_feedback:
                node_errors.extend(check.errors or ["kernel check failed"])
        node.status = NodeStatus.FAILED

    def _strict_stmt(self, node: ProofNode) -> str:
        """The node declaration, strictness-scoped when the flag applies.

        ``set_option ... in`` binds the option to exactly this command, so
        the shared REPL session never inherits it.  The root keeps the
        benchmark's own checking semantics; children — internal structure —
        cannot silently quantify over fresh names.
        """
        if self.strict_children and node.depth >= 1:
            return f"{AUTO_IMPLICIT_OFF}\n{node.statement}"
        return node.statement

    def _attempt_lift(
        self,
        dag: ProofDAG,
        node: ProofNode,
        full_child_stmt: str,
        state: dict[str, Any],
    ) -> str | None:
        """Mechanically close a failed child over its parent's binders.

        Returns the kernel-checkable lifted block (strict prefix + lifted
        declaration), or ``None`` when there is no parent, the heads do not
        parse, or the kernel rejects the replay.  A success also replaces
        ``node.statement`` with the lifted, connection-preserving form so
        every later composition sees the child the way the kernel accepted
        it.
        """
        if not self.auto_lift or node.depth < 1:
            return None
        parent = self._parent_statement(dag, node)
        if parent is None:
            return None
        lifted = lift_child(parent, full_child_stmt, node.id)
        if lifted is None:
            return None
        code = f"{AUTO_IMPLICIT_OFF}\n{lifted}"
        check = self.verifier.check(code)
        if not check.verified:
            return None
        node.statement = lifted
        node.lifted = True
        state["lifted_children"] = state.get("lifted_children", 0) + 1
        return code

    def _consolidate(
        self, context: str, node: ProofNode, record: dict[str, Any]
    ) -> None:
        if self.library is not None:
            self.library.add(
                context,
                node.statement,
                node.proof_text,
                source_task=record["task_id"],
            )

    # -- internals -----------------------------------------------------------

    def _select_extras(
        self, dag: ProofDAG, node: ProofNode, context: str
    ) -> tuple[list[str], int]:
        """Extra premises for ``node``: similar proved nodes + library hits.

        Two Section 9.2 similarity channels feed this: within-DAG proved
        siblings (``premise_similarity``) and cross-theorem entries retrieved
        from the persistent lemma library (``library_similarity``, Sections
        14-16). Only kernel-PROVED blocks are ever offered, so soundness is
        unaffected; the cost is kernel time, which is why both thresholds
        default to off. Returns the blocks plus how many came from the
        library (counted as reuse hits).
        """
        extras: list[str] = []
        lib_hits = 0
        target = signature_key(node.statement)
        if self.premise_similarity > 0.0 and target is not None:
            scored: list[tuple[float, str, str]] = []
            for other in dag.nodes.values():
                if (
                    other.id == node.id
                    or other.status is not NodeStatus.PROVED
                    or other.id in node.deps
                    or node.id.startswith(other.id + ".")
                    or other.id.startswith(node.id + ".")
                ):
                    continue
                sig = signature_key(other.statement)
                if sig is None:
                    continue
                score = similarity(sig, target)
                if score >= self.premise_similarity:
                    scored.append((score, other.id, other.proof_text))
            scored.sort(reverse=True)
            extras = [text for _score, _id, text in scored[: self.max_extra_premises]]
        if (
            self.library is not None
            and self.library_similarity > 0.0
            and len(extras) < self.max_extra_premises
        ):
            for entry in self.library.candidates(
                context=context,
                statement=node.statement,
                limit=self.max_extra_premises - len(extras),
                threshold=self.library_similarity,
            ):
                extras.append(entry["proof_text"])
                lib_hits += 1
        return extras, lib_hits

    def _sample(self, prompt: str) -> tuple[str, int]:
        """One raw completion plus its token cost, post-processed officially."""
        result = self.engine.infer(prompt)
        return clean_completion(result.text), result.stats.total_tokens

    def _afford(
        self,
        pool: Budget,
        amount: float,
        record: dict[str, Any],
        state: dict[str, Any],
        tag: str,
    ) -> bool:
        if pool.remaining + 1e-9 < amount:
            state["guards"].append(tag)
            return False
        return True

    def _charge(
        self,
        pool: Budget,
        amount: float,
        record: dict[str, Any],
        state: dict[str, Any],
        tag: str,
    ) -> bool:
        """Atomically charge ``amount``; refuse (and log) what can't be paid."""
        if not self._afford(pool, amount, record, state, tag):
            record["guards"] = list(state["guards"])
            return False
        pool.spend(amount)
        record["budget_spent"] = round(self.total_budget - pool.remaining, 3)
        return True

    def _finalize(
        self,
        record: dict[str, Any],
        state: dict[str, Any],
        pool: Budget,
        *,
        unresolved: float,
        size: int,
    ) -> dict[str, Any]:
        sm: ProofStateMachine = state["sm"]
        terms = {
            "cost": round(self.total_budget - pool.remaining, 3),
            "uncertainty": round(unresolved, 4),
            "communication": state["plan_calls"],
            "structure": size,
        }
        record.update(
            {
                "samples": state["samples"],
                "tokens": state["tokens"],
                "plan_calls": state["plan_calls"],
                "merges": state["merges"],
                "irrelevant_dropped": state["irrelevant_dropped"],
                "lifted_children": state["lifted_children"],
                "library_hits": state["library_hits"],
                "premise_offers": state["premise_offers"],
                "skill_reuses": state["skill_reuses"],
                "skill_sources": list(state["skill_sources"]),
                "feedback_uses": state["feedback_uses"],
                "guards": list(state["guards"]),
                "budget_spent": terms["cost"],
                "budget_left": round(pool.remaining, 3),
                # Section 19: E = C + U + R + S with unit weights; the four
                # terms are exposed so E is recomputable under any weights.
                "energy_terms": terms,
                "energy": round(
                    energy(
                        terms["cost"],
                        terms["uncertainty"],
                        terms["communication"],
                        terms["structure"],
                    ),
                    4,
                ),
                "allocator": (
                    self.allocator.report() if self.allocator is not None else None
                ),
                "states": sm.report(),
            }
        )
        return record
