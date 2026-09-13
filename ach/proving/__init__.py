"""Theorem proving as a multi-state proof DAG (branch: theorem-proving).

A formal problem is decomposed into auxiliary lemmas; each lemma is a node
that must be independently accepted by the Lean kernel; proved children are
composed under their parent and the parent is verified against them. This
realizes the spec's decomposition/composition machinery (Adaptive_Cognitive_Harness.md
Sections 7, 21, 32, 33) in the one domain where every structural decision has
a ground-truth verifier: the kernel.
"""

from ach.proving.allocator import Decision, EnergyAllocator
from ach.proving.dag import NodeStatus, ProofDAG, ProofNode
from ach.proving.decomposer import LemmaProposer, parse_lemma_plan, parse_lemma_reply
from ach.proving.harness import ProofHarness
from ach.proving.library import LemmaLibrary
from ach.proving.states import (
    ProofState,
    ProofStateMachine,
    ProofTransition,
)
from ach.proving.syntax import (
    declaration_name,
    is_complete_declaration,
    join_declarations,
    rename_declaration,
    signature_key,
    strip_code_fences,
)

__all__ = [
    "Decision",
    "EnergyAllocator",
    "LemmaLibrary",
    "LemmaProposer",
    "NodeStatus",
    "ProofDAG",
    "ProofHarness",
    "ProofNode",
    "ProofState",
    "ProofStateMachine",
    "ProofTransition",
    "declaration_name",
    "is_complete_declaration",
    "join_declarations",
    "parse_lemma_plan",
    "parse_lemma_reply",
    "rename_declaration",
    "signature_key",
    "strip_code_fences",
]
