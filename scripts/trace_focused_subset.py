"""Static import-tracer for the focused proving repo subset.

Walks the traced files, parses their `import x.y` / `from x.y import ...`
statements, resolves which refer to project-internal packages, and reports
any internal module that is referenced but missing from the traced subset.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# The traced proving-focused subset (handoff). Everything else in ach/
# (cognition, multi_agent, skills, learning, cellular...) is out of scope.
FILES = [
    # ach package
    "ach/__init__.py",
    "ach/proving/__init__.py",
    "ach/proving/harness.py",
    "ach/proving/dag.py",
    "ach/proving/decomposer.py",
    "ach/proving/library.py",
    "ach/proving/states.py",
    "ach/proving/syntax.py",
    "ach/inference/__init__.py",
    "ach/inference/base.py",
    "ach/inference/llm.py",
    "ach/inference/dpsk.py",
    "ach/inference/lean_repl.py",
    "ach/inference/mock.py",
    "ach/core/__init__.py",
    "ach/core/energy.py",
    "ach/core/types.py",
    "ach/memory/__init__.py",
    "ach/memory/memory.py",
    "ach/memory/retrieval.py",
    "ach/scheduling/__init__.py",
    "ach/scheduling/resource_manager.py",
    "ach/topology/__init__.py",
    "ach/topology/similarity.py",
    # experiments
    "experiments/benchmarks/__init__.py",
    "experiments/benchmarks/formalmath.py",
    "experiments/benchmarks/minif2f.py",
    "experiments/formalmath_adaptive.py",
    "experiments/proof_dag.py",
    "experiments/budget_reallocation.py",
    "experiments/minif2f_protocol.py",
    "experiments/formalmath_allocation.py",
    # tests
    "tests/test_proof_harness.py",
    "tests/test_proving_states.py",
    "tests/test_proving_syntax.py",
    "tests/test_lemma_library.py",
    "tests/test_decomposer.py",
    "tests/test_lean_repl.py",
    "tests/test_budget_reallocation.py",
    "tests/test_minif2f_dpsk.py",
    "tests/test_formalmath_allocation.py",
    "tests/test_benchmark_formalmath.py",
    "tests/test_splice_proving_paper.py",
    # scripts (proving-related only)
    "scripts/audit_proving_results.py",
    "scripts/splice_proving_paper.py",
    "scripts/run_formalmath_full.py",
    "scripts/run_minif2f_pilot.sh",
    "scripts/run_v18_pilot_detached.ps1",
    # top level
    "pyproject.toml",
    "LICENSE",
    "README.md",
    "paper/proving_paper_draft.md",
]


def internal_imports(path: Path) -> set[str]:
    """Return dotted module names imported by `path` that exist in-repo."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                found.add(node.module)
            elif node.level >= 1:
                # relative: resolve against the importing package
                pkg = path.parent
                for _ in range(node.level - 1):
                    pkg = pkg.parent
                base = ".".join(pkg.relative_to(REPO).parts)
                if node.module:
                    found.add(f"{base}.{node.module}" if base else node.module)
                else:
                    found.add(base)
    return {
        name for name in found
        if (REPO / Path(*name.split("."))).with_suffix(".py").exists()
        or (REPO / Path(*name.split(".")) / "__init__.py").exists()
    }


def main() -> int:
    missing: dict[str, set[str]] = {}
    external: set[str] = set()
    for rel in FILES:
        if not rel.endswith(".py"):
            continue
        path = REPO / rel
        if not path.exists():
            print(f"MISSING FILE: {rel}")
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = internal_imports(path)
        traced = {f for f in FILES if f.endswith(".py")}
        for name in sorted(imported):
            candidates = [
                name.replace(".", "/") + ".py",
                name.replace(".", "/") + "/__init__.py",
            ]
            if not any(c in traced for c in candidates):
                missing.setdefault(rel, set()).add(name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                external.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                external.add(node.module.split(".")[0])
    internal_roots = {f.split("/")[0] for f in FILES} | {"ach", "experiments"}
    print("external top-level imports across subset:",
          ", ".join(sorted(
              m for m in external
              if m not in internal_roots and m not in
              ("__future__",)
          )))
    if missing:
        print("INTERNAL IMPORTS NOT IN TRACED SUBSET:")
        for rel in sorted(missing):
            print(f"  {rel}:")
            for name in sorted(missing[rel]):
                print(f"    - {name}")
        return 1
    print(f"subset is import-closed: {len(FILES)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
