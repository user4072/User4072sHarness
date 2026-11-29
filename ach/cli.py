"""Command-line entry point (``ach`` console script).

Thin dispatcher over the experiment modules so the published package has a
stable interface:

    ach demo            the Section 51 minimal viable experiment (mock engine)
    ach hypotheses      H1-H8 pass/fail suite (Section 42)
    ach prove           FormalMATH proof-DAG proving (v16)
    ach publish         v17 portfolio reallocation + library compounding
"""

from __future__ import annotations

import argparse
import runpy
import sys

MODULES = {
    "demo": "experiments.benchmark_abc",
    "hypotheses": "experiments.research_hypotheses",
    "prove": "experiments.proof_dag",
    "publish": "experiments.budget_reallocation",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ach", description="Adaptive Cognitive Harness"
    )
    parser.add_argument("--version", action="store_true")
    parser.add_argument("command", nargs="?", choices=sorted(MODULES))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    ns = parser.parse_args(argv)
    if ns.version:
        from ach import __version__

        print(f"ach {__version__}")
        return 0
    if ns.command is None:
        parser.print_help()
        return 1
    if not ns.args:
        ns.args = ["--engine", "mock"] if ns.command in ("demo", "hypotheses") else []
    sys.argv = [MODULES[ns.command], *ns.args]
    runpy.run_module(MODULES[ns.command], run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
