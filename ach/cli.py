"""Command-line entry point (``ach`` console script, ``python -m ach``).

Subcommands:

    ach prove     run ProofHarness over benchmark theorems (or one custom file)
    ach verify    kernel-check a Lean file against the local REPL (no model)
    ach doctor    environment checks: REPL, lake, Ollama, caches, checkpoints
    ach results   tabular summary of a proving checkpoint JSON
    ach run       legacy experiment dispatch (repo checkout required)

``prove`` builds its engines the way ``experiments/depth2.py`` does — the
inference registry forces ``response_format="json"``, which is wrong for a
raw code-completion prover — and writes the same record schema as that
driver, so its checkpoints are interchangeable with ``ach results``.
"""

from __future__ import annotations

import argparse
import json
import runpy
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ach import __version__
from ach.io_utils import atomic_write

BENCHMARKS = ("minif2f", "formalmath")
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
GOEDEL = "Goedel-Prover-V2-8B.Q8_0"

#: Legacy experiment aliases for ``ach run`` (repo checkout required: the
#: experiments package is not part of the installed wheel).
LEGACY_MODULES = {
    "demo": "experiments.benchmark_abc",
    "hypotheses": "experiments.research_hypotheses",
    "dag": "experiments.proof_dag",
    "reallocation": "experiments.budget_reallocation",
}


# ---------------------------------------------------------------------------
# parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ach",
        description="A model-agnostic runtime for automated reasoning and agent benchmarks.",
    )
    parser.add_argument("--version", action="version", version=f"ach {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    prove = sub.add_parser(
        "prove",
        help="prove benchmark theorems through the proof DAG harness",
        description="Run ProofHarness over minif2f/formalmath theorems (or one "
        "custom --statement file). Requires a repo checkout (benchmarks live in "
        "experiments/) and a local Ollama server for the prover model.",
    )
    _add_prove_args(prove)
    prove.set_defaults(func=cmd_prove)

    verify = sub.add_parser(
        "verify",
        help="kernel-check a Lean file with the local REPL (no model)",
    )
    verify.add_argument("file", type=Path, help="Lean file whose content is checked")
    verify.add_argument(
        "--context", default="",
        help="import preamble checked before the file (e.g. 'import Mathlib')",
    )
    verify.add_argument(
        "--strict", action="store_true",
        help="check under 'set_option autoImplicit false in' (no free names)",
    )
    verify.set_defaults(func=cmd_verify)

    doctor = sub.add_parser(
        "doctor", help="check the local proving environment (read-only)"
    )
    doctor.add_argument("--base-url", default=DEFAULT_OLLAMA_URL, help="Ollama URL")
    doctor.set_defaults(func=cmd_doctor)

    results = sub.add_parser(
        "results", help="summarize a proving checkpoint JSON"
    )
    results.add_argument("checkpoints", nargs="+", type=Path)
    results.set_defaults(func=cmd_results)

    run = sub.add_parser(
        "run", help="run a legacy experiment module (repo checkout required)"
    )
    run.add_argument(
        "name", help=f"alias {sorted(LEGACY_MODULES)} or a full experiments.<name> module"
    )
    run.add_argument("args", nargs=argparse.REMAINDER)
    run.set_defaults(func=cmd_run)

    return parser


def _add_prove_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--benchmark", choices=BENCHMARKS, default="minif2f",
        help="task source (default: minif2f)",
    )
    parser.add_argument(
        "--engine", default=f"ollama:{GOEDEL}",
        help="prover engine spec; only 'ollama:<model>' is supported "
        "(default: ollama:%s)" % GOEDEL,
    )
    parser.add_argument("--base-url", default=None, help="Ollama URL override")
    parser.add_argument("--limit", type=int, default=0, help="stop after N theorems")
    parser.add_argument(
        "--only", nargs="*", default=None, metavar="NAME",
        help="restrict to these theorem names",
    )
    parser.add_argument(
        "--domain-contains", default=None,
        help="keep only tasks whose domain contains this string",
    )
    parser.add_argument(
        "--statement", type=Path, default=None,
        help="prove one custom theorem from a .lean file instead of the "
        "benchmark (a trailing 'sorry' is stripped); use --context for its "
        "import preamble",
    )
    parser.add_argument(
        "--context", default="import Mathlib\n\n",
        help="import preamble for --statement (ignored for benchmark tasks)",
    )
    parser.add_argument(
        "--output", default=None,
        help="checkpoint path (default: results/cli_<benchmark>.json)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="re-run rows already present in the checkpoint",
    )
    budget = parser.add_argument_group("budget knobs (depth2-proven defaults)")
    budget.add_argument("--budget", type=float, default=24.0)
    budget.add_argument("--k-direct", type=int, default=8)
    budget.add_argument("--node-samples", type=int, default=4)
    budget.add_argument("--max-width", type=int, default=4)
    budget.add_argument("--max-depth", type=int, default=1)
    budget.add_argument("--planner-tries", type=int, default=3)
    budget.add_argument("--num-predict", type=int, default=4096)
    budget.add_argument("--num-ctx", type=int, default=16384)
    budget.add_argument("--timeout", type=float, default=600.0)
    budget.add_argument("--planner-timeout", type=float, default=360.0)
    budget.add_argument("--check-timeout", type=float, default=300.0)
    repairs = parser.add_argument_group(
        "composition-repair mechanisms (see docs/composition_fixes.md)"
    )
    for flag, text in (
        ("strict-children", "check depth>=1 declarations under autoImplicit false"),
        ("auto-lift", "mechanically lift a strict-failed child over the parent's binders"),
        ("relevance-gate", "drop proposals sharing no goal-conclusion symbol"),
        ("compose-note", "tell the completer the proved lemmas are available"),
    ):
        repairs.add_argument(
            f"--{flag}", action=argparse.BooleanOptionalAction, default=True,
            help=text,
        )


# ---------------------------------------------------------------------------
# prove


def _default_engines(args: argparse.Namespace) -> tuple[Any, Any]:
    """(sampler, planner) built the depth2 way for one Ollama model."""
    from ach.inference.dpsk import DpskProverEngine
    from ach.inference.llm import OllamaEngine

    spec = args.engine
    if not spec.startswith("ollama:"):
        raise SystemExit(
            f"unsupported engine spec {spec!r}: prove needs 'ollama:<model>' "
            "(a raw code-completion prover; the mock cannot prove)"
        )
    model = spec.removeprefix("ollama:")
    base = args.base_url or DEFAULT_OLLAMA_URL
    engine = DpskProverEngine(
        model, base, timeout=args.timeout,
        num_predict=args.num_predict, num_ctx=args.num_ctx,
        keep_alive="60m", connection_retries=3,
    )
    planner = OllamaEngine(
        model=model, base_url=base, response_format=None,
        num_predict=args.num_predict, timeout=args.planner_timeout,
        extra_payload={"template": "{{ .Prompt }}", "keep_alive": "60m"},
        temperature=1.0, top_p=0.95, stop=None,  # parser drops sorry bodies; stopping at 'sorry' truncated degenerate draws to nothing
        connection_retries=3,
    )
    return engine, planner


def _default_verifier(args: argparse.Namespace) -> Any:
    from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths

    repl_dir, env_dir = default_repl_paths()
    return LeanReplVerifier(
        repl_dir, env_dir,
        check_timeout=args.check_timeout, startup_timeout=600,
    )


def _load_tasks(args: argparse.Namespace) -> list[dict[str, str]]:
    """Selected tasks as plain dicts (context/statement/theorem_name/...)."""
    if args.statement is not None:
        text = args.statement.read_text(encoding="utf-8").rstrip()
        if text.endswith("sorry"):
            text = text[: -len("sorry")].rstrip()  # the official cache form
        return [{
            "task_id": f"cli-{args.statement.stem}",
            "theorem_name": args.statement.stem,
            "context": args.context,
            "statement": text,
            "domain": "custom",
            "source": "custom",
        }]
    if args.benchmark == "minif2f":
        from experiments.benchmarks.minif2f import load_minif2f

        tasks = load_minif2f(limit=None)
        rows = [{
            "task_id": t.task_id, "theorem_name": t.theorem_name,
            "context": t.context, "statement": t.statement,
            "domain": t.category, "source": t.category,
        } for t in tasks]
    else:
        from experiments.benchmarks.formalmath import load_formalmath

        tasks = load_formalmath(limit=None)
        rows = [{
            "task_id": t.task_id, "theorem_name": t.theorem_name,
            "context": t.context, "statement": t.statement,
            "domain": t.domain, "source": t.source,
        } for t in tasks]
    if args.domain_contains:
        rows = [r for r in rows if args.domain_contains in (r["domain"] or "")]
    if args.only:
        wanted = set(args.only)
        rows = [r for r in rows if r["theorem_name"] in wanted]
    if args.limit > 0:
        rows = rows[: args.limit]
    return rows


def _validate_engine_spec(args: argparse.Namespace) -> str:
    """The prover model name; prove needs a raw Ollama completion engine."""
    spec = args.engine
    if not spec.startswith("ollama:"):
        raise SystemExit(
            f"unsupported engine spec {spec!r}: prove needs 'ollama:<model>' "
            "(a raw code-completion prover; the mock cannot prove)"
        )
    return spec.removeprefix("ollama:")


def cmd_prove(args: argparse.Namespace) -> int:
    _validate_engine_spec(args)  # fail fast, before any benchmark download
    out_path = Path(args.output or f"results/cli_{args.benchmark}.json")
    tasks = _load_tasks(args)
    if not tasks:
        print("no tasks selected")
        return 1
    bad = [
        t["theorem_name"] for t in tasks
        if not t["statement"].rstrip().endswith(":= by")
    ]
    if bad:
        raise SystemExit(
            "statements must end at ':= by' (the harness appends the proof "
            f"body); offending tasks: {bad[:5]}"
        )

    data: dict[str, Any] = {"config": {
        "benchmark": args.benchmark, "engine": args.engine,
        "budget": args.budget, "k_direct": args.k_direct,
        "node_samples": args.node_samples, "max_width": args.max_width,
        "max_depth": args.max_depth, "planner_tries": args.planner_tries,
        "strict_children": args.strict_children, "auto_lift": args.auto_lift,
        "relevance_gate": args.relevance_gate, "compose_note": args.compose_note,
        "library": "off",
    }, "rows": []}
    if out_path.exists() and not args.force:
        data = json.loads(out_path.read_text(encoding="utf-8"))
        data.setdefault("config", {})
    done = {r["theorem_name"]: r for r in data["rows"]}

    engine, planner = _default_engines(args)
    from ach.proving.decomposer import LemmaProposer
    from ach.proving.harness import ProofHarness

    print(
        f"{len(tasks)} tasks | {args.benchmark} | {args.engine} | budget "
        f"{args.budget} | depth {args.max_depth} | checkpoint {out_path}"
    )
    by_context: dict[str, list[dict[str, str]]] = {}
    for task in tasks:
        by_context.setdefault(task["context"], []).append(task)

    verifier = _default_verifier(args)
    try:
        for context, group in by_context.items():
            try:
                verifier.load_context(context)
            except (RuntimeError, OSError) as exc:
                print(f"  context load failed ({exc!r}); group skipped")
                continue
            for task in group:
                name = task["theorem_name"]
                row = done.get(name)
                if row is not None and not row.get("error") and not args.force:
                    print(f"skip {name}")
                    continue
                started = time.time()
                harness = ProofHarness(
                    engine, verifier,
                    total_budget=args.budget,
                    k_direct=args.k_direct,
                    node_samples=args.node_samples,
                    max_width=args.max_width,
                    max_depth=args.max_depth,
                    library=None,
                    proposer=LemmaProposer(
                        planner, max_width=args.max_width,
                        tries=args.planner_tries, catch_draw_errors=True,
                    ),
                    error_feedback=True,
                    strict_children=args.strict_children,
                    auto_lift=args.auto_lift,
                    relevance_gate=args.relevance_gate,
                    compose_note=args.compose_note,
                )
                try:
                    record = harness.solve(
                        context=context,
                        statement=task["statement"],
                        task_id=task["task_id"],
                        theorem_name=name,
                        domain=task["domain"],
                        source=task["source"],
                    )
                except Exception as exc:  # keep the checkpoint alive
                    record = {
                        "task_id": task["task_id"], "theorem_name": name,
                        "outcomes": {"A": False, "B": False, "C": False, "D": False},
                        "samples": 0, "tokens": 0, "dag": None,
                        "structure": "error", "error": repr(exc)[:300],
                    }
                record["seconds"] = round(time.time() - started, 1)
                done[name] = record
                data["rows"] = list(done.values())
                atomic_write(
                    out_path, json.dumps(data, ensure_ascii=False, indent=1),
                )
                verdict = "PROVED" if record["outcomes"]["D"] else "failed"
                print(
                    f"  {name}: {verdict} samples={record['samples']} "
                    f"budget={record.get('budget_spent')} "
                    f"({record['seconds']}s)"
                )
    finally:
        verifier.close()
    rows = data["rows"]
    return _render_summary(rows, str(out_path))


# ---------------------------------------------------------------------------
# results


def _read_checkpoint_rows(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        rows = data.get("rows", [])
    else:
        rows = data
    return [r for r in rows if isinstance(r, dict)]


def _render_summary(rows: list[dict[str, Any]], label: str) -> int:
    proved = [r for r in rows if (r.get("outcomes") or {}).get("D")]
    totals = {
        "samples": sum(int(r.get("samples") or 0) for r in rows),
        "tokens": sum(int(r.get("tokens") or 0) for r in rows),
        "budget": round(sum(float(r.get("budget_spent") or 0.0) for r in rows), 1),
        "plan_calls": sum(int(r.get("plan_calls") or 0) for r in rows),
        "lifted_children": sum(int(r.get("lifted_children") or 0) for r in rows),
        "irrelevant_dropped": sum(int(r.get("irrelevant_dropped") or 0) for r in rows),
    }
    if rows:
        print(
            f"\n{label}: rows {len(rows)} proved {len(proved)} "
            f"({100 * len(proved) / len(rows):.1f}%)"
        )
    else:
        print(f"\n{label}: rows 0")
    print(f"  totals: {json.dumps(totals)}")
    print(
        f"  {'theorem':<40} {'D':<6} {'samples':>7} {'tokens':>9} "
        f"{'budget':>7} {'structure':<14} {'nodes':>5} {'lift':>4}"
    )
    for r in rows:
        nodes = (r.get("dag") or {}).get("nodes", [])
        print(
            f"  {(r.get('theorem_name') or '?'):<40} "
            f"{'YES' if (r.get('outcomes') or {}).get('D') else 'no':<6} "
            f"{int(r.get('samples') or 0):>7} "
            f"{int(r.get('tokens') or 0):>9} "
            f"{float(r.get('budget_spent') or 0.0):>7.1f} "
            f"{(r.get('structure') or '?'):<14} "
            f"{len(nodes):>5} "
            f"{int(r.get('lifted_children') or 0):>4}"
        )
    return 0


def cmd_results(args: argparse.Namespace) -> int:
    status = 0
    for path in args.checkpoints:
        if not path.exists():
            print(f"missing checkpoint: {path}")
            status = 1
            continue
        try:
            rows = _read_checkpoint_rows(path)
        except json.JSONDecodeError as exc:
            print(f"unreadable checkpoint {path}: {exc!r}")
            status = 1
            continue
        _render_summary(rows, str(path))
    return status


# ---------------------------------------------------------------------------
# verify


def cmd_verify(args: argparse.Namespace) -> int:
    from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
    from ach.proving.binders import AUTO_IMPLICIT_OFF

    if not args.file.exists():
        print(f"missing file: {args.file}")
        return 2
    code = args.file.read_text(encoding="utf-8").rstrip()
    if args.strict:
        code = f"{AUTO_IMPLICIT_OFF}\n{code}"
    repl_dir, env_dir = default_repl_paths()
    with LeanReplVerifier(
        repl_dir, env_dir, check_timeout=300, startup_timeout=600
    ) as verifier:
        if args.context:
            verifier.load_context(args.context)
        result = verifier.check(code)
    print(f"verified: {result.verified}")
    for error in (result.errors or [])[:3]:
        print(f"  error: {' '.join(error.split())[:200]}")
    if result.sorries:
        print(f"sorries: {result.sorries}")
    return 0 if result.verified else 1


# ---------------------------------------------------------------------------
# doctor


def _check(label: str, ok: bool, detail: str = "") -> bool:
    mark = "✓" if ok else "✗"
    line = f"  {mark} {label}"
    if detail:
        line += f" — {detail}"
    print(line)
    return ok


def cmd_doctor(args: argparse.Namespace) -> int:
    from ach.inference.lean_repl import _default_lake, default_repl_paths

    print(f"ach {__version__} (python {sys.version.split()[0]})")

    repl_dir, env_dir = default_repl_paths()
    bin_name = "repl.exe" if sys.platform == "win32" else "repl"
    repl_bin = Path(repl_dir) / ".lake" / "build" / "bin" / bin_name
    _check(
        "Lean REPL binary",
        repl_bin.exists(),
        str(repl_bin) if repl_bin.exists()
        else f"missing; build it with 'lake build' in {repl_dir}",
    )
    _check("lake", bool(_default_lake()), str(_default_lake()))
    _check("Mathlib env dir", Path(env_dir).exists(), str(env_dir))

    try:
        with urllib.request.urlopen(f"{args.base_url}/api/tags", timeout=3) as resp:
            models = [
                m.get("name", "") for m in json.loads(resp.read()).get("models", [])
            ]
        _check("Ollama server", True, f"{len(models)} models at {args.base_url}")
        loaded = any(m.split(":")[0] == GOEDEL for m in models)
        _check(
            f"prover model '{GOEDEL}'",
            loaded,
            "loaded" if loaded else "not pulled (ollama pull " + GOEDEL + ")",
        )
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        _check("Ollama server", False, f"unreachable at {args.base_url}")

    root = Path(__file__).resolve().parents[1]
    for benchmark, cache in (
        ("minif2f", root / "data" / "minif2f_test.jsonl"),
        ("formalmath", root / "data" / "FormalMATH_lite.json"),
    ):
        _check(
            f"{benchmark} cache",
            cache.exists(),
            str(cache) if cache.exists()
            else "not downloaded yet (first run downloads)",
        )
    results_dir = root / "results"
    checkpoints = sorted(results_dir.glob("*.json")) if results_dir.exists() else []
    _check(
        "local checkpoints",
        bool(checkpoints),
        f"{len(checkpoints)} json files in results/ (gitignored)",
    )
    return 0


# ---------------------------------------------------------------------------
# legacy run


def cmd_run(args: argparse.Namespace) -> int:
    module = LEGACY_MODULES.get(args.name)
    if module is None:
        module = args.name if "." in args.name else None
    if module is None:
        print(
            f"unknown experiment {args.name!r}; aliases: {sorted(LEGACY_MODULES)} "
            "or experiments.<name>"
        )
        return 2
    # Let SystemExit from the module propagate: the console script wrapper
    # (sys.exit(main())) turns it into the process exit code.
    sys.argv = [module, *args.args]
    runpy.run_module(module, run_name="__main__")
    return 0


# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
