"""CLI tests: parsing, summarizing, and the prove flow via the factory seam.

No test touches a live model or the real REPL: the prove flow runs through
monkeypatched ``_default_engines`` / ``_default_verifier`` / ``_load_tasks``
seams with the scripted fakes from test_proof_harness.
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from ach import __version__
from ach.cli import (
    _render_summary,
    build_parser,
    cmd_results,
    main,
)

STMT = "theorem cli_probe (w : Nat) : P w := by"
PLAN = json.dumps({"lemmas": ["theorem aux1 : w = 2 := by\n  simp"]})


# -- parser --------------------------------------------------------------------


def test_version_flag_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert f"ach {__version__}" in capsys.readouterr().out


def test_prove_parser_defaults():
    args = build_parser().parse_args(["prove"])
    assert args.benchmark == "minif2f"
    assert args.engine == "ollama:Goedel-Prover-V2-8B.Q8_0"
    assert args.budget == 24.0
    assert args.max_depth == 1
    # the four repair mechanisms default on
    assert args.strict_children and args.auto_lift
    assert args.relevance_gate and args.compose_note


def test_prove_parser_takes_repair_flag_opt_outs():
    args = build_parser().parse_args(
        ["prove", "--no-auto-lift", "--no-relevance-gate", "--budget", "12.5"]
    )
    assert args.auto_lift is False
    assert args.relevance_gate is False
    assert args.strict_children is True
    assert args.budget == 12.5


def test_prove_rejects_unknown_benchmark():
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["prove", "--benchmark", "gsm8k"])
    assert exc.value.code == 2


def test_bare_invocation_is_a_usage_error():
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args([])
    assert exc.value.code == 2


# -- results -------------------------------------------------------------------


def _checkpoint(tmp_path):
    rows = [
        {
            "theorem_name": "proved_thm",
            "outcomes": {"A": False, "B": False, "C": False, "D": True},
            "samples": 5, "tokens": 1200, "budget_spent": 6.0,
            "structure": "decomposition", "plan_calls": 1,
            "lifted_children": 2, "irrelevant_dropped": 1,
            "dag": {"nodes": [
                {"id": "root", "status": "PROVED", "depth": 0},
                {"id": "root.c1", "status": "PROVED", "depth": 1},
            ]},
        },
        {
            "theorem_name": "failed_thm",
            "outcomes": {"A": False, "B": False, "C": False, "D": False},
            "samples": 8, "tokens": 900, "budget_spent": 8.0,
            "structure": "decomposition", "plan_calls": 2,
            "lifted_children": 0, "irrelevant_dropped": 3,
            "dag": {"nodes": [
                {"id": "root", "status": "FAILED", "depth": 0},
            ]},
        },
        {  # an error row (dag never built) must not break the table
            "theorem_name": "error_thm",
            "outcomes": {"A": False, "B": False, "C": False, "D": False},
            "samples": 0, "tokens": 0, "budget_spent": 0.0,
            "structure": "error", "error": "timeout", "dag": None,
        },
    ]
    path = tmp_path / "cp.json"
    path.write_text(json.dumps({"rows": rows}, indent=1), encoding="utf-8")
    return path, rows


def test_results_summarizes_checkpoint(tmp_path, capsys):
    path, _ = _checkpoint(tmp_path)
    status = cmd_results(SimpleNamespace(checkpoints=[path]))
    out = capsys.readouterr().out
    assert status == 0
    assert "rows 3 proved 1 (33.3%)" in out
    assert "proved_thm" in out and "failed_thm" in out and "error_thm" in out
    assert '"lifted_children": 2' in out  # totals aggregate the telemetry


def test_results_accepts_a_bare_row_list(tmp_path, capsys):
    _, rows = _checkpoint(tmp_path)
    path = tmp_path / "bare.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    status = cmd_results(SimpleNamespace(checkpoints=[path]))
    assert status == 0
    assert "rows 3 proved 1" in capsys.readouterr().out


def test_results_reports_missing_and_unreadable_files(tmp_path, capsys):
    good, _ = _checkpoint(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    status = cmd_results(SimpleNamespace(checkpoints=[good, bad, tmp_path / "nope.json"]))
    out = capsys.readouterr().out
    assert status == 1
    assert "unreadable checkpoint" in out
    assert "missing checkpoint" in out


def test_render_summary_handles_empty_rows(capsys):
    assert _render_summary([], "empty.json") == 0
    assert "rows 0" in capsys.readouterr().out


# -- verify --------------------------------------------------------------------


def test_verify_missing_file_exits_two(tmp_path):
    status = main(["verify", str(tmp_path / "missing.lean")])
    assert status == 2


# -- doctor --------------------------------------------------------------------


def test_doctor_never_raises_on_unreachable_services(capsys):
    status = main(["doctor", "--base-url", "http://127.0.0.1:9"])
    out = capsys.readouterr().out
    assert status == 0
    assert f"ach {__version__}" in out
    assert "✗" in out  # the unreachable Ollama check is reported, not raised


# -- run -----------------------------------------------------------------------


def test_run_maps_legacy_aliases(monkeypatch, capsys):
    calls: list[tuple[str, list[str]]] = []

    import ach.cli as cli

    def fake_run_module(module, run_name):
        calls.append((module, list(sys.argv)))

    monkeypatch.setattr(cli.runpy, "run_module", fake_run_module)
    assert main(["run", "demo", "--engine", "mock"]) == 0
    assert calls == [("experiments.benchmark_abc",
                      ["experiments.benchmark_abc", "--engine", "mock"])]


def test_run_accepts_full_module_names(monkeypatch):
    calls: list[str] = []

    import ach.cli as cli

    monkeypatch.setattr(
        cli.runpy, "run_module", lambda module, run_name: calls.append(module)
    )
    assert main(["run", "experiments.cellular_automaton"]) == 0
    assert calls == ["experiments.cellular_automaton"]


def test_run_rejects_unknown_names(capsys):
    assert main(["run", "no_such_module"]) == 2
    assert "unknown experiment" in capsys.readouterr().out


# -- prove flow (through the factory seams) -------------------------------------


def test_prove_flow_writes_checkpoint_and_summary(tmp_path, monkeypatch, capsys):
    import ach.cli as cli
    from tests.test_proof_harness import RouterEngine, ScriptedVerifier

    class FakeVerifier(ScriptedVerifier):
        def load_context(self, context):
            return 0

        def close(self):
            pass

    engine = RouterEngine(
        [PLAN],
        ["bad", "bad2", "\n  exact GOODMARK", "\n  exact GOODMARK"],
    )
    verifier = FakeVerifier(lambda code: "GOODMARK" in code)
    monkeypatch.setattr(cli, "_default_engines", lambda args: (engine, engine))
    monkeypatch.setattr(cli, "_default_verifier", lambda args: verifier)
    monkeypatch.setattr(cli, "_load_tasks", lambda args: [{
        "task_id": "cli-probe", "theorem_name": "cli_probe",
        "context": "import Mathlib\n\n", "statement": STMT,
        "domain": "test", "source": "test",
    }])

    out_path = tmp_path / "cp.json"
    status = main([
        "prove", "--benchmark", "minif2f", "--output", str(out_path),
        "--k-direct", "2", "--node-samples", "1", "--budget", "6",
    ])
    out = capsys.readouterr().out
    assert status == 0
    assert "PROVED" in out  # the scripted plan + GOODMARK body proves it
    checkpoint = json.loads(out_path.read_text(encoding="utf-8"))
    row = checkpoint["rows"][0]
    assert row["theorem_name"] == "cli_probe"
    assert row["outcomes"]["D"] is True
    assert checkpoint["config"]["relevance_gate"] is True  # defaults recorded


def test_prove_resume_skips_done_rows(tmp_path, monkeypatch, capsys):
    import ach.cli as cli
    from tests.test_proof_harness import RouterEngine, ScriptedVerifier

    class FakeVerifier(ScriptedVerifier):
        def load_context(self, context):
            return 0

        def close(self):
            pass

    engine = RouterEngine(
        [PLAN], ["bad", "\n  exact GOODMARK", "\n  exact GOODMARK"]
    )
    verifier = FakeVerifier(lambda code: "GOODMARK" in code)
    monkeypatch.setattr(cli, "_default_engines", lambda args: (engine, engine))
    monkeypatch.setattr(cli, "_default_verifier", lambda args: verifier)
    monkeypatch.setattr(cli, "_load_tasks", lambda args: [{
        "task_id": "cli-probe", "theorem_name": "cli_probe",
        "context": "", "statement": STMT,
        "domain": "test", "source": "test",
    }])

    out_path = tmp_path / "cp.json"
    common = ["prove", "--output", str(out_path), "--k-direct", "1",
              "--node-samples", "1", "--budget", "4"]
    assert main(common) == 0
    first = json.loads(out_path.read_text(encoding="utf-8"))
    assert main(common) == 0  # resume: the done row is skipped, not re-run
    second = json.loads(out_path.read_text(encoding="utf-8"))
    assert first["rows"] == second["rows"]
    assert "skip cli_probe" in capsys.readouterr().out


def test_prove_rejects_non_ollama_engine():
    with pytest.raises(SystemExit, match="ollama"):
        main(["prove", "--engine", "mock", "--limit", "1"])


def test_prove_rejects_statements_not_ending_in_by(tmp_path):
    stmt = tmp_path / "probe.lean"
    stmt.write_text("theorem half_written : P :=", encoding="utf-8")
    with pytest.raises(SystemExit, match=":= by"):
        main(["prove", "--statement", str(stmt), "--limit", "1"])
