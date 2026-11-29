"""Tests for the Lean4 REPL verifier.

The protocol tests run against a fake REPL (a small Python script speaking
the same line-oriented JSON protocol), so they need no Lean installation.
One integration test runs the real REPL binary when it has been built.
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
from pathlib import Path

import pytest

from ach.inference.lean_repl import LeanReplVerifier, VerifyResult

FAKE_REPL = textwrap.dedent(
    """
    import json, os, sys, time

    log = os.environ.get("FAKE_REPL_LOG")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        cmd = obj.get("cmd", "")
        if log:
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(obj) + "\\n")
        if "HANG" in cmd:
            time.sleep(30)
            continue
        if "DIE" in cmd:
            sys.exit(1)
        if "BAD" in cmd:
            resp = {"messages": [
                {"severity": "error", "data": "tactic failed",
                 "pos": {"line": 1, "column": 1}}], "env": 0}
        elif "SORRY" in cmd:
            resp = {"sorries": [{"proofState": 0, "goal": "g"}],
                    "messages": [{"severity": "warning",
                                  "data": "declaration uses 'sorry'"}],
                    "env": 0}
        elif "WARN" in cmd:
            resp = {"messages": [{"severity": "warning",
                                  "data": "just a warning"}], "env": 0}
        elif "CONTEXT" in cmd:
            resp = {"env": 0}
        else:
            resp = {"env": 0}
        sys.stdout.write(json.dumps(resp, indent=1) + "\\n\\n")
        sys.stdout.flush()
    """
)


class FakeReplVerifier(LeanReplVerifier):
    """Verifier that spawns the fake REPL script instead of Lean."""

    def __init__(self, repl_dir: Path, script: Path, **kwargs):
        super().__init__(repl_dir=str(repl_dir), env_dir=str(repl_dir), **kwargs)
        self._script = script

    def _command(self) -> list[str]:
        return [sys.executable, str(self._script)]


@pytest.fixture()
def fake(tmp_path):
    script = tmp_path / "fake_repl.py"
    script.write_text(FAKE_REPL, encoding="utf-8")
    log = tmp_path / "repl_log.jsonl"
    os.environ["FAKE_REPL_LOG"] = str(log)
    # Satisfy the repl_bin existence check.
    bin_dir = tmp_path / ".lake" / "build" / "bin"
    bin_dir.mkdir(parents=True)
    bin_name = "repl.exe" if os.name == "nt" else "repl"
    (bin_dir / bin_name).write_text("stub")
    # Generous timeout: cold process spawns can take >2s under Windows
    # antimalware scans; these tests verify protocol behavior, not speed.
    verifier = FakeReplVerifier(tmp_path, script, check_timeout=10.0)
    yield verifier, log
    verifier.close()
    os.environ.pop("FAKE_REPL_LOG", None)


def _sent(log: Path) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def test_verified_clean_response(fake):
    verifier, _ = fake
    verifier.start()
    result = verifier.check("theorem t : 1 = 1 := by GOOD")
    assert result.verified
    assert result.errors == []
    assert result.sorries == 0
    assert not result.timed_out


def test_error_severity_rejects(fake):
    verifier, _ = fake
    verifier.start()
    result = verifier.check("BAD proof")
    assert not result.verified
    assert result.errors == ["tactic failed"]


def test_sorries_reject(fake):
    verifier, _ = fake
    verifier.start()
    result = verifier.check("SORRY proof")
    assert not result.verified
    assert result.sorries == 1
    # The 'sorry' warning alone would not reject; the sorries key does.
    assert result.warnings == ["declaration uses 'sorry'"]


def test_warning_alone_passes(fake):
    verifier, _ = fake
    verifier.start()
    result = verifier.check("WARN proof")
    assert result.verified
    assert result.warnings == ["just a warning"]


def test_context_loaded_and_referenced(fake):
    verifier, log = fake
    verifier.load_context("CONTEXT import Mathlib")
    result = verifier.check("GOOD proof")
    assert result.verified
    commands = _sent(log)
    assert commands[0]["cmd"] == "CONTEXT import Mathlib"
    # Checks against a loaded context must reference its env id.
    assert commands[1] == {"cmd": "GOOD proof", "env": 0}


def test_empty_context_sends_no_env(fake):
    verifier, log = fake
    verifier.load_context("")
    verifier.check("GOOD proof")
    commands = _sent(log)
    assert commands == [{"cmd": "GOOD proof"}]


def test_timeout_restarts_and_reloads_context(fake):
    verifier, log = fake
    verifier.load_context("CONTEXT import Mathlib")
    result = verifier.check("HANG proof")
    assert not result.verified
    assert result.timed_out
    assert result.restarted
    # The fresh session reloaded the context, then the next check works.
    result2 = verifier.check("GOOD proof")
    assert result2.verified
    commands = [c["cmd"] for c in _sent(log)]
    assert commands.count("CONTEXT import Mathlib") == 2


def test_dead_session_restarts(fake):
    verifier, _ = fake
    verifier.start()
    first = verifier.check("DIE")  # kills the fake
    assert not first.verified
    assert first.restarted
    result = verifier.check("GOOD proof")
    assert result.verified
    assert not result.restarted


def test_context_load_error_raises(fake):
    verifier, _ = fake
    with pytest.raises(RuntimeError, match="context failed"):
        verifier.load_context("BAD CONTEXT")


def test_missing_binary_raises(tmp_path):
    verifier = LeanReplVerifier(repl_dir=str(tmp_path))
    with pytest.raises(FileNotFoundError):
        verifier.start()


def test_classify_direct():
    ok = LeanReplVerifier._classify({"env": 0}, restarted=False)
    assert ok.verified
    err = LeanReplVerifier._classify(
        {"messages": [{"severity": "error", "data": "x"}]}, restarted=False
    )
    assert not err.verified and err.errors == ["x"]
    sry = LeanReplVerifier._classify(
        {"sorries": [{}, {}], "messages": []}, restarted=False
    )
    assert not sry.verified and sry.sorries == 2


def test_verify_result_defaults():
    result = VerifyResult(verified=True)
    assert result.errors == []
    assert result.sorries == 0
    assert result.timed_out is False
    assert result.restarted is False


# -- real REPL integration (skipped unless the binary has been built) ------


def _real_repl_available() -> bool:
    root = Path(__file__).resolve().parents[1]
    bin_name = "repl.exe" if os.name == "nt" else "repl"
    return (root / "lean_env" / "repl" / ".lake" / "build" / "bin" / bin_name).exists()


@pytest.mark.skipif(not _real_repl_available(), reason="REPL not built")
def test_real_repl_core_lean():
    """End-to-end check against the real REPL (core Lean, no Mathlib)."""
    root = Path(__file__).resolve().parents[1]
    repl_dir = root / "lean_env" / "repl"
    with LeanReplVerifier(str(repl_dir), check_timeout=120.0) as verifier:
        verifier.load_context("")
        good = verifier.check("theorem ach_smoke : 1 + 1 = 2 := by decide")
        assert good.verified
        bad = verifier.check("theorem ach_smoke_bad : 1 + 1 = 3 := by decide")
        assert not bad.verified
        assert bad.errors
        sorry = verifier.check("theorem ach_smoke_sorry : 1 + 1 = 2 := by sorry")
        assert not sorry.verified
        assert sorry.sorries == 1
