"""Lean4 REPL verifier: a perfect, zero-hallucination critic for proofs.

Wraps the ``leanprover-community/repl`` binary (the same one the official
FormalMATH-Bench pipeline uses) in a long-lived subprocess. A session loads
an import context once (``import Mathlib`` + opens), then each candidate
proof is checked against that environment with a single JSON command.

Verification semantics mirror the official ``verify_answers.py``:

* any message with severity ``error``            -> rejected
* a ``sorries`` key in the response              -> rejected (incomplete)
* anything else (warnings are fine)              -> accepted

The REPL protocol is line-oriented: one JSON object per command in, one
pretty-printed JSON object terminated by a blank line out. Timeouts kill
the session (a stuck Lean check cannot be interrupted in-process) and the
next check transparently restarts and reloads the context.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class VerifyResult:
    """Outcome of checking one candidate proof."""

    verified: bool
    errors: list[str] = field(default_factory=list)
    sorries: int = 0
    warnings: list[str] = field(default_factory=list)
    timed_out: bool = False
    #: True when the session died (crash/timeout) and was restarted.
    restarted: bool = False
    raw: dict[str, Any] | None = None


def _default_lake() -> str:
    """Locate the elan ``lake`` shim (works without an activated env)."""
    exe = "lake.exe" if os.name == "nt" else "lake"
    candidate = Path.home() / ".elan" / "bin" / exe
    if candidate.exists():
        return str(candidate)
    return "lake"


class LeanReplVerifier:
    """Long-lived Lean4 REPL session for verifying candidate proofs."""

    def __init__(
        self,
        repl_dir: str,
        env_dir: str | None = None,
        *,
        lake: str | None = None,
        startup_timeout: float = 900.0,
        check_timeout: float = 300.0,
    ):
        self.repl_dir = Path(repl_dir)
        # cwd for the REPL: a Lean project where the needed imports resolve
        # (e.g. <repl>/test/Mathlib for `import Mathlib`). Defaults to the
        # REPL project itself (core Lean only).
        self.env_dir = Path(env_dir) if env_dir else self.repl_dir
        self.lake = lake or _default_lake()
        self.startup_timeout = startup_timeout
        self.check_timeout = check_timeout
        bin_name = "repl.exe" if os.name == "nt" else "repl"
        self.repl_bin = self.repl_dir / ".lake" / "build" / "bin" / bin_name
        self._proc: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr_tail: list[str] = []
        self._context: str | None = None
        self._env_id = 0

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        """Spawn the REPL subprocess (does not load any context yet)."""
        if not self.repl_bin.exists():
            raise FileNotFoundError(
                f"REPL binary not found at {self.repl_bin}; build it with "
                f"`lake build` in {self.repl_dir}"
            )
        self._lines = queue.Queue()
        self._stderr_tail = []
        self._proc = subprocess.Popen(
            self._command(),
            cwd=str(self.env_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        # Bind the queues at spawn time: a killed session's pump thread must
        # not be able to write into its replacement's queue.
        lines, stderr_tail = self._lines, self._stderr_tail
        threading.Thread(
            target=self._pump_stdout, args=(self._proc, lines), daemon=True
        ).start()
        threading.Thread(
            target=self._pump_stderr, args=(self._proc, stderr_tail), daemon=True
        ).start()

    def _pump_stdout(
        self, proc: subprocess.Popen[str], lines: queue.Queue[str | None]
    ) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)  # EOF sentinel

    def _pump_stderr(
        self, proc: subprocess.Popen[str], stderr_tail: list[str]
    ) -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_tail.append(line.rstrip())
            if len(stderr_tail) > 50:
                stderr_tail.pop(0)

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=10)
            except Exception:
                pass
            self._proc = None

    def __enter__(self) -> LeanReplVerifier:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- protocol ----------------------------------------------------------

    def _command(self) -> list[str]:
        """The command line that spawns the REPL (overridable in tests)."""
        return [self.lake, "env", str(self.repl_bin)]

    def _alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _send(self, obj: dict[str, Any], timeout: float = 120.0) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        # The REPL reads each command with getLines: lines are accumulated
        # until a *blank* line (or EOF), so every command needs the extra
        # newline terminator or it sits in the input buffer forever.
        payload = json.dumps(obj, ensure_ascii=False) + "\n\n"
        # A context or declaration can be larger than the pipe buffer.  If
        # the REPL dies between the spawn and the write, ``write`` blocks
        # forever on a full pipe, and no read timeout can rescue the caller.
        # Write from a helper thread so a wedged pipe surfaces as OSError and
        # the caller can restart the session.
        failure: list[BaseException] = []

        def writer() -> None:
            try:
                assert self._proc is not None and self._proc.stdin is not None
                self._proc.stdin.write(payload)
                self._proc.stdin.flush()
            except BaseException as exc:  # noqa: BLE001 - reported to caller
                failure.append(exc)

        thread = threading.Thread(target=writer, daemon=True)
        thread.start()
        thread.join(timeout)
        if thread.is_alive():
            raise OSError(f"REPL stdin blocked for more than {timeout}s")
        if failure:
            raise OSError(f"REPL stdin closed: {failure[0]!r}")

    def _read_response(self, timeout: float) -> dict[str, Any] | None:
        """Read one JSON response (terminated by a blank line).

        Returns None on timeout or EOF.
        """
        deadline = time.monotonic() + timeout
        buffer: list[str] = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty:
                return None
            if line is None:  # EOF: the REPL died
                return None
            if line.strip() == "":
                if buffer:
                    try:
                        return json.loads("".join(buffer))
                    except ValueError:
                        return None
                continue  # ignore leading/extra blank lines
            buffer.append(line)

    def _restart(self) -> None:
        """Kill the session and start a fresh one (reloading the context)."""
        self.close()
        self.start()
        if self._context:
            self._load_context_raw(self._context)

    def _load_context_raw(self, context: str) -> dict[str, Any]:
        self._send({"cmd": context})
        response = self._read_response(self.startup_timeout)
        if response is None:
            raise RuntimeError(
                "Lean REPL did not answer the context load "
                f"(timeout={self.startup_timeout}s); "
                f"stderr tail: {self._stderr_tail[-5:]}"
            )
        self._env_id = int(response.get("env", 0))
        return response

    def load_context(self, context: str) -> int:
        """Load an import/open preamble; returns its environment id.

        Always starts a *fresh* session: full-Mathlib environments are
        multi-gigabyte, so they must never accumulate in one process (this
        matches the official pipeline, which spawns one session per theorem
        batch). The context is remembered so timed-out or crashed sessions
        can be restarted transparently. An empty context only starts the
        session; each check then stands alone.
        """
        self._context = context
        self.close()
        self.start()
        if not context.strip():
            self._env_id = 0
            return self._env_id
        try:
            response = self._load_context_raw(context)
        except OSError:
            # The session died between spawn and the first write; one
            # transparent retry in a fresh session.
            self.start()
            response = self._load_context_raw(context)
        errors = [
            m.get("data", "")
            for m in response.get("messages", [])
            if m.get("severity") == "error"
        ]
        if errors:
            raise RuntimeError(f"context failed to load: {errors[:3]}")
        return self._env_id

    # -- verification ------------------------------------------------------

    def check(self, code: str, env: int | None = None) -> VerifyResult:
        """Check a full declaration (statement + proof) against the context.

        ``code`` must be a complete Lean command, e.g. the theorem statement
        followed by the model's proof body.
        """
        restarted = False
        if not self._alive():
            self._restart()
            restarted = True
        command: dict[str, Any] = {"cmd": code}
        if env is not None:
            command["env"] = env
        elif self._context:  # a loaded context owns env id self._env_id
            command["env"] = self._env_id
        try:
            self._send(command)
        except OSError:
            # The session died between the liveness check and the write.
            self._restart()
            restarted = True
            self._send(command)
        response = self._read_response(self.check_timeout)
        if response is None:
            # Timeout or crash: a stuck check poisons the session, so restart
            # it for the next candidate and report this one as failed.
            self._restart()
            return VerifyResult(verified=False, timed_out=True, restarted=True)
        return self._classify(response, restarted=restarted)

    @staticmethod
    def _classify(response: dict[str, Any], *, restarted: bool) -> VerifyResult:
        """Apply the official FormalMATH acceptance rule to a response."""
        errors: list[str] = []
        warnings: list[str] = []
        for message in response.get("messages", []):
            severity = message.get("severity")
            data = str(message.get("data", ""))
            if severity == "error":
                errors.append(data)
            elif severity == "warning":
                warnings.append(data)
        sorries = len(response.get("sorries", []))
        verified = not errors and sorries == 0
        return VerifyResult(
            verified=verified,
            errors=errors,
            sorries=sorries,
            warnings=warnings,
            restarted=restarted,
            raw=response,
        )


def default_repl_paths() -> tuple[str, str]:
    """(repl_dir, env_dir) for the FormalMATH environment in this repo."""
    root = Path(__file__).resolve().parents[2]
    repl_dir = root / "lean_env" / "repl"
    return str(repl_dir), str(repl_dir / "test" / "Mathlib")


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    repl_dir, env_dir = default_repl_paths()
    with LeanReplVerifier(repl_dir, env_dir) as verifier:
        verifier.load_context("import Mathlib\n\n")
        result = verifier.check("theorem t : (1 : ℝ) + 1 = 2 := by norm_num")
        print("verified:", result.verified)
        sys.exit(0 if result.verified else 1)
