"""Durable, append-only v21 event traces without model or service dependencies.

Usage::

    with EventTrace("run.jsonl", run_id="experiment-21") as trace:
        trace.emit("window_completed", stage="direct", success=False, cost=4)

Each successful emit flushes and fsyncs one UTF-8 JSON line before returning.
An exception in the with-block never erases earlier events. With path=None,
there is no I/O; ``events`` contains this session's accepted events. It also
contains this session's events in file mode, not replayed historical events.
Returned records and memory records are detached from caller-owned fields.

Core fields: event, event_id, run_id, session_id, sequence (1-based within the
session), monotonic_time (seconds), wall_time (Unix seconds). A random session
ID is created on every open, including resume; event IDs combine that ID and
sequence. run_id defaults to a new random ID; pass it explicitly to associate
resumed sessions. Monotonic times are meaningful only in their originating
clock domain; wall time may jump. IDs are not a global ordering mechanism.

The adjacent <filename>.lock is acquired with O_EXCL BEFORE reading/appending.
Other cooperating writers are refused. Resume validates every existing line,
including core fields and ID/sequence continuity; malformed/torn logs are
rejected, never repaired or truncated. Close removes the lock. A process crash
may leave a stale lock: verify the writer is dead and recover manually; this
class never steals locks. Aliased hardlinks, uncooperative writers and network
filesystem locking/durability anomalies are outside this contract. fsync covers
the file, not a power-loss guarantee for its parent directory entry. A failed
write/fsync closes the writer and may leave a torn line or an unacknowledged
complete record; recovery must reconcile these, not silently retry spending.

Only JSON primitives, lists and string-keyed dictionaries are accepted; no
NaN/Infinity, coercion of arbitrary objects, or duplicate object keys on resume.
Core fields cannot be supplied by callers. No environment, credentials, prompts
or model responses are collected automatically. Callers MUST omit secrets and
sensitive data from event names, run IDs and fields: arbitrary payloads cannot
be reliably sanitized by this generic logger. No automatic exception text is
logged. Use opaque identifiers and minimal outcome/cost metadata instead.
"""

from __future__ import annotations

import copy
import json
import math
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

_CORE = frozenset(
    {
        "event",
        "event_id",
        "run_id",
        "session_id",
        "sequence",
        "monotonic_time",
        "wall_time",
    }
)


def _validate_json(value: Any) -> None:
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is list:
        for item in value:
            _validate_json(item)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _validate_json(item)
        return
    raise ValueError(
        "fields must contain only finite JSON primitives, lists and objects"
    )


def _text(name: str, value: Any) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


class EventTrace:
    """Single cooperating file writer; emit/close are serialized across threads."""

    def __init__(
        self, path: str | Path | None = None, *, run_id: str | None = None
    ) -> None:
        if run_id is not None:
            _text("run_id", run_id)
        if path is not None and not isinstance(path, (str, Path)):
            raise ValueError("path must be a str, Path or None")
        self.run_id = uuid.uuid4().hex if run_id is None else run_id
        self.session_id = uuid.uuid4().hex
        self.path = None if path is None else Path(path).resolve()
        self.events: list[dict[str, Any]] = []
        self._sequence = 0
        self._mutex = threading.Lock()
        self._closed = False
        self._file = None
        self._lock_path: Path | None = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.path.with_name(self.path.name + ".lock")
            # Do not unlink someone else's lock if exclusive creation fails.
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            self._lock_path = lock_path
            try:
                os.close(fd)
                if self.path.exists():
                    self._validate_existing()
                self._file = self.path.open("ab")
            except BaseException:
                self._close_unlocked()
                raise

    def _validate_existing(self) -> None:
        assert self.path is not None
        sessions: dict[str, tuple[str, int]] = {}
        with self.path.open("rb") as source:
            for line_number, line in enumerate(source, 1):
                try:
                    if not line.endswith(b"\n"):
                        raise ValueError("incomplete final line")
                    record = json.loads(
                        line.decode("utf-8"), object_pairs_hook=_unique_object
                    )
                    _validate_json(record)
                    if type(record) is not dict or not _CORE.issubset(record):
                        raise ValueError("missing core fields")
                    for name in ("event", "event_id", "run_id", "session_id"):
                        _text(name, record[name])
                    sequence = record["sequence"]
                    if type(sequence) is not int or sequence < 1:
                        raise ValueError("invalid sequence")
                    session = record["session_id"]
                    run_id, previous = sessions.get(session, (record["run_id"], 0))
                    if run_id != record["run_id"] or sequence != previous + 1:
                        raise ValueError("inconsistent session or sequence")
                    if record["event_id"] != f"{session}:{sequence}":
                        raise ValueError("inconsistent event ID")
                    for name in ("monotonic_time", "wall_time"):
                        stamp = record[name]
                        if type(stamp) not in (int, float) or not math.isfinite(stamp):
                            raise ValueError(f"invalid {name}")
                    sessions[session] = (run_id, sequence)
                except (ValueError, TypeError, OverflowError, RecursionError) as exc:
                    raise ValueError(
                        f"malformed trace at line {line_number}: {exc}"
                    ) from exc

    def emit(self, event: str, **fields: Any) -> dict[str, Any]:
        """Persist one validated event; rejected inputs do not consume sequence."""
        with self._mutex:
            if self._closed:
                raise ValueError("trace is closed")
            _text("event", event)
            if _CORE.intersection(fields):
                raise ValueError("fields may not override reserved core fields")
            try:
                _validate_json(fields)
            except RecursionError as exc:
                raise ValueError("cyclic or excessively nested JSON fields") from exc
            sequence = self._sequence + 1
            record = {
                **copy.deepcopy(fields),
                "event": event,
                "event_id": f"{self.session_id}:{sequence}",
                "run_id": self.run_id,
                "session_id": self.session_id,
                "sequence": sequence,
                "monotonic_time": time.monotonic(),
                "wall_time": time.time(),
            }
            encoded = (
                json.dumps(record, allow_nan=False, ensure_ascii=True) + "\n"
            ).encode("utf-8")
            if self._file is not None:
                try:
                    written = self._file.write(encoded)
                    if written != len(encoded):
                        raise OSError("short trace write")
                    self._file.flush()
                    os.fsync(self._file.fileno())
                except BaseException:
                    self._close_unlocked()
                    raise
            self._sequence = sequence
            self.events.append(copy.deepcopy(record))
            return record

    def _close_unlocked(self) -> None:
        self._closed = True
        try:
            if self._file is not None:
                self._file.close()
        finally:
            self._file = None
            if self._lock_path is not None:
                self._lock_path.unlink()
                self._lock_path = None

    def close(self) -> None:
        """Close idempotently and release this writer's adjacent lock."""
        with self._mutex:
            self._close_unlocked()

    def __enter__(self) -> EventTrace:
        if self._closed:
            raise ValueError("trace is closed")
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()
