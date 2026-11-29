"""Durability, strict inputs and cooperating-writer safety; no external services."""

import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from ach.proving.trace import EventTrace


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_memory_records_are_detached_and_have_core_fields():
    payload = {"nested": [True, None, 1, 0.5, "λ"]}
    with EventTrace(run_id="run-21") as trace:
        first = trace.emit("window", payload=payload)
        payload["nested"].append("later")
        first["payload"]["nested"].append("returned")
        second = trace.emit("done")
        assert trace.events[0]["payload"]["nested"] == [True, None, 1, 0.5, "λ"]
        assert first["run_id"] == second["run_id"] == "run-21"
        assert first["session_id"] == second["session_id"]
        assert first["event_id"] != second["event_id"]
        assert [first["sequence"], second["sequence"]] == [1, 2]
        assert first["monotonic_time"] <= second["monotonic_time"]
        assert first["wall_time"] > 0
        json.dumps(trace.events, allow_nan=False)
    trace.close()
    with pytest.raises(ValueError, match="closed"):
        trace.emit("late")


def test_flush_and_fsync_before_return(tmp_path, monkeypatch):
    path = tmp_path / "trace.jsonl"
    synced = []
    real_fsync = os.fsync

    def fsync(fd):
        # Reading via a separate handle proves the userspace buffer is flushed.
        synced.append(records(path))
        real_fsync(fd)

    monkeypatch.setattr("ach.proving.trace.os.fsync", fsync)
    with EventTrace(str(path)) as trace:
        first = trace.emit("first", success=False)
        assert synced == [[first]]
        second = trace.emit("second", cost=2)
        assert synced[-1] == [first, second]
        assert trace.events == [first, second]
    assert path.read_bytes().endswith(b"\n")
    assert not path.with_name("trace.jsonl.lock").exists()


def test_exception_retains_events_and_releases_lock(tmp_path):
    path = tmp_path / "events.jsonl"
    with pytest.raises(RuntimeError, match="simulated"):
        with EventTrace(path, run_id="run") as trace:
            accepted = trace.emit("charged", cost=4)
            raise RuntimeError("simulated")
    assert records(path) == [accepted]
    with EventTrace(path, run_id="run") as resumed:
        resumed.emit("resumed")
    assert len(records(path)) == 2


@pytest.mark.parametrize(
    "field",
    [
        "event_id",
        "run_id",
        "session_id",
        "sequence",
        "monotonic_time",
        "wall_time",
    ],
)
def test_reserved_fields_rejected_without_consuming_sequence(field):
    with EventTrace() as trace:
        with pytest.raises(ValueError, match="reserved"):
            trace.emit("bad", **{field: "override"})
        assert trace.events == []
        assert trace.emit("good")["sequence"] == 1


def test_duplicate_event_argument_rejected():
    with EventTrace() as trace:
        with pytest.raises(TypeError):
            trace.emit("first", **{"event": "second"})
        assert trace.events == []


@pytest.mark.parametrize(
    "payload",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        {1: "non-string key"},
        {"nested": [float("nan")]},
        (1, 2),
        {1, 2},
        object(),
        b"bytes",
    ],
)
def test_non_json_fields_rejected(tmp_path, payload):
    path = tmp_path / "events.jsonl"
    with EventTrace(path) as trace:
        with pytest.raises(ValueError):
            trace.emit("bad", payload=payload)
        assert path.read_bytes() == b""
        assert trace.events == []
        assert trace.emit("good")["sequence"] == 1


def test_cyclic_fields_rejected():
    cyclic = []
    cyclic.append(cyclic)
    with EventTrace() as trace:
        with pytest.raises(ValueError, match="cyclic"):
            trace.emit("bad", payload=cyclic)
        assert trace.events == []


@pytest.mark.parametrize("bad", ["", "  ", None, 1])
def test_invalid_event_names(bad):
    with EventTrace() as trace, pytest.raises(ValueError):
        trace.emit(bad)


@pytest.mark.parametrize("bad", ["", "  ", 1, False])
def test_invalid_run_ids(bad):
    with pytest.raises(ValueError):
        EventTrace(run_id=bad)


def test_resume_appends_and_uses_new_session_ids(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventTrace(path, run_id="stable") as first:
        old = [first.emit("one"), first.emit("two")]
    prefix = path.read_bytes()
    with EventTrace(path, run_id="stable") as second:
        assert second.events == []
        new = second.emit("three")
        assert first.session_id != second.session_id
    assert path.read_bytes().startswith(prefix)
    assert records(path) == [*old, new]
    assert new["sequence"] == 1
    assert len({record["event_id"] for record in records(path)}) == 3


@pytest.mark.parametrize(
    "tail",
    [
        b'{"event":',
        b"{}",
        b"{}\n",
        b"\xff\n",
        b"\n",
        b'{"event":"a","event":"b"}\n',
        b'{"bad":NaN}\n',
    ],
)
def test_torn_or_malformed_log_refused_without_overwrite(tmp_path, tail):
    path = tmp_path / "events.jsonl"
    with EventTrace(path) as trace:
        trace.emit("intact")
    with path.open("ab") as output:
        output.write(tail)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="malformed trace"):
        EventTrace(path)
    assert path.read_bytes() == before
    assert not path.with_name("events.jsonl.lock").exists()


def test_duplicate_record_refused(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventTrace(path) as trace:
        trace.emit("one")
    content = path.read_bytes()
    path.write_bytes(content + content)
    with pytest.raises(ValueError, match="sequence"):
        EventTrace(path)
    assert path.read_bytes() == content + content


def test_exclusive_lock_and_clean_close(tmp_path):
    path = tmp_path / "events.jsonl"
    lock = path.with_name(path.name + ".lock")
    with EventTrace(path) as trace:
        assert lock.exists()
        with pytest.raises(FileExistsError):
            EventTrace(path)
        assert lock.exists()
        trace.emit("still_owned")
    assert not lock.exists()
    with EventTrace(path):
        assert lock.exists()
    lock.write_text("stale", encoding="utf-8")
    with pytest.raises(FileExistsError):
        EventTrace(path)
    assert lock.read_text(encoding="utf-8") == "stale"


def test_threads_serialize_sequences(tmp_path):
    path = tmp_path / "events.jsonl"
    with EventTrace(path) as trace, ThreadPoolExecutor(max_workers=4) as pool:
        emitted = list(pool.map(lambda n: trace.emit("event", index=n), range(24)))
    persisted = records(path)
    assert [item["sequence"] for item in persisted] == list(range(1, 25))
    assert {item["event_id"] for item in emitted} == {
        item["event_id"] for item in persisted
    }


def test_fsync_failure_is_not_acknowledged_and_closes_writer(tmp_path, monkeypatch):
    path = tmp_path / "events.jsonl"

    def fail(fd):
        raise OSError("fsync failed")

    with EventTrace(path) as trace:
        with monkeypatch.context() as patch:
            patch.setattr("ach.proving.trace.os.fsync", fail)
            with pytest.raises(OSError, match="fsync failed"):
                trace.emit("uncertain")
        assert trace.events == []
        with pytest.raises(ValueError, match="closed"):
            trace.emit("retry")
    assert not path.with_name("events.jsonl.lock").exists()
    # Complete-but-unacknowledged writes are retained, not silently rolled back.
    assert records(path)[0]["event"] == "uncertain"
