"""Pre-connect retries never repeat an ambiguous inference or its budget charge."""
import io
import json
import urllib.error
from types import SimpleNamespace

import pytest

from ach.inference import connection_retry, dpsk, llm
from ach.proving.pilot import PilotHarness
from ach.proving.trace import EventTrace


@pytest.mark.parametrize("engine_class", [dpsk.DpskProverEngine, llm.OllamaEngine])
def test_refusal_recovers_one_logical_inference(monkeypatch, engine_class):
    opens, sleeps, notices = [], [], []

    def opener(request, timeout):
        opens.append(request)
        if len(opens) == 1:
            raise urllib.error.URLError(ConnectionRefusedError(10061, "refused"))
        return io.BytesIO(json.dumps({"message": {"content": "```lean4\ntheorem t : True := by trivial\n```"},
                                     "response": " trivial", "prompt_eval_count": 10,
                                     "eval_count": 3}).encode())

    monkeypatch.setattr(dpsk.urllib.request, "urlopen", opener)
    monkeypatch.setattr(connection_retry.time, "sleep", sleeps.append)
    engine = engine_class("m", connection_retries=2,
                          on_connection_retry=lambda *args: notices.append(args))
    trace = EventTrace()
    verifier = SimpleNamespace(check=lambda code: SimpleNamespace(verified=True, errors=[]))
    record = PilotHarness(engine, verifier, total_budget=1, k_direct=1, node_samples=1,
                        trace=trace).solve(context="", statement="theorem t : True := by")
    assert record["outcomes"]["D"]
    assert record["budget_spent"] == record["samples"] == 1
    assert record["tokens"] == 13
    assert len(opens) == 2 and opens[0] is opens[1]
    assert sleeps == [1] and notices == [(1, 1)]
    assert sum(e["event"] == "inference_started" for e in trace.events) == 1
    assert "connection_retries" not in json.loads(opens[-1].data)["options"]


@pytest.mark.parametrize("error", [
    urllib.error.URLError(TimeoutError()),
    urllib.error.URLError(ConnectionResetError()),
    urllib.error.HTTPError("http://localhost", 500, "error", {}, None),
])
def test_uncertain_failures_are_never_retried(error):
    calls = []

    def opener(*args, **kwargs):
        calls.append(1)
        raise error

    with pytest.raises(urllib.error.URLError):
        connection_retry.open_with_refusal_retry(opener, object(), timeout=1, retries=5)
    assert len(calls) == 1


def test_read_failure_after_open_never_retried(monkeypatch):
    calls = []

    class Response(io.BytesIO):
        def read(self):
            raise urllib.error.URLError(ConnectionRefusedError())

    def opener(*args, **kwargs):
        calls.append(1)
        return Response()

    monkeypatch.setattr(dpsk.urllib.request, "urlopen", opener)
    with pytest.raises(RuntimeError):
        dpsk.DpskProverEngine("m", connection_retries=5).infer("planner")
    assert len(calls) == 1


def test_refusals_stop_at_cap_and_log_no_secret(monkeypatch):
    calls, notices, sleeps = [], [], []

    def opener(*args, **kwargs):
        calls.append(1)
        raise urllib.error.URLError(ConnectionRefusedError("secret"))

    monkeypatch.setattr(connection_retry.time, "sleep", sleeps.append)
    with pytest.raises(urllib.error.URLError):
        connection_retry.open_with_refusal_retry(opener, object(), timeout=1, retries=3,
                                                 on_retry=lambda *a: notices.append(a))
    assert len(calls) == 4 and sleeps == [1, 2, 4]
    assert notices == [(1, 1), (2, 2), (3, 4)]


def test_driver_recovers_refusal_and_checkpoints_once(tmp_path, monkeypatch):
    from ach.inference import lean_repl
    from experiments import pilot_minif2f as pilot
    from experiments.benchmarks.minif2f import MiniF2FTask

    calls = []

    def opener(request, timeout):
        calls.append(request)
        if len(calls) == 1:
            raise urllib.error.URLError(ConnectionRefusedError(10061, "refused"))
        return io.BytesIO(json.dumps({
            "message": {"content": "```lean4\ntheorem t : True := by trivial\n```"},
            "prompt_eval_count": 10, "eval_count": 3,
        }).encode())

    class Verifier:
        def __init__(self, *args, **kwargs):
            pass

        def load_context(self, context):
            pass

        def check(self, code):
            return SimpleNamespace(verified=True, errors=[])

        def close(self):
            pass

    monkeypatch.setattr(dpsk.urllib.request, "urlopen", opener)
    monkeypatch.setattr(connection_retry.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(lean_repl, "LeanReplVerifier", Verifier)
    args = pilot.parser().parse_args(["--output", str(tmp_path / "run.json")])
    task = MiniF2FTask("test", "t", "", "theorem t : True := by", "test")
    result = pilot.run_pilot(args, tasks=[task])
    assert result["summary"]["tasks"] == 1
    assert result["summary"]["actual_calls"] == 1
    assert result["summary"]["actual_tokens"] == 13
    events = [json.loads(line) for line in (tmp_path / "run.events.jsonl").read_text().splitlines()]
    retries = [e for e in events if e["event"] == "connection_refused_retry"]
    assert len(retries) == 1 and retries[0]["request_sent"] is False
    assert sum(e["event"] == "task_completed" for e in events) == 1
    args.resume = True
    assert pilot.run_pilot(args, tasks=[task]) == result
    assert len(calls) == 2
