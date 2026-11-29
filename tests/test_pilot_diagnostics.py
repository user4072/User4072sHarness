"""Failure diagnostics must not alter allocation or retry model calls."""
import json
import sys

import pytest

from ach.core.types import StepStats
from ach.inference.base import InferenceResult
from ach.proving.pilot import PilotHarness
from ach.proving.stage_allocator import StageAllocator
from ach.proving.trace import EventTrace
from scripts.supervise_pilot import supervise


def test_truncation_survives_runtime_trace_without_raw_payload():
    class Engine:
        def infer(self, prompt):
            return InferenceResult(text="", stats=StepStats(total_tokens=4385, prompt_tokens=289,
                                                           completion_tokens=4096),
                                   meta={"done_reason": "length", "block_found": False,
                                         "header_found": False, "secret": "DO_NOT_LOG"})

    class Verifier:
        def check(self, code):
            from types import SimpleNamespace
            return SimpleNamespace(verified=False, errors=[])

    trace = EventTrace()
    record = PilotHarness(Engine(), Verifier(), trace=trace, k_direct=1,
                        node_samples=1, total_budget=1).solve(
                            context="", statement="theorem t : True := by")
    event = next(e for e in trace.events if e["event"] == "inference_completed")
    assert event["done_reason"] == "length"
    assert event["completion_tokens"] == 4096
    assert event["block_found"] is False
    assert event["empty_completion"] is True
    assert record["budget_spent"] == 1
    assert "DO_NOT_LOG" not in json.dumps(trace.events)


@pytest.mark.parametrize("failures", [0, 1, 10, 10000])
def test_default_structural_priors_cannot_buy_without_structural_evidence(failures):
    report = StageAllocator().report()
    report["counts"]["direct"]["failures"] = failures
    allocator = StageAllocator.from_report(report)
    decision = allocator.choose(budget_left=20, width=4, node_samples=4, planner_tries=1)
    assert decision["action"] != "decompose"
    assert decision["margins"]["decompose:2"] == 8.5
    assert decision["margins"]["decompose:3"] == 11.75


@pytest.mark.parametrize("exit_code", [0, 7])
def test_supervisor_captures_exit_without_retry(tmp_path, exit_code):
    prefix = tmp_path / "worker"
    command = [sys.executable, "-c", f"import sys; print('once'); sys.exit({exit_code})"]
    assert supervise(command, prefix) == exit_code
    report = json.loads((tmp_path / "worker.execution.json").read_text())
    assert report["state"] == "exited" and report["exit_code"] == exit_code
    assert (tmp_path / "worker.stdout.log").read_text().strip() == "once"
    with pytest.raises(FileExistsError):
        supervise(command, prefix)
