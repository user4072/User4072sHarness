"""Linked recovery uses real orchestration with scripted inference/verification."""
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from ach.proving.pilot import PilotHarness
from experiments import pilot_minif2f as pilot
from experiments.benchmarks.minif2f import MiniF2FTask

TASKS = [MiniF2FTask(str(i), f"t{i}", "", f"theorem t{i} : True := by", "test") for i in range(3)]


class Runner:
    def __init__(self, fail=False):
        self.fail = fail
        self.seen = []

    @contextmanager
    def factory(self, args):
        def run(*, task, policy, stage_allocator, trace, total_budget, **kwargs):
            self.seen.append((task.task_id, policy, stage_allocator.report()))

            def infer(prompt):
                if self.fail and task.task_id == "1":
                    raise RuntimeError("connection refused")
                return SimpleNamespace(text=" trivial", stats=SimpleNamespace(total_tokens=10))

            engine = SimpleNamespace(infer=infer)
            verifier = SimpleNamespace(check=lambda code: SimpleNamespace(verified=True, errors=[]))
            return PilotHarness(engine, verifier, policy=policy, stage_allocator=stage_allocator,
                              trace=trace, k_direct=args.k_direct, node_samples=args.node_samples,
                              total_budget=total_budget).solve(
                                  context=task.context, statement=task.statement, task_id=task.task_id,
                                  **kwargs)
        yield run


def config(path, *extra):
    return pilot.parser().parse_args(["--output", str(path), *extra])


def execute(args, runner, *, sources=None, model=None):
    return pilot.run_pilot(args, tasks=TASKS, runner_factory=runner.factory,
                           source_provider=lambda: sources or {"ach/proving/pilot.py": "unchanged"},
                           identity_provider=lambda args: model or {"label": args.model, "digest": "frozen"})


def aborted(tmp_path):
    path = tmp_path / "old.json"
    with pytest.raises(RuntimeError, match="connection refused"):
        execute(config(path), Runner(fail=True))
    return path


def test_linked_recovery_preserves_rows_state_and_original_bytes(tmp_path):
    source = aborted(tmp_path)
    artifacts = [source, *pilot.sidecars(source)]
    original = {p: p.read_bytes() for p in artifacts}
    old = pilot.read_json(source)
    runner = Runner()
    args = config(tmp_path / "new.json", "--recover-from", str(source))
    result = execute(args, runner)
    assert result["rows"][0] == old["rows"][0]
    assert {t for t, _, _ in runner.seen} == {"1", "2"}
    # Prefix allocator is disposable; the first adaptive arm inherits task 0.
    assert runner.seen[1][2] == old["allocators"]["adaptive"]
    assert result["summary"]["actual_calls"] == 3
    assert result["summary"]["actual_tokens"] == 30
    provenance = result["config"]["recovery"]
    assert provenance["imported_tasks"] == 1
    assert provenance["aborted_started_calls"] == 1
    assert provenance["aborted_actual_tokens"] is None
    assert provenance["aborted_expenditure_uncertain"] is True
    assert {p: p.read_bytes() for p in artifacts} == original
    args.resume = True
    resumed = Runner()
    assert execute(args, resumed) == result
    assert resumed.seen == []


def test_check_only_does_not_create_recovery_output(tmp_path):
    source = aborted(tmp_path)
    output = tmp_path / "new.json"
    args = config(output, "--recover-from", str(source), "--check-only")
    runner = Runner()
    result = execute(args, runner)
    assert result["config"]["recovery"]["imported_tasks"] == 1
    assert not runner.seen and not output.exists()


@pytest.mark.parametrize("change", ["budget", "policy_source", "model", "same_output", "corrupt_checkpoint"])
def test_recovery_rejects_mismatch_before_inference(tmp_path, change):
    source = aborted(tmp_path)
    output = source if change == "same_output" else tmp_path / "new.json"
    args = config(output, "--recover-from", str(source))
    kwargs = {}
    if change == "budget":
        args.budget += 1
    if change == "policy_source":
        kwargs["sources"] = {"ach/proving/pilot.py": "changed"}
    if change == "model":
        kwargs["model"] = {"label": args.model, "digest": "changed"}
    if change == "corrupt_checkpoint":
        saved = pilot.read_json(source)
        saved["summary"]["actual_tokens"] += 1
        source.write_text(json.dumps(saved))
    runner = Runner()
    with pytest.raises(ValueError):
        execute(args, runner, **kwargs)
    assert not runner.seen


def test_transport_source_changes_are_disclosed(tmp_path):
    source = aborted(tmp_path)
    result = execute(config(tmp_path / "new.json", "--recover-from", str(source)), Runner(),
                     sources={"ach/proving/pilot.py": "unchanged", "ach/inference/connection_retry.py": "new"})
    assert result["config"]["recovery"]["source_changes"] == {
        "ach/inference/connection_retry.py": {"before": None, "after": "new"}}


@pytest.mark.parametrize("mutation", ["extra_inference", "missing_abort", "different_attempt", "tokens", "calls", "different_policy"])
def test_only_initial_prefix_abort_is_eligible(tmp_path, mutation):
    source = aborted(tmp_path)
    trace_path, _ = pilot.sidecars(source)
    events = [json.loads(s) for s in trace_path.read_text().splitlines()]
    if mutation == "extra_inference":
        events[-2]["event"] = "inference_completed"
    elif mutation == "missing_abort":
        events.pop()
    elif mutation == "different_attempt":
        events[-1]["attempt_id"] = "other"
    elif mutation == "tokens":
        events[-1]["stage_tokens"]["direct"] = 10
    elif mutation == "calls":
        events[-1]["stage_calls"]["direct"] = 2
    else:
        events[-1]["policy"] = "adaptive"
    trace_path.write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises(ValueError, match="unfinished task"):
        execute(config(tmp_path / "new.json", "--recover-from", str(source)), Runner())


def test_ordinary_resume_still_refuses_abort(tmp_path):
    source = aborted(tmp_path)
    with pytest.raises(ValueError, match="unfinished task"):
        execute(config(source, "--resume"), Runner())
