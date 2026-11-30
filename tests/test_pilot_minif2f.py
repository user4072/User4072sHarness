"""Driver protocol tests: no Ollama, model weights, or Lean processes."""

from __future__ import annotations

import copy
import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from ach.proving.trace import EventTrace
from experiments import pilot_minif2f as pilot
from experiments.benchmarks.minif2f import MiniF2FTask


def tasks(n=3):
    return [MiniF2FTask(f"task-{i}", f"theorem_{i}", "import Mathlib\n",
                        f"theorem theorem_{i} : True := by", "mathd" if i % 2 else "imo")
            for i in range(n)]


def args(tmp_path, *extra):
    return pilot.parser().parse_args(["--output", str(tmp_path / "pilot.json"), *extra])


def sources():
    return {"ach/proving/pilot.py": "scripted-v1", "driver": "scripted-driver-v1"}


def identity(config):
    return {"label": config.model, "digest": "scripted-digest"}


class Scripted:
    def __init__(self, *, success=False, fail_at=None):
        self.calls = []
        self.success = success
        self.fail_at = fail_at
        self.opened = 0
        self.closed = 0

    @contextmanager
    def factory(self, config):
        self.opened += 1
        try:
            yield self.run
        finally:
            self.closed += 1

    def run(self, *, task, policy, stage_allocator, trace, total_budget,
            replay_direct=None, replay_proof_text=None):
        self.calls.append({"task": task.task_id, "policy": policy,
                           "allocator": stage_allocator, "budget": total_budget,
                           "before": stage_allocator.report(),
                           "replay": copy.deepcopy(replay_direct), "proof": replay_proof_text})
        trace.emit("scripted_attempt", task_id=task.task_id, policy=policy)
        if len(self.calls) == self.fail_at:
            raise RuntimeError("scripted crash after possible expenditure")
        replayed = replay_direct is not None
        n = len(replay_direct) if replayed else (2 if self.success else total_budget)
        first = n - 1 if self.success else None
        stage_allocator.observe("direct", self.success)
        continuation = 0 if self.success or not replayed else 1
        if continuation:
            stage_allocator.observe({"adaptive": "child", "fixed": "planner", "flat": "direct"}[policy], False)
        tokens = continuation * {"adaptive": 10, "fixed": 20, "flat": 30}[policy] if replayed else 100
        return {"task_id": task.task_id, "outcomes": {"D": self.success},
                "tokens": tokens, "samples": n + continuation,
                "budget_spent": n + continuation, "dag": None,
                "direct": {"n_samples": n, "first_success": first},
                "accepted_completion": "  trivial" if self.success else None,
                "stage_allocator": stage_allocator.report(),
                "v21": {"attempt_id": str(len(self.calls)), "policy": policy,
                        "stage_tokens": {"direct": tokens}, "stage_calls": {"direct": n + continuation},
                        # Deliberately nonzero replay telemetry: must not add to actual tokens.
                        "prefix_tokens": 999 if replayed else 100,
                        "prefix_replayed": replayed}}


def execute(config, runner, selected=None, **kwargs):
    return pilot.run_pilot(config, tasks=tasks() if selected is None else selected,
                           runner_factory=runner.factory, source_provider=sources,
                           identity_provider=identity, **kwargs)


def forbidden(*_args, **_kwargs):
    raise AssertionError("execution dependency invoked during validation/resume refusal")


def resume_without_execution(config, selected=None, **kwargs):
    config.resume = True
    return pilot.run_pilot(config, tasks=tasks() if selected is None else selected,
                           runner_factory=forbidden, source_provider=kwargs.pop("source_provider", sources),
                           identity_provider=kwargs.pop("identity_provider", identity), **kwargs)


def test_defaults_and_invalid_arguments(tmp_path):
    config = args(tmp_path)
    assert (config.limit, config.k_direct, config.node_samples, config.budget,
            config.max_width, config.planner_tries, config.max_depth) == (15, 4, 4, 24, 4, 1, None)
    assert config.model == "Goedel-Prover-V2-8B.Q8_0"
    assert config.base_url == "http://127.0.0.1:11434"
    for flags in (["--budget", "3"], ["--node-samples", "2"], ["--limit", "-1"],
                  ["--max-depth", "-1"], ["--planner-tries", "0"],
                  ["--timeout", "nan"], ["--max-width", "1"]):
        with pytest.raises(ValueError):
            pilot.validate_args(args(tmp_path, *flags))
    with pytest.raises(SystemExit):
        args(tmp_path, "--budget", "24.5")


def test_common_prefix_once_and_independent_persistent_allocators(tmp_path):
    runner = Scripted()
    result = execute(args(tmp_path, "--rotate-policies"), runner)
    assert len(runner.calls) == 12
    assert runner.opened == runner.closed == 1
    policy_allocators = {}
    prefix_allocators = []
    for index in range(3):
        group = runner.calls[index * 4:index * 4 + 4]
        prefix, *arms = group
        assert prefix["policy"] == "flat" and prefix["budget"] == 4
        assert prefix["replay"] is None
        prefix_allocators.append(prefix["allocator"])
        assert [arm["policy"] for arm in arms] == pilot.policy_order(index, True)
        for arm in arms:
            assert arm["replay"] == [False] * 4 and arm["proof"] is None
            assert arm["budget"] == 24
            policy = arm["policy"]
            assert arm["allocator"] is policy_allocators.setdefault(policy, arm["allocator"])
            assert arm["before"]["counts"]["planner"]["failures"] == (index if policy == "fixed" else 0)
        row = result["rows"][index]
        assert row["actual_tokens"] == 160
        assert row["actual_calls"] == 7
        assert [row["arms"][p]["attributed_tokens"] for p in pilot.POLICIES] == [110, 120, 130]
    assert len({id(a) for a in [*prefix_allocators, *policy_allocators.values()]}) == 6
    assert result["summary"]["actual_tokens"] == 480
    assert result["summary"]["policies"]["fixed"]["logical_calls"] == 15
    restored = resume_without_execution(args(tmp_path, "--rotate-policies"))
    assert restored == result


def test_successful_prefix_replays_exact_accepted_proof(tmp_path):
    runner = Scripted(success=True)
    result = execute(args(tmp_path), runner, tasks(1))
    assert [c["replay"] for c in runner.calls[1:]] == [[False, True]] * 3
    assert [c["proof"] for c in runner.calls[1:]] == ["  trivial"] * 3
    row = result["rows"][0]
    assert row["actual_tokens"] == 100 and row["actual_calls"] == 2
    assert all(a["budget_spent"] == 2 and a["tokens"] == 0 and a["attributed_tokens"] == 100
               for a in row["arms"].values())


def test_check_only_no_execution_no_outputs(tmp_path):
    config = args(tmp_path, "--check-only", "--retrieve-model-digest", "--stratify", "--limit", "2")
    result = pilot.run_pilot(config, tasks=tasks(), runner_factory=forbidden,
                            source_provider=sources, identity_provider=forbidden)
    assert result["checked"] == 2
    assert result["config"]["selection"] == ["task-0", "task-1"]
    assert "resume" not in result["config"]["arguments"]
    assert "check_only" not in result["config"]["arguments"]
    assert not list(tmp_path.iterdir())


def test_check_only_never_downloads_dataset(tmp_path, monkeypatch):
    def loader(**kwargs):
        assert kwargs["download"] is False
        return tasks()
    monkeypatch.setattr(pilot, "load_minif2f", loader)
    pilot.run_pilot(args(tmp_path, "--check-only"), runner_factory=forbidden,
                    source_provider=sources, identity_provider=forbidden)


@pytest.mark.parametrize("mutation", ["config", "source", "selection_order", "selection_content", "model"])
def test_resume_refuses_mismatch_before_runner(tmp_path, mutation):
    config = args(tmp_path)
    execute(config, Scripted())
    selected = tasks()
    options = {}
    if mutation == "config":
        config.budget += 1
    elif mutation == "source":
        options["source_provider"] = lambda: {"driver": "changed"}
    elif mutation == "selection_order":
        selected.reverse()
    elif mutation == "selection_content":
        selected[0] = MiniF2FTask("task-0", "theorem_0", "different context", "changed", "imo")
    else:
        options["identity_provider"] = lambda _: {"label": config.model, "digest": "changed"}
    with pytest.raises(ValueError, match="mismatch"):
        resume_without_execution(config, selected, **options)


def test_incomplete_task_fails_closed_and_preserves_trace(tmp_path):
    config = args(tmp_path)
    runner = Scripted(fail_at=7)
    with pytest.raises(RuntimeError, match="scripted crash"):
        execute(config, runner)
    assert runner.closed == 1
    trace, _ = pilot.sidecars(config.output)
    before = trace.read_bytes()
    with pytest.raises(ValueError, match="unfinished task task-1.*fresh --output"):
        resume_without_execution(config, identity_provider=forbidden)
    assert trace.read_bytes() == before
    assert len(pilot.read_json(config.output)["rows"]) == 1


def test_crash_immediately_after_task_started_refuses_rerun(tmp_path):
    config = args(tmp_path)

    @contextmanager
    def crash_factory(_config):
        def crash(**kwargs):
            assert kwargs["trace"].events[-1]["event"] == "task_started"
            raise RuntimeError("crash before prefix returns")
        yield crash

    with pytest.raises(RuntimeError, match="before prefix returns"):
        pilot.run_pilot(config, tasks=tasks(1), runner_factory=crash_factory,
                        source_provider=sources, identity_provider=identity)
    trace, _ = pilot.sidecars(config.output)
    before = trace.read_bytes()
    assert json.loads(before.splitlines()[-1])["event"] == "task_started"
    with pytest.raises(ValueError, match="unfinished task task-0.*fresh --output"):
        resume_without_execution(config, tasks(1), identity_provider=forbidden)
    assert trace.read_bytes() == before


@pytest.mark.parametrize("missing", [False, True])
def test_completed_event_recovers_failed_checkpoint_write(tmp_path, monkeypatch, missing):
    config = args(tmp_path)
    real_write = pilot.atomic_write

    def write(path, text):
        if str(path) == config.output and len(json.loads(text)["rows"]) == 1:
            raise OSError("checkpoint disk error")
        real_write(path, text)

    monkeypatch.setattr(pilot, "atomic_write", write)
    with pytest.raises(OSError, match="checkpoint disk error"):
        execute(config, Scripted())
    monkeypatch.setattr(pilot, "atomic_write", real_write)
    if missing:
        pilot.Path(config.output).unlink()
    trace, _ = pilot.sidecars(config.output)
    before = trace.read_bytes()
    config.resume = True
    runner = Scripted()
    resumed = execute(config, runner)
    assert len(resumed["rows"]) == 3
    assert len(runner.calls) == 8 and runner.calls[0]["task"] == "task-1"
    adaptive = next(c for c in runner.calls if c["policy"] == "adaptive")
    assert adaptive["before"]["counts"]["child"]["failures"] == 1
    assert trace.read_bytes().startswith(before)
    assert pilot.read_json(config.output) == resumed


def test_resume_check_only_does_not_rewrite_or_retrieve_identity(tmp_path):
    config = args(tmp_path)
    execute(config, Scripted())
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    config.check_only = True
    result = resume_without_execution(config, identity_provider=forbidden)
    assert result["completed"] == 3
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_stale_lock_is_never_stolen(tmp_path):
    config = args(tmp_path)
    trace, _ = pilot.sidecars(config.output)
    lock = trace.with_name(trace.name + ".lock")
    lock.write_text("manual recovery required")
    with pytest.raises(ValueError, match="manual lock removal"):
        execute(config, Scripted())
    assert lock.read_text() == "manual recovery required"


@pytest.mark.parametrize("damage", ["torn", "wrong_run", "duplicate_completed", "allocator", "row_cost", "legacy", "checkpoint_config", "checkpoint_rows"])
def test_corrupt_or_conflicting_resume_refused(tmp_path, damage):
    config = args(tmp_path)
    result = execute(config, Scripted(), tasks(1))
    trace, manifest_path = pilot.sidecars(config.output)
    manifest = pilot.read_json(manifest_path)
    if damage == "torn":
        with trace.open("ab") as handle:
            handle.write(b'{"event":')
    elif damage in ("wrong_run", "duplicate_completed"):
        with EventTrace(trace, run_id="wrong" if damage == "wrong_run" else manifest["run_id"]) as writer:
            writer.emit("task_completed", task_id="task-0", row=result["rows"][0], allocators=result["allocators"])
    elif damage in ("allocator", "row_cost"):
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        event = events[-1]
        if damage == "allocator":
            event["allocators"]["fixed"]["counts"]["planner"]["failures"] = -1
        else:
            event["row"]["actual_tokens"] += 999
        trace.write_text("".join(json.dumps(e) + "\n" for e in events))
    else:
        saved = result
        if damage == "legacy":
            saved = result["rows"]
        elif damage == "checkpoint_config":
            saved["config"]["arguments"]["budget"] = 999
        else:
            saved["rows"][0]["actual_tokens"] += 1
        pilot.Path(config.output).write_text(json.dumps(saved))
    before = trace.read_bytes()
    with pytest.raises(ValueError):
        resume_without_execution(config, tasks(1), identity_provider=forbidden)
    assert trace.read_bytes() == before


def test_existing_artifacts_need_explicit_resume_and_no_legacy_seed(tmp_path):
    config = args(tmp_path)
    pilot.Path(config.output).write_text("[]")
    with pytest.raises(ValueError, match="already exist"):
        execute(config, Scripted())
    config.resume = True
    with pytest.raises(ValueError, match="requires the v21 manifest"):
        execute(config, Scripted())


def test_invalid_prefix_does_not_start_arms(tmp_path):
    runner = Scripted(success=True)
    original = runner.run

    def bad_prefix(**kwargs):
        record = original(**kwargs)
        record.pop("accepted_completion")
        return record

    runner.run = bad_prefix
    with pytest.raises(ValueError, match="accepted_completion"):
        execute(args(tmp_path), runner)
    assert len(runner.calls) == 1


def test_live_runner_wiring_without_models_or_lean(tmp_path, monkeypatch):
    # Replace constructors, not the adapter: verifies v20 wrapper/options and solve API.
    from ach.inference import dpsk, lean_repl, llm
    from ach.proving import decomposer

    seen = {"harnesses": [], "solve": [], "contexts": []}

    def engine(*positional, **kwargs):
        seen["engine"] = (positional, kwargs)
        return SimpleNamespace(name="proof-engine")

    def planner(**kwargs):
        seen["planner"] = kwargs
        return "raw-engine"

    def proposer(raw, **kwargs):
        seen["proposer"] = (raw, kwargs)
        return "proposer"

    class Verifier:
        def __init__(self, *positional, **kwargs):
            seen["verifier"] = (positional, kwargs)

        def load_context(self, context):
            seen["contexts"].append(context)

        def close(self):
            seen["closed"] = True

    class Harness:
        def __init__(self, *positional, **kwargs):
            seen["harnesses"].append((positional, kwargs))

        def solve(self, **kwargs):
            seen["solve"].append(kwargs)
            return {"stub": True}

    monkeypatch.setattr(dpsk, "DpskProverEngine", engine)
    monkeypatch.setattr(llm, "OllamaEngine", planner)
    monkeypatch.setattr(lean_repl, "LeanReplVerifier", Verifier)
    monkeypatch.setattr(lean_repl, "default_repl_paths", lambda: ("repl", "env"))
    monkeypatch.setattr(decomposer, "LemmaProposer", proposer)
    monkeypatch.setitem(sys.modules, "ach.proving.pilot", SimpleNamespace(PilotHarness=Harness))
    config = args(tmp_path)
    alloc = pilot.new_allocators(config)["adaptive"]
    with EventTrace() as trace, pilot.live_runner(config) as run:
        run(task=tasks(1)[0], policy="adaptive", stage_allocator=alloc,
            trace=trace, total_budget=24, replay_direct=[False] * 4, replay_proof_text=None)
    positional, kwargs = seen["harnesses"][0]
    assert positional[0].name == "proof-engine"
    assert seen["engine"][1]["connection_retries"] == config.connection_retries
    assert seen["planner"]["connection_retries"] == config.connection_retries
    assert kwargs["stage_allocator"] is alloc and kwargs["max_depth"] is None
    assert kwargs["library"] is None and kwargs["allocator"] is None
    assert kwargs["premise_similarity"] == kwargs["library_similarity"] == 0
    assert kwargs["sample_cost"] == kwargs["plan_cost"] == 1
    assert kwargs["proposer"] == "proposer"
    assert seen["planner"]["extra_payload"] == {"template": "{{ .Prompt }}", "keep_alive": "60m"}
    # the planner parser drops sorry bodies; a stop list truncated
    # degenerate draws to nothing (composition_fixes.md F1)
    assert seen["planner"]["stop"] is None
    assert seen["planner"]["temperature"] == 1.0 and seen["planner"]["top_p"] == 0.95
    assert seen["proposer"] == ("raw-engine", {"max_width": 4, "tries": 1})
    assert seen["solve"][0]["replay_direct"] == [False] * 4
    assert seen["closed"] is True


def test_model_digest_only_optional_metadata_request(tmp_path, monkeypatch):
    config = args(tmp_path)
    monkeypatch.setattr(pilot, "urlopen", forbidden)
    assert pilot.model_identity(config) == {"label": config.model, "digest": None}
    config.retrieve_model_digest = True

    @contextmanager
    def response(url, timeout):
        from io import StringIO
        assert url == config.base_url + "/api/tags"
        assert timeout == config.timeout
        yield StringIO(json.dumps({"models": [{"name": config.model + ":latest", "digest": "abc"}]}))

    monkeypatch.setattr(pilot, "urlopen", response)
    assert pilot.model_identity(config)["digest"] == "abc"
