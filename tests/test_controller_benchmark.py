"""Offline driver protocol tests: no models, Ollama or Lean processes."""
import json
from contextlib import contextmanager
from dataclasses import replace

import pytest

from ach.proving.trace import EventTrace
from experiments.benchmarks.minif2f import MiniF2FTask
from experiments.controller import benchmark as bench


def tasks():
    return [MiniF2FTask(f"t{i}", f"theorem_{i}", "import Mathlib\n",
                        f"theorem theorem_{i} : True := by", "mathd") for i in range(2)]


def args(tmp_path, *extra):
    return bench.parser().parse_args(["--output", str(tmp_path / "run.json"), *extra])


def sources():
    return {"runtime": "scripted-v1", "driver": "scripted-driver"}


def identity(args):
    return {"label": args.model, "digest": "scripted-digest"}


def forbidden(*a, **kw):
    raise AssertionError("service or inference invoked")


class Runner:
    def __init__(self, fail_at=None):
        self.calls = []
        self.opened = 0
        self.fail_at = fail_at

    @contextmanager
    def factory(self, args):
        self.opened += 1
        yield self.run

    def run(self, *, task, config, memory, trace):
        self.calls.append((task.task_id, config, memory, memory.snapshot()))
        trace.emit("attempt", calls=1)
        if len(self.calls) == self.fail_at:
            raise RuntimeError("possible paid failure")
        memory.observe(task.category, "direct", True)
        return dict(solved=True, calls=1, tokens=2, checks=1, dag={}, actions=[],
                    resources={}, energy=1.0, proof_text="  trivial")


def execute(config, runner=None, **kw):
    return bench.run_benchmark(config, tasks=kw.pop("tasks", tasks()),
                               source_provider=kw.pop("source_provider", sources),
                               identity_provider=kw.pop("identity_provider", identity),
                               runner_factory=runner.factory if runner else forbidden, **kw)


def journal(config):
    from pathlib import Path
    return Path(config.output).with_suffix(".events.jsonl")


def test_check_only_validates_runtime_without_services_or_writes(tmp_path, monkeypatch):
    from experiments.controller import runtime
    actual = runtime.OrgConfig
    validated = []
    def config_factory(**kw):
        validated.append(kw["policy"])
        return actual(**kw)
    monkeypatch.setattr(runtime, "OrgConfig", config_factory)
    config = args(tmp_path, "--check-only")
    value = execute(config, identity_provider=forbidden)
    assert validated == list(bench.POLICIES)
    assert value["services_started"] is False
    assert value["model_identity_verified"] is False
    assert not list(tmp_path.iterdir())
    assert "independent random draws" in value["configuration"]["sampling"]


def test_main_check_only_local_loader_never_downloads(tmp_path, monkeypatch, capsys):
    def load(**kw):
        assert kw["download"] is False
        return tasks()
    monkeypatch.setattr(bench, "load_minif2f", load)
    monkeypatch.setattr(bench, "model_identity", forbidden)
    monkeypatch.setattr(bench, "live_runner", forbidden)
    assert bench.main(["--check-only", "--output", str(tmp_path / "run.json")]) == 0
    assert '"status": "check-only"' in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_independent_arms_equal_limits_and_frozen_memories(tmp_path):
    runner = Runner()
    value = execute(args(tmp_path), runner)
    assert len(runner.calls) == 6
    assert [c[1]["policy"] for c in runner.calls] == list(bench.POLICIES) * 2
    limits = [{k: v for k, v in c[1].items() if k != "policy"} for c in runner.calls]
    assert all(c == limits[0] for c in limits)
    assert len({id(c[2]) for c in runner.calls}) == 3
    assert all(c[2].frozen and not c[3]["entries"] for c in runner.calls)
    assert all(r["memory_after"] == r["memory_before"] for r in value["rows"])
    assert value["summary"]["flat"] == dict(completed=2, solved=2, calls=2, tokens=4, checks=2)


def test_online_memories_are_separate_and_restored(tmp_path):
    config = args(tmp_path, "--online-memory")
    runner = Runner()
    original = execute(config, runner)
    assert all(not c[2].frozen for c in runner.calls)
    assert all(not c[3]["entries"] for c in runner.calls[:3])
    assert all(c[3]["entries"][0]["successes"] == 1 for c in runner.calls[3:])
    assert original["identity"]["configuration"]["memory_protocol"] == "online-test-transfer"
    config.resume = True
    assert execute(config) == original


def test_completed_resume_no_execution_and_no_journal_append(tmp_path):
    config = args(tmp_path)
    original = execute(config, Runner())
    before = journal(config).read_bytes()
    config.resume = True
    assert execute(config) == original
    assert journal(config).read_bytes() == before


@pytest.mark.parametrize("change", ["source", "selection", "config", "model"])
def test_strict_resume_identities(tmp_path, change):
    config = args(tmp_path)
    execute(config, Runner())
    before = journal(config).read_bytes()
    config.resume = True
    kw = {}
    if change == "source":
        kw["source_provider"] = lambda: {"runtime": "changed"}
    elif change == "selection":
        kw["tasks"] = [replace(tasks()[0], statement="changed"), tasks()[1]]
    elif change == "config":
        config.alpha += 1
    else:
        kw["identity_provider"] = lambda a: dict(label=a.model, digest="changed")
    with pytest.raises(ValueError, match="identity mismatch"):
        execute(config, **kw)
    assert journal(config).read_bytes() == before


def test_interrupted_paid_task_refused_before_identity_or_runner(tmp_path):
    config = args(tmp_path)
    with pytest.raises(RuntimeError):
        execute(config, Runner(fail_at=2))
    before = journal(config).read_bytes()
    config.resume = True
    with pytest.raises(ValueError, match="fresh linked recovery is not yet supported"):
        execute(config, identity_provider=forbidden)
    assert journal(config).read_bytes() == before


def test_checkpoint_failure_after_complete_is_resumable(tmp_path, monkeypatch):
    config = args(tmp_path, "--online-memory")
    real = bench.atomic_write
    writes = []
    def fail_checkpoint(*a, **kw):
        writes.append(1)
        if len(writes) == 2:
            raise OSError("checkpoint unavailable")
        return real(*a, **kw)
    monkeypatch.setattr(bench, "atomic_write", fail_checkpoint)
    with pytest.raises(OSError):
        execute(config, Runner())
    monkeypatch.setattr(bench, "atomic_write", real)
    config.resume = True
    runner = Runner()
    value = execute(config, runner)
    assert len(runner.calls) == 5
    assert len(value["rows"]) == 6
    flat = next(c for c in runner.calls if c[1]["policy"] == "flat")
    assert flat[0] == "t1" and flat[3]["entries"][0]["successes"] == 1


def test_existing_output_not_overwritten(tmp_path):
    config = args(tmp_path)
    path = tmp_path / "run.json"
    path.write_text("user data")
    with pytest.raises(FileExistsError):
        execute(config, identity_provider=forbidden)
    assert path.read_text() == "user data"
    assert not journal(config).exists()


def test_existing_journal_not_overwritten_and_lock_not_stolen(tmp_path):
    config = args(tmp_path)
    path = journal(config)
    path.write_text("existing journal")
    with pytest.raises(FileExistsError):
        execute(config, identity_provider=forbidden)
    assert path.read_text() == "existing journal"
    lock = path.with_name(path.name + ".lock")
    lock.write_text("owner")
    config.resume = True
    with pytest.raises(FileExistsError, match="no lock stealing"):
        execute(config, identity_provider=forbidden)
    assert lock.read_text() == "owner"


def test_output_divergence_is_not_overwritten(tmp_path):
    config = args(tmp_path)
    execute(config, Runner())
    path = tmp_path / "run.json"
    data = json.loads(path.read_text())
    data["rows"][0]["result"]["tokens"] = 100
    path.write_text(json.dumps(data))
    before = path.read_bytes()
    config.resume = True
    with pytest.raises(ValueError, match="not a journal checkpoint"):
        execute(config, identity_provider=forbidden)
    assert path.read_bytes() == before


@pytest.mark.parametrize("corruption", ["torn", "duplicate", "unknown", "memory"])
def test_corrupt_journal_refused_without_execution(tmp_path, corruption):
    config = args(tmp_path)
    execute(config, Runner())
    path = journal(config)
    if corruption == "torn":
        with path.open("ab") as f:
            f.write(b'{"event":')
    elif corruption in ("duplicate", "unknown"):
        records = [json.loads(line) for line in path.read_text().splitlines()]
        with EventTrace(path, run_id=records[0]["run_id"]) as trace:
            if corruption == "unknown":
                trace.emit("unexpected")
            else:
                trace.emit("task_start", task_id="t0", policy="flat", memory_before={})
    else:
        records = [json.loads(line) for line in path.read_text().splitlines()]
        records[1]["memory_before"]["frozen"] = False
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
    before = path.read_bytes()
    config.resume = True
    with pytest.raises(ValueError):
        execute(config, identity_provider=forbidden)
    assert path.read_bytes() == before


def test_cli_ablations_weights_and_bad_values(tmp_path):
    config = args(tmp_path, "--no-messages", "--no-coarse-grain", "--no-skills",
                  "--no-shortcuts", "--no-learning", "--alpha", "2", "--max-depth", "0")
    bench.validate_args(config)
    assert all(not getattr(config, n) for n in ("messages", "coarse_grain", "skills", "shortcuts", "learning"))
    assert config.alpha == 2 and config.max_depth == 0
    for extra in (("--alpha", "nan"), ("--total-calls", "-1"),
                  ("--max-width", "0"), ("--base-url", "http://user:secret@localhost:11434"),
                  ("--base-url", "http://remote.example")):
        with pytest.raises(ValueError):
            bench.validate_args(args(tmp_path, *extra))


def test_model_tags_required_and_unique(tmp_path, monkeypatch):
    from io import StringIO
    config = args(tmp_path)
    urls = []
    def tags(url, timeout):
        urls.append(url)
        return StringIO(json.dumps({"models": [{"name": config.model + ":latest", "digest": "sha"}]}))
    monkeypatch.setattr(bench, "urlopen", tags)
    assert bench.model_identity(config) == dict(label=config.model, digest="sha")
    assert urls == ["http://127.0.0.1:11434/api/tags"]
    monkeypatch.setattr(bench, "urlopen", lambda *a, **kw: StringIO('{"models": []}'))
    with pytest.raises(ValueError, match="uniquely resolve"):
        bench.model_identity(config)


def test_source_closure_includes_v22_ach_loader_and_project():
    import hashlib
    from pathlib import Path
    project = Path(__file__).resolve().parent.parent
    assert bench.ROOT == project
    hashes = bench.source_hashes()
    expected = {"experiments/controller/benchmark.py", "experiments/controller/memory.py",
                "experiments/controller/runtime.py", "ach/proving/trace.py",
                "experiments/benchmarks/minif2f.py", "pyproject.toml"}
    expected.update(p.relative_to(project).as_posix() for p in (project / "ach").rglob("*.py"))
    for name in expected:
        assert hashes[name] == hashlib.sha256((project / name).read_bytes()).hexdigest()
    assert all(len(h) == 64 for h in hashes.values())
    assert "experiments/pilot_minif2f.py" not in hashes


def test_live_adapter_with_injected_runtime_and_services(tmp_path, monkeypatch):
    import sys
    from dataclasses import make_dataclass
    from types import ModuleType, SimpleNamespace
    seen = {}

    class Verifier:
        def __init__(self, *paths, **kw):
            seen["paths"] = paths
        def load_context(self, context):
            seen["context"] = context
        def close(self):
            seen["closed"] = True

    class Harness:
        def __init__(self, engine, verifier, *, config, proposer, memory, trace):
            seen.update(config=config, memory=memory, proposer=proposer)
        def solve(self, context, statement, task_id="", family="", split="test"):
            seen["solve"] = (context, statement, task_id, family, split)
            return {"injected": True}

    modules = {
        "ach.inference.dpsk": {"DpskProverEngine": lambda *a, **kw: SimpleNamespace()},
        "ach.inference.lean_repl": {"LeanReplVerifier": Verifier,
                                    "default_repl_paths": lambda: ("repl", "env")},
        "ach.inference.llm": {"OllamaEngine": lambda **kw: kw},
        "ach.proving.decomposer": {"LemmaProposer": lambda planner, **kw: (planner, kw)},
        "experiments.controller.runtime": {
            "OrgHarness": Harness,
            "OrgConfig": make_dataclass("OrgConfig", [(k, object) for k in bench.DEFAULTS] +
                                        [("policy", str)], frozen=True)},
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    config = args(tmp_path)
    task = tasks()[0]
    memory = bench.OrganizationMemory(frozen=True)
    with bench.live_runner(config) as run:
        result = run(task=task, config=dict(bench.DEFAULTS, policy="adaptive"),
                     memory=memory, trace=EventTrace())
    assert result == {"injected": True}
    assert seen["solve"] == (task.context, task.statement, task.task_id, task.category, "test")
    assert seen["memory"] is memory and seen["config"].total_calls == 24
    assert seen["proposer"][1] == {"max_width": 3, "tries": 1}
    assert seen["paths"] == ("repl", "env") and seen["closed"]


@pytest.mark.parametrize("name", ["total_calls", "max_tokens", "max_checks", "max_nodes",
                                  "max_messages", "max_steps", "max_replans", "max_width"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_check_only_rejects_invalid_integer_limits(tmp_path, name, value):
    config = args(tmp_path, "--check-only")
    setattr(config, name, value)
    with pytest.raises(ValueError, match=name):
        execute(config, identity_provider=forbidden)
    assert not list(tmp_path.iterdir())


def test_check_only_rejects_width_one_and_bad_batch_caps(tmp_path):
    for extra in (("--max-width", "1"), ("--stop-after", "0"), ("--stop-after", "-1")):
        with pytest.raises(ValueError):
            execute(args(tmp_path, "--check-only", *extra), identity_provider=forbidden)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("resources", [{}, None, {"token_limit_semantics": "soft"},
                                      {"token_limit_semantics": bench.TOKEN_LIMIT_SEMANTICS}])
def test_token_overshoot_requires_explicit_semantics(resources):
    result = dict(solved=False, calls=1, tokens=11, checks=0, dag={}, actions=[],
                  resources=resources, energy=1.0, proof_text="")
    config = dict(bench.DEFAULTS, max_tokens=10)
    if resources == {"token_limit_semantics": bench.TOKEN_LIMIT_SEMANTICS}:
        bench.validate_result(result, config)
        assert result["tokens"] == 11
        for key, cap in (("calls", "total_calls"), ("checks", "max_checks")):
            with pytest.raises(ValueError, match=key):
                bench.validate_result(dict(result, **{key: config[cap] + 1}), config)
    else:
        with pytest.raises(ValueError, match="tokens"):
            bench.validate_result(result, config)
    for tokens in (-1, True, 1.5):
        with pytest.raises(ValueError, match="tokens"):
            bench.validate_result(dict(result, tokens=tokens), config)


@pytest.mark.parametrize("max_tokens", [1, 100])
def test_actual_runtime_run_batched_resume_and_token_accounting(tmp_path, max_tokens):
    from types import SimpleNamespace

    from experiments.controller.runtime import OrgConfig, OrgHarness

    class Engine:
        calls = 0
        def infer(self, prompt, **kw):
            self.calls += 1
            return SimpleNamespace(text="\n  trivial", stats=SimpleNamespace(total_tokens=7))

    class Verifier:
        checks = 0
        def check(self, code):
            self.checks += 1
            return SimpleNamespace(verified=True, errors=[])

    engine, verifier = Engine(), Verifier()
    memories_before = []
    @contextmanager
    def factory(args):
        def run(*, task, config, memory, trace):
            memories_before.append((config["policy"], memory.snapshot()))
            controller = OrgHarness(engine, verifier, config=OrgConfig(**config),
                                    memory=memory, trace=trace)
            return controller.solve(task.context, task.statement, task_id=task.task_id,
                                    family=task.category, split="test")
        yield run

    config = args(tmp_path, "--max-tokens", str(max_tokens), "--stop-after", "1",
                  "--online-memory")
    def run():
        return bench.run_benchmark(config, tasks=tasks(), runner_factory=factory,
                                   source_provider=bench.source_hashes, identity_provider=identity)
    first = run()
    assert len(first["rows"]) == engine.calls == 1
    assert "stop_after" not in first["identity"]["configuration"]["arguments"]
    assert first["rows"][0]["result"]["tokens"] == 7
    config.resume = True
    config.stop_after = 2
    second = run()
    assert len(second["rows"]) == engine.calls == 3
    assert second["identity"] == first["identity"]
    config.stop_after = None
    completed = run()
    assert len(completed["rows"]) == engine.calls == 6
    assert all(r["result"]["tokens"] == 7 for r in completed["rows"])
    assert all(s["tokens"] == 14 for s in completed["summary"].values())
    assert all(r["result"]["solved"] == (max_tokens == 100) for r in completed["rows"])
    assert verifier.checks == (6 if max_tokens == 100 else 0)
    assert memories_before[3][0] == "flat"
    assert memories_before[3][1] == first["rows"][0]["memory_after"]
    assert all(not state["entries"] for _, state in memories_before[:3])
    before = journal(config).read_bytes()
    assert bench.run_benchmark(config, tasks=tasks(), runner_factory=forbidden,
                               source_provider=bench.source_hashes,
                               identity_provider=identity) == completed
    assert journal(config).read_bytes() == before
