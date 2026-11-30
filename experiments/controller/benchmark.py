"""Local miniF2F proof-organization driver; import and --check-only never contact services.

Run with ``python -m experiments.controller.benchmark --check-only`` first.
Arms use independent random draws, NOT a shared/replayed direct prefix. Each
arm has the same limits and its own memory. Default memory is frozen; explicit
--online-memory permits ordered test-to-test transfer and changes the protocol.
Memory import (--memory-from) is intentionally unsupported until train/dev
provenance can be enforced end-to-end. Do not treat online results as held-out.

The fsynced EventTrace journal is authoritative; JSON output is a recoverable
checkpoint. An unmatched task_start may have spent inference and is NEVER
rerun. Fresh linked recovery is not yet supported. No journal deletion, repair,
or lock stealing is performed. EventTrace's filesystem durability caveats apply.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

from ach.io_utils import atomic_write
from ach.proving.trace import EventTrace
from experiments.benchmarks.minif2f import (
    DEFAULT_CACHE,
    load_minif2f,
    stratified_sample,
)
from experiments.controller.memory import OrganizationMemory

# parents is zero-indexed: v22 -> experiments -> project root.
ROOT = Path(__file__).resolve().parents[2]
POLICIES = ("flat", "fixed", "adaptive")
TOKEN_LIMIT_SEMANTICS = "stop before next call/check; final response can overshoot"
# CLI defaults are checked against the actual runtime configuration on every run.
DEFAULTS = dict(total_calls=24, max_tokens=200000, max_checks=128, max_nodes=64,
                max_messages=256, max_steps=256, max_seconds=1800.0,
                max_depth=None, max_replans=3, max_width=3, alpha=1.0, beta=24.0,
                gamma=0.01, delta=0.1, token_price=0.0001, verify_price=0.001,
                messages=True, coarse_grain=True, skills=True, shortcuts=True,
                learning=True)
RECOVERY = ("Interrupted paid task: refusing rerun; fresh linked recovery is not "
            "yet supported. Preserve the journal and any lock; do not erase paid history.")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Goedel-Prover-V2-8B.Q8_0")
    p.add_argument("--base-url", default="http://127.0.0.1:11434")
    p.add_argument("--dataset", default=DEFAULT_CACHE)
    p.add_argument("--limit", type=int, default=15, help="0 selects all local tasks")
    p.add_argument("--stratify", action="store_true")
    p.add_argument("--output", default="results/v22_benchmark.json")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--stop-after", type=int, default=None,
                   help="complete at most N task/arm pairs this invocation, then resume safely")
    p.add_argument("--online-memory", action="store_true",
                   help="allow per-arm test-to-test transfer; not held-out evaluation")
    for name, default in DEFAULTS.items():
        option = "--" + name.replace("_", "-")
        if type(default) is bool:
            p.add_argument(option, action=argparse.BooleanOptionalAction, default=default)
        else:
            p.add_argument(option, type=int if default is None else type(default), default=default)
    for name, default in (("num_predict", 8192), ("num_ctx", 16384),
                          ("planner_predict", 4096), ("connection_retries", 5)):
        p.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--check-timeout", type=float, default=300.0)
    return p


def validate_args(args):
    from experiments.controller.runtime import OrgConfig

    for policy in POLICIES:
        OrgConfig(**{name: getattr(args, name) for name in DEFAULTS}, policy=policy)
    if args.stop_after is not None and (type(args.stop_after) is not int or args.stop_after < 1):
        raise ValueError("stop_after must be a positive integer or omitted")
    for name in ("num_predict", "num_ctx", "planner_predict", "timeout", "check_timeout"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if args.limit < 0 or not 0 <= args.connection_retries <= 10:
        raise ValueError("limit must be nonnegative; connection-retries must be in [0, 10]")
    url = urlsplit(args.base_url)
    if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost", "::1")
            or url.username or url.password or url.query or url.fragment
            or url.path not in ("", "/")):
        raise ValueError("base-url must be a credential-free local Ollama HTTP origin")
    if not args.model.strip() or Path(args.output).suffix != ".json":
        raise ValueError("a model label and .json output path are required")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode("ascii")).hexdigest()


def source_hashes():
    paths = [*ROOT.joinpath("ach").rglob("*.py"),
             *ROOT.joinpath("experiments/controller").rglob("*.py"),
             ROOT / "experiments/benchmarks/minif2f.py", ROOT / "pyproject.toml"]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(paths))}


def configuration(args, tasks, sources):
    arguments = {k: v for k, v in vars(args).items() if k not in ("resume", "check_only", "stop_after")}
    for name in ("output", "dataset"):
        arguments[name] = str(Path(arguments[name]).resolve())
    return {"version": 1, "arguments": arguments, "sources": sources,
            "selection": [t.task_id for t in tasks],
            "selection_sha256": digest([asdict(t) for t in tasks]),
            "policies": list(POLICIES), "split": "test",
            "sampling": "independent random draws; no shared prefix",
            "memory_protocol": "online-test-transfer" if args.online_memory else "frozen-held-out",
            "configs": {arm: dict(**{k: getattr(args, k) for k in DEFAULTS}, policy=arm)
                        for arm in POLICIES}}


def model_identity(args):
    """Required metadata lookup, never generation or model loading."""
    with urlopen(args.base_url.rstrip("/") + "/api/tags", timeout=args.timeout) as response:
        models = json.load(response)["models"]
    matches = [m for m in models if args.model in (m.get("name"), m.get("model"))
               or m.get("name") == args.model + ":latest"]
    if len(matches) != 1 or not isinstance(matches[0].get("digest"), str) or not matches[0]["digest"]:
        raise ValueError("cannot uniquely resolve model digest from /api/tags")
    return {"label": args.model, "digest": matches[0]["digest"]}


@contextmanager
def live_runner(args):
    from ach.inference.dpsk import DpskProverEngine
    from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
    from ach.inference.llm import OllamaEngine
    from ach.proving.decomposer import LemmaProposer
    from experiments.controller.runtime import OrgConfig, OrgHarness

    engine = DpskProverEngine(args.model, args.base_url, timeout=args.timeout,
                             num_predict=args.num_predict, num_ctx=args.num_ctx,
                             connection_retries=args.connection_retries)
    repl_dir, env_dir = default_repl_paths()
    verifier = LeanReplVerifier(repl_dir, env_dir, check_timeout=args.check_timeout)

    def run(*, task, config, memory, trace):
        verifier.load_context(task.context)

        def retry(attempt, delay):
            trace.emit("connection_refused_retry", retry=attempt,
                       delay_seconds=delay, request_sent=False)

        engine.on_connection_retry = retry
        planner = OllamaEngine(
            model=args.model, base_url=args.base_url, response_format=None,
            num_predict=args.planner_predict, timeout=args.timeout,
            extra_payload={"template": "{{ .Prompt }}", "keep_alive": "60m"},
            temperature=1.0, top_p=0.95, stop=None,  # parser drops sorry bodies; stopping at 'sorry' truncated degenerate draws to nothing
            connection_retries=args.connection_retries, on_connection_retry=retry)
        harness = OrgHarness(engine, verifier, config=OrgConfig(**config),
                             proposer=LemmaProposer(planner, max_width=args.max_width, tries=1),
                             memory=memory, trace=trace)
        return harness.solve(task.context, task.statement, task_id=task.task_id,
                             family=task.category, split="test")

    try:
        yield run
    finally:
        verifier.close()


class RuntimeTrace:
    """Namespace runtime events so they cannot masquerade as journal commits."""
    def __init__(self, trace, task_id, policy):
        self.trace, self.task_id, self.policy = trace, task_id, policy

    def emit(self, event, **fields):
        return self.trace.emit("runtime_event", task_id=self.task_id, policy=self.policy,
                               runtime_event=event, fields=fields)


def read_json(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    result = json.loads(text, object_pairs_hook=unique)
    canonical(result)
    return result


def validate_result(result, config):
    required = {"solved", "calls", "tokens", "checks", "dag", "actions",
                "resources", "energy", "proof_text"}
    if type(result) is not dict or not required <= result.keys() or type(result["solved"]) is not bool:
        raise ValueError("invalid runtime result")
    for key, cap in (("calls", "total_calls"), ("tokens", "max_tokens"), ("checks", "max_checks")):
        if type(result[key]) is not int or result[key] < 0:
            raise ValueError(f"invalid runtime {key} accounting")
        if result[key] > config[cap]:
            resources = result["resources"]
            if (key != "tokens" or type(resources) is not dict
                    or resources.get("token_limit_semantics") != TOKEN_LIMIT_SEMANTICS):
                raise ValueError(f"invalid runtime {key} accounting")
    canonical(result)


def report(run_id, identity, rows):
    return {"run_id": run_id, "identity": identity, "rows": rows,
            "summary": {arm: {"completed": sum(r["policy"] == arm for r in rows),
                              **{k: sum(r["result"][k] for r in rows if r["policy"] == arm)
                                 for k in ("solved", "calls", "tokens", "checks")}}
                        for arm in POLICIES}}


def replay(events, config):
    """Validate a strict serial task/arm prefix and reconstruct separate memories."""
    if not events or events[0]["event"] != "run_start":
        raise ValueError("missing run_start; refusing ambiguous journal")
    first = events[0]
    identity = first["identity"]
    if identity["configuration"] != config:
        raise ValueError("source/config/selection identity mismatch")
    if first["identity_sha256"] != digest(identity):
        raise ValueError("invalid identity digest")
    memories = {p: OrganizationMemory(frozen=not config["arguments"]["online_memory"])
                for p in POLICIES}
    order = [(t, p) for t in config["selection"] for p in POLICIES]
    rows, pending = [], None
    for event in events[1:]:
        if event["run_id"] != first["run_id"]:
            raise ValueError("journal run identity mismatch")
        kind = event["event"]
        pair = (event.get("task_id"), event.get("policy"))
        if kind == "task_start":
            if pending is not None or len(rows) >= len(order) or pair != order[len(rows)]:
                raise ValueError("duplicate or out-of-order task_start")
            if event["memory_before"] != memories[pair[1]].snapshot():
                raise ValueError("memory continuity mismatch")
            pending = event
        elif kind == "runtime_event":
            if pending is None or pair != (pending["task_id"], pending["policy"]):
                raise ValueError("runtime event outside its task")
        elif kind == "task_complete":
            if pending is None or pair != (pending["task_id"], pending["policy"]):
                raise ValueError("unmatched task_complete")
            row = event["row"]
            if set(row) != {"task_id", "policy", "result", "memory_before", "memory_after"}:
                raise ValueError("invalid completion fields")
            if (row["task_id"], row["policy"]) != pair or row["memory_before"] != pending["memory_before"]:
                raise ValueError("completion task/memory mismatch")
            if event["row_sha256"] != digest(row):
                raise ValueError("completion digest mismatch")
            validate_result(row["result"], config["configs"][pair[1]])
            memory = OrganizationMemory.from_snapshot(row["memory_after"])
            before = memories[pair[1]]
            if (memory.frozen, memory.max_entries, memory.min_repeats) != (
                    before.frozen, before.max_entries, before.min_repeats):
                raise ValueError("memory configuration mismatch")
            if memory.frozen and memory.snapshot() != before.snapshot():
                raise ValueError("frozen memory changed")
            memories[pair[1]] = memory
            rows.append(row)
            pending = None
        else:
            raise ValueError("unknown journal event")
    if pending is not None:
        raise ValueError(RECOVERY)
    return first["run_id"], identity, rows, memories


def run_benchmark(args, *, tasks=None, runner_factory=None, source_provider=None,
                  identity_provider=None):
    validate_args(args)
    if tasks is None:
        tasks = load_minif2f(cache_path=args.dataset, download=False)
        tasks = (stratified_sample(tasks, args.limit) if args.stratify else
                 tasks[:args.limit] if args.limit else tasks)
    tasks = list(tasks)
    if not tasks or any(not t.task_id for t in tasks) or len({t.task_id for t in tasks}) != len(tasks):
        raise ValueError("selection must contain unique nonempty task IDs")
    config = configuration(args, tasks, (source_provider or source_hashes)())
    output = Path(args.output)
    journal = output.with_suffix(".events.jsonl")
    lock = journal.with_name(journal.name + ".lock")
    if lock.exists():
        raise FileExistsError("journal lock exists; no lock stealing is supported")
    if not args.resume and (output.exists() or journal.exists()):
        raise FileExistsError("output/journal exists; use --resume, never overwrite history")
    if args.resume and not journal.is_file():
        raise ValueError("--resume requires the authoritative journal")
    if args.check_only:
        # Read-only: model identity cannot be verified without contacting Ollama.
        if args.resume:
            # EventTrace validation also checks torn lines and session continuity,
            # but opening it would create a lock. Offline replay is advisory only.
            raw = journal.read_bytes()
            if not raw.endswith(b"\n"):
                raise ValueError("incomplete journal line")
            replay([read_json(line) for line in raw.decode("utf-8").splitlines()], config)
        return {"status": "check-only", "configuration": config,
                "model_identity_verified": False, "services_started": False,
                "note": "No benchmark results; live resume revalidates EventTrace and model digest."}

    with EventTrace(journal) as trace:
        # Recheck under the writer lock, including races with another fresh run.
        raw = journal.read_text(encoding="utf-8")
        if args.resume:
            run_id, identity, rows, memories = replay(
                [read_json(line) for line in raw.splitlines()], config)
            trace.run_id = run_id
            if output.exists():
                saved = read_json(output.read_text(encoding="utf-8"))
                n = len(saved.get("rows", []))
                if n > len(rows) or saved != report(run_id, identity, rows[:n]):
                    raise ValueError("output is not a journal checkpoint; refusing overwrite")
        else:
            if raw or output.exists():
                raise FileExistsError("output/journal already exists; refusing overwrite")
            run_id, rows = uuid.uuid4().hex, []
            trace.run_id = run_id
            memories = {p: OrganizationMemory(frozen=not args.online_memory) for p in POLICIES}
            identity = None
        model = (identity_provider or model_identity)(args)
        if (type(model) is not dict or model.get("label") != args.model
                or not isinstance(model.get("digest"), str) or not model["digest"]):
            raise ValueError("live model identity requires a nonempty digest")
        if identity is None:
            identity = {"configuration": config, "model": model}
            trace.emit("run_start", identity=identity, identity_sha256=digest(identity))
        elif identity["model"] != model:
            raise ValueError("model identity mismatch")

        def checkpoint():
            value = report(run_id, identity, rows)
            atomic_write(output, canonical(value) + "\n")
            return value

        checkpoint()
        order = [(t, p) for t in tasks for p in POLICIES]
        if len(rows) == len(order):
            return report(run_id, identity, rows)
        pending = order[len(rows):]
        if args.stop_after is not None:
            pending = pending[:args.stop_after]
        with (runner_factory or live_runner)(args) as run:
            for task, policy in pending:
                memory = memories[policy]
                before = memory.snapshot()
                trace.emit("task_start", task_id=task.task_id, policy=policy, memory_before=before)
                result = run(task=task, config=dict(config["configs"][policy]), memory=memory,
                             trace=RuntimeTrace(trace, task.task_id, policy))
                validate_result(result, config["configs"][policy])
                row = {"task_id": task.task_id, "policy": policy, "result": result,
                       "memory_before": before, "memory_after": memory.snapshot()}
                trace.emit("task_complete", task_id=task.task_id, policy=policy,
                           row=row, row_sha256=digest(row))
                rows.append(read_json(canonical(row)))
                checkpoint()
        return report(run_id, identity, rows)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        result = run_benchmark(args)
    except (ValueError, OSError, ImportError) as exc:
        p.exit(2, f"v22 benchmark: {exc}\n")
    print(json.dumps(result if args.check_only else result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
