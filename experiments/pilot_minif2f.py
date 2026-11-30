"""Controlled, paired v21 miniF2F pilot. Importing this module runs nothing."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from urllib.request import urlopen

from ach.io_utils import atomic_write
from ach.proving.stage_allocator import StageAllocator
from ach.proving.trace import EventTrace
from experiments.benchmarks.minif2f import (
    DEFAULT_CACHE,
    load_minif2f,
    stratified_sample,
)

VERSION = 2
POLICIES = ("adaptive", "fixed", "flat")
ROOT = Path(__file__).resolve().parents[1]
RECOVERY = "Use a fresh --output for an experimental rerun; do not erase paid history."


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Goedel-Prover-V2-8B.Q8_0")
    p.add_argument("--base-url", default="http://127.0.0.1:11434")
    p.add_argument("--dataset", default=DEFAULT_CACHE)
    p.add_argument("--limit", type=int, default=15, help="0 selects the full split")
    p.add_argument("--stratify", action="store_true")
    p.add_argument("--rotate-policies", action="store_true")
    p.add_argument("--k-direct", type=int, default=4)
    p.add_argument("--node-samples", type=int, default=4)
    p.add_argument("--budget", type=int, default=24, help="integer inference-call ceiling")
    p.add_argument("--max-width", type=int, default=4)
    p.add_argument("--max-depth", type=int, default=None, help="default: no fixed cap")
    p.add_argument("--planner-tries", type=int, default=1)
    p.add_argument("--exploration-proposals", type=int, default=3,
                   help="adaptive root warm-up until N completed proposals; 0 disables")
    p.add_argument("--num-predict", type=int, default=8192)
    p.add_argument("--num-ctx", type=int, default=16384)
    p.add_argument("--planner-predict", type=int, default=4096)
    p.add_argument("--connection-retries", type=int, default=5,
                   help="retry only refused connections, never ambiguous inference failures")
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--check-timeout", type=float, default=300.0)
    p.add_argument("--error-feedback", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--retrieve-model-digest", action="store_true",
                   help="on execution only, require the label in Ollama /api/tags")
    p.add_argument("--output", default="results/v21_pilot.json")
    p.add_argument("--recover-from", default=None,
                   help="explicit linked recovery of a first-prefix-call abort; fresh output required")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check-only", action="store_true")
    return p


def validate_args(args):
    for name in ("k_direct", "node_samples", "budget", "planner_tries",
                 "num_predict", "num_ctx", "planner_predict"):
        if type(getattr(args, name)) is not int or getattr(args, name) < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(args.exploration_proposals) is not int or args.exploration_proposals < 0:
        raise ValueError("exploration_proposals must be a non-negative integer")
    if type(args.connection_retries) is not int or not 0 <= args.connection_retries <= 10:
        raise ValueError("connection_retries must be an integer from 0 to 10")
    if args.budget < args.k_direct:
        raise ValueError("budget must be >= k_direct")
    if args.node_samples != args.k_direct:
        raise ValueError("node_samples must equal k_direct for comparable WINDOW observations")
    if args.limit < 0 or args.max_width < 2:
        raise ValueError("limit must be >= 0 and max_width >= 2")
    if args.max_depth is not None and args.max_depth < 0:
        raise ValueError("max_depth must be >= 0 or omitted")
    for name in ("timeout", "check_timeout"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if Path(args.output).suffix != ".json":
        raise ValueError("--output must be a .json file, not a directory")
    if not args.model.strip() or not args.base_url.startswith(("http://", "https://")):
        raise ValueError("model label and HTTP(S) base URL are required")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def source_hashes():
    # Conservative closure: edits to any harness Python source require a new run.
    paths = [*ROOT.joinpath("ach").rglob("*.py"), Path(__file__).resolve(),
             ROOT / "experiments/benchmarks/minif2f.py", ROOT / "experiments/pilot_resume.py",
                          ROOT / "pyproject.toml"]
    result = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(paths)}
    # Check-only can validate a driver checkout before the separately built harness exists.
    result.setdefault("ach/proving/pilot.py", None)
    return result


def configuration(args, tasks, sources):
    arguments = {k: v for k, v in vars(args).items() if k not in ("resume", "check_only")}
    for name in ("output", "dataset"):
        arguments[name] = str(Path(arguments[name]).resolve())
    return {"arguments": arguments, "selection": [t.task_id for t in tasks],
            "selection_sha256": digest([asdict(t) for t in tasks]),
            "sources": sources, "policies": list(POLICIES),
            "controls": {"library": False, "skills": False, "similarity": False,
                         "sample_cost": 1, "plan_cost": 1}}


def sidecars(output):
    output = Path(output)
    return (output.with_suffix(".events.jsonl"), output.with_suffix(".manifest.json"))


def policy_order(index, rotate):
    shift = index % len(POLICIES) if rotate else 0
    return list(POLICIES[shift:] + POLICIES[:shift])


def new_allocators(args):
    return {policy: StageAllocator(value=args.budget, sample_cost=1, plan_cost=1)
            for policy in POLICIES}


def allocator_states(allocators):
    return {policy: allocators[policy].report() for policy in POLICIES}


def restore_allocators(states, args):
    if not isinstance(states, dict) or set(states) != set(POLICIES):
        raise ValueError("invalid per-policy allocator states")
    allocators = {policy: StageAllocator.from_report(states[policy]) for policy in POLICIES}
    expected = StageAllocator(value=args.budget).report()["parameters"]
    if any(a.report()["parameters"] != expected for a in allocators.values()):
        raise ValueError("allocator parameters mismatch")
    return allocators


def prefix_replay(record, k_direct):
    direct = record["direct"]
    n, first = direct["n_samples"], direct["first_success"]
    if type(n) is not int or not 1 <= n <= k_direct:
        raise ValueError("invalid common-prefix sample count")
    if first is None:
        if n != k_direct:
            raise ValueError("failed common prefix did not exhaust k_direct")
    elif type(first) is not int or first != n - 1:
        raise ValueError("first_success must be the final, zero-based prefix index")
    proof = record.get("accepted_completion")
    if first is not None and (not isinstance(proof, str) or not proof.strip()):
        raise ValueError("successful prefix requires accepted_completion for replay")
    return [i == first for i in range(n)], proof


def validate_record(record, *, policy, ceiling, replayed):
    for name in ("tokens", "samples"):
        if type(record.get(name)) is not int or record[name] < 0:
            raise ValueError(f"invalid {name} in {policy} record")
    spent = record.get("budget_spent")
    if type(spent) not in (int, float) or not math.isfinite(spent) or not 0 <= spent <= ceiling or int(spent) != spent:
        raise ValueError(f"{policy} exceeded integer call ceiling or returned invalid budget_spent")
    if record["samples"] > spent:
        raise ValueError("logical sample count exceeds paid call count")
    meta = record.get("pilot") or record.get("v21")
    if meta["policy"] != policy or meta["prefix_replayed"] is not replayed:
        raise ValueError("v21 policy/replay metadata mismatch")
    for field in ("attempt_id", "stage_tokens", "stage_calls", "prefix_tokens"):
        if field not in meta:
            raise ValueError(f"missing v21 telemetry: {field}")
    if not isinstance(record["outcomes"], dict) or type(record["outcomes"].get("D")) is not bool:
        raise ValueError("missing Boolean D outcome")
    if record["outcomes"]["D"] and not record.get("accepted_completion"):
        raise ValueError("solved record has no accepted_completion")
    StageAllocator.from_report(record["stage_allocator"])
    if "dag" not in record:
        raise ValueError("missing dag")


def validate_row(row, task, index, args):
    if row["task_id"] != task.task_id or row["policy_order"] != policy_order(index, args.rotate_policies):
        raise ValueError("task row identity/order mismatch")
    prefix = row["prefix"]
    validate_record(prefix, policy="flat", ceiling=args.k_direct, replayed=False)
    replay, _ = prefix_replay(prefix, args.k_direct)
    if prefix["samples"] != len(replay) or prefix["budget_spent"] != len(replay):
        raise ValueError("prefix spent outside the direct window")
    if prefix["outcomes"]["D"] != any(replay):
        raise ValueError("prefix outcome inconsistent with direct stream")
    if set(row["arms"]) != set(POLICIES):
        raise ValueError("task must have exactly three policy arms")
    for policy, arm in row["arms"].items():
        validate_record(arm, policy=policy, ceiling=args.budget, replayed=True)
        if arm["direct"] != prefix["direct"] or arm["samples"] < len(replay) or arm["budget_spent"] < len(replay):
            raise ValueError("arm failed to replay/charge common prefix")
        if any(replay) and (not arm["outcomes"]["D"] or arm["accepted_completion"] != prefix["accepted_completion"]):
            raise ValueError("arm lost accepted common-prefix proof")
        if arm["attributed_tokens"] != prefix["tokens"] + arm["tokens"]:
            raise ValueError("attributed tokens mismatch")
    if row["actual_tokens"] != prefix["tokens"] + sum(a["tokens"] for a in row["arms"].values()):
        raise ValueError("actual token accounting mismatch")
    actual_calls = prefix["budget_spent"] + sum(a["budget_spent"] - len(replay) for a in row["arms"].values())
    if row["actual_calls"] != actual_calls:
        raise ValueError("actual call accounting mismatch")


def summary(rows):
    return {"tasks": len(rows), "actual_tokens": sum(r["actual_tokens"] for r in rows),
            "actual_calls": sum(r["actual_calls"] for r in rows),
            "policies": {p: {"solved": sum(r["arms"][p]["outcomes"]["D"] for r in rows),
                             "attributed_tokens": sum(r["arms"][p]["attributed_tokens"] for r in rows),
                             "logical_calls": sum(r["arms"][p]["budget_spent"] for r in rows)}
                         for p in POLICIES}}


def checkpoint(config, rows, states):
    return {"version": VERSION, "config": config, "rows": rows,
            "allocators": states, "summary": summary(rows)}


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key in {path}: {key}")
            result[key] = value
        return result

    value = json.loads(Path(path).read_text("utf-8"), object_pairs_hook=unique)
    canonical(value)  # Reject non-finite numbers too.
    return value


def recover(trace_path, manifest, config, tasks, args, output, *, allow_initial_abort=False):
    """Called under EventTrace's lock, after its core JSONL validation."""
    if set(manifest) != {"version", "run_id", "config", "model"} or manifest["version"] != VERSION or manifest["config"] != config:
        raise ValueError("manifest config/source/selection mismatch. " + RECOVERY)
    rows = []
    allocators = new_allocators(args)
    snapshots = [allocator_states(allocators)]
    active = None
    initialized = False
    pending_events = []
    for line in trace_path.read_text("utf-8").splitlines():
        event = json.loads(line)
        if event["run_id"] != manifest["run_id"]:
            raise ValueError("trace run_id mismatch")
        kind = event["event"]
        if kind == "task_started":
            pending_events = []
        if active is not None or kind == "task_started":
            pending_events.append(event)
        if not initialized:
            if kind != "run_initialized" or event["manifest"] != manifest or event["allocators"] != snapshots[0]:
                raise ValueError("trace initialization mismatch")
            initialized = True
        elif kind == "task_started":
            if active is not None or len(rows) >= len(tasks) or event["task_id"] != tasks[len(rows)].task_id or event["index"] != len(rows) or event["policy_order"] != policy_order(len(rows), args.rotate_policies):
                raise ValueError("invalid task_started ordering")
            active = event["task_id"]
        elif kind == "task_completed":
            if active is None or event["task_id"] != active:
                raise ValueError("task_completed without matching task_started")
            row = event["row"]
            validate_row(row, tasks[len(rows)], len(rows), args)
            allocators = restore_allocators(event["allocators"], args)
            states = allocator_states(allocators)
            if any(row["arms"][p]["stage_allocator"] != states[p] for p in POLICIES):
                raise ValueError("completed row/allocator state mismatch")
            rows.append(row)
            snapshots.append(states)
            active = None
        elif kind == "run_initialized" or active is None:
            raise ValueError("unexpected event outside task journal")
        # Harness events inside an active task are retained, not used as checkpoints.
    if active is not None:
        expected = ["task_started", "attempt_started", "window_started",
                    "inference_started", "window_aborted", "attempt_aborted"]
        safe_shape = [e["event"] for e in pending_events] == expected
        if safe_shape:
            attempt = pending_events[1]
            abort = pending_events[-1]
            safe_shape = (
                attempt.get("policy") == "flat"
                and attempt.get("prefix_replayed") is False
                and attempt.get("total_budget") == args.k_direct
                and all(e.get("task_id") == active for e in pending_events)
                and all(e.get("attempt_id") == attempt.get("attempt_id")
                        and e.get("policy") == "flat" for e in pending_events[1:])
                and all(e.get("stage") == "direct" for e in pending_events[2:5])
                and pending_events[2].get("replayed") is False
                and abort.get("stage_tokens") == dict.fromkeys(("direct", "planner", "child", "assembly"), 0)
                and abort.get("stage_calls") == {"direct": 1, "planner": 0, "child": 0, "assembly": 0}
                and abort.get("expenditure_uncertain") is True
            )
        if not allow_initial_abort or not safe_shape:
            raise ValueError(f"unfinished task {active}: expenditure is uncertain. " + RECOVERY)
    elif allow_initial_abort:
        raise ValueError("explicit recovery requires an aborted initial prefix call")
    if not initialized:
        raise ValueError("incomplete run initialization. " + RECOVERY)
    if output.exists():
        saved = read_json(output)
        if not isinstance(saved, dict) or set(saved) != {"version", "config", "rows", "allocators", "summary"} or not isinstance(saved["rows"], list):
            raise ValueError("invalid v21 checkpoint; legacy checkpoints cannot be mixed")
        n = len(saved["rows"])
        if n > len(rows) or saved != checkpoint(config, rows[:n], snapshots[n]):
            raise ValueError("checkpoint conflicts with authoritative trace")
    return rows, allocators


def model_identity(args):
    """No model loading/inference; optional metadata HTTP query on execution only."""
    identity = {"label": args.model, "digest": None}
    if args.retrieve_model_digest:
        with urlopen(args.base_url.rstrip("/") + "/api/tags", timeout=args.timeout) as response:
            models = json.load(response)["models"]
        matches = [m for m in models if args.model in (m.get("name"), m.get("model"))
                   or m.get("name") == args.model + ":latest"]
        if len(matches) != 1 or not isinstance(matches[0].get("digest"), str) or not matches[0]["digest"]:
            raise ValueError("cannot uniquely resolve model digest from /api/tags")
        identity["digest"] = matches[0]["digest"]
    return identity


@contextmanager
def live_runner(args):
    # Keep inference/verifier construction out of check-only and scripted tests.
    from ach.proving.pilot import PilotHarness  # noqa: I001 - supplied separately

    from ach.inference.dpsk import DpskProverEngine
    from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
    from ach.inference.llm import OllamaEngine
    from ach.proving.decomposer import LemmaProposer

    engine = DpskProverEngine(args.model, args.base_url, timeout=args.timeout,
                             num_predict=args.num_predict, num_ctx=args.num_ctx,
                             connection_retries=args.connection_retries)
    repl_dir, env_dir = default_repl_paths()
    verifier = LeanReplVerifier(repl_dir, env_dir, check_timeout=args.check_timeout)

    def run(*, task, policy, stage_allocator, trace, total_budget,
            replay_direct=None, replay_proof_text=None):
        verifier.load_context(task.context)

        def connection_retry(attempt, delay):
            trace.emit("connection_refused_retry", task_id=task.task_id, policy=policy,
                       retry=attempt, delay_seconds=delay, request_sent=False)

        engine.on_connection_retry = connection_retry
        planner = OllamaEngine(
            model=args.model, base_url=args.base_url, response_format=None,
            num_predict=args.planner_predict, timeout=args.timeout,
            extra_payload={"template": "{{ .Prompt }}", "keep_alive": "60m"},
            temperature=1.0, top_p=0.95, stop=None,  # parser drops sorry bodies; stopping at 'sorry' truncated degenerate draws to nothing
            connection_retries=args.connection_retries, on_connection_retry=connection_retry,
        )
        harness = PilotHarness(
            engine, verifier, policy=policy, stage_allocator=stage_allocator, trace=trace,
            total_budget=total_budget, sample_cost=1, plan_cost=1,
            k_direct=args.k_direct, node_samples=args.node_samples,
            max_width=args.max_width, max_depth=args.max_depth,
            exploration_proposals=args.exploration_proposals,
            proposer=LemmaProposer(planner, max_width=args.max_width, tries=args.planner_tries),
            library=None, premise_similarity=0.0, library_similarity=0.0,
            error_feedback=args.error_feedback, allocator=None,
        )
        return harness.solve(context=task.context, statement=task.statement,
                             task_id=task.task_id, theorem_name=task.theorem_name,
                             domain=task.category, source=task.category,
                             replay_direct=replay_direct, replay_proof_text=replay_proof_text)

    try:
        yield run
    finally:
        verifier.close()


def run_task(run, task, index, args, allocators, trace):
    order = policy_order(index, args.rotate_policies)
    trace.emit("task_started", task_id=task.task_id, index=index, policy_order=order)
    prefix = run(task=task, policy="flat", stage_allocator=StageAllocator(value=args.budget),
                 trace=trace, total_budget=args.k_direct)
    validate_record(prefix, policy="flat", ceiling=args.k_direct, replayed=False)
    replay, proof = prefix_replay(prefix, args.k_direct)
    if prefix["samples"] != len(replay) or prefix["budget_spent"] != len(replay):
        raise ValueError("prefix spent outside the direct window")
    if prefix["outcomes"]["D"] != any(replay):
        raise ValueError("prefix outcome inconsistent with direct stream")
    arms = {}
    for policy in order:
        arm = run(task=task, policy=policy, stage_allocator=allocators[policy],
                  trace=trace, total_budget=args.budget,
                  replay_direct=list(replay), replay_proof_text=proof)
        arm["attributed_tokens"] = prefix["tokens"] + arm["tokens"]
        arms[policy] = arm
    row = {"task_id": task.task_id, "theorem_name": task.theorem_name,
           "category": task.category, "policy_order": order, "prefix": prefix, "arms": arms,
           "actual_tokens": prefix["tokens"] + sum(a["tokens"] for a in arms.values()),
           "actual_calls": prefix["budget_spent"] + sum(a["budget_spent"] - len(replay) for a in arms.values())}
    validate_row(row, task, index, args)
    states = allocator_states(allocators)
    if any(arms[p]["stage_allocator"] != states[p] for p in POLICIES):
        raise ValueError("harness report differs from persistent policy allocator")
    # One fsynced event contains everything needed if the derived write fails.
    trace.emit("task_completed", task_id=task.task_id, row=row, allocators=states)
    return row


def run_pilot(args, *, tasks=None, runner_factory=live_runner,
              source_provider=source_hashes, identity_provider=model_identity):
    """Injection seam: runner_factory(args) is a context manager yielding run(**kwargs)."""
    validate_args(args)
    if tasks is None:
        tasks = load_minif2f(cache_path=args.dataset, download=False)
    selected = (stratified_sample(tasks, args.limit) if args.stratify
                else list(tasks[:args.limit] if args.limit else tasks))
    if not selected or len({t.task_id for t in selected}) != len(selected):
        raise ValueError("selection must be nonempty with unique task IDs")
    config = configuration(args, selected, source_provider())
    recovery = None
    if args.recover_from:
        from experiments.pilot_resume import load_recovery
        recovery = load_recovery(args.recover_from, config, selected, args)
        config["recovery"] = recovery["provenance"]
    output = Path(args.output)
    trace_path, manifest_path = sidecars(output)
    lock_path = trace_path.with_name(trace_path.name + ".lock")
    if lock_path.exists():
        raise ValueError(f"EventTrace lock exists: {lock_path}. Verify the writer is dead before manual lock removal. " + RECOVERY)
    exists = any(p.exists() for p in (output, trace_path, manifest_path))
    if exists and not args.resume:
        raise ValueError("output artifacts already exist; use --resume for an exact continuation. " + RECOVERY)
    if args.resume and (not trace_path.exists() or not manifest_path.exists()):
        raise ValueError("resume requires the v21 manifest and authoritative trace. " + RECOVERY)
    if args.check_only and not args.resume:
        return {"checked": len(selected), "config": config}

    # The same lock protects the journal, manifest and derived checkpoint.
    with EventTrace(trace_path, run_id=uuid.uuid4().hex) as trace:
        if args.resume:
            manifest = read_json(manifest_path)
            rows, allocators = recover(trace_path, manifest, config, selected, args, output)
            trace.run_id = manifest["run_id"]
        else:
            # Recheck under lock: another cooperating writer may have finished meanwhile.
            if manifest_path.exists() or output.exists() or trace_path.stat().st_size:
                raise ValueError("output was created concurrently. " + RECOVERY)
            rows, allocators = [], new_allocators(args)
        if args.check_only:
            return {"checked": len(selected), "completed": len(rows), "config": config}
        identity = identity_provider(args)
        if recovery is not None and identity != recovery["model"]:
            raise ValueError("recovery model label/digest mismatch")
        if args.resume:
            if manifest["model"] != identity:
                raise ValueError("model label/digest mismatch. " + RECOVERY)
        else:
            manifest = {"version": VERSION, "run_id": trace.run_id,
                        "config": config, "model": identity}
            atomic_write(manifest_path, canonical(manifest))
            trace.emit("run_initialized", manifest=manifest, allocators=allocator_states(allocators))
            if recovery is not None:
                for index, (row, states) in enumerate(recovery["completed"]):
                    trace.emit("task_started", task_id=row["task_id"], index=index,
                               policy_order=row["policy_order"], imported=True)
                    trace.emit("task_completed", task_id=row["task_id"], row=row,
                               allocators=states, imported=True)
                    rows.append(row)
                    allocators = restore_allocators(states, args)
        saved = checkpoint(config, rows, allocator_states(allocators))
        atomic_write(output, canonical(saved))
        if len(rows) < len(selected):
            with runner_factory(args) as run:
                for index in range(len(rows), len(selected)):
                    rows.append(run_task(run, selected[index], index, args, allocators, trace))
                    saved = checkpoint(config, rows, allocator_states(allocators))
                    atomic_write(output, canonical(saved))
        return saved


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run_pilot(args)
    except (ValueError, OSError, KeyError, TypeError, ImportError) as exc:
        print(f"v21 refused/aborted: {exc}")
        return 1
    if args.check_only:
        print(f"Validated {result['checked']} selected tasks; no inference or verifier created.")
        if result["config"]["sources"].get("ach/proving/pilot.py") is None:
            print("PilotHarness source is not present yet; execution integration remains unverified.")
    else:
        print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
