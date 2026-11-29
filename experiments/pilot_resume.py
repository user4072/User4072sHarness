"""Explicit, provenance-preserving continuation after an initial-call abort.

This is an operator-authorized repeated attempt, NOT a claim of zero earlier
expenditure. Old artifacts and rows are never edited. Only transport/recovery
source changes are permitted; proof search and selection must stay frozen.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ach.proving.trace import EventTrace

_ALLOWED_SOURCE_CHANGES = {
    "ach/inference/connection_retry.py", "ach/inference/dpsk.py",
    "ach/inference/llm.py", "experiments/pilot_minif2f.py",
    "experiments/pilot_resume.py",
}


def load_recovery(source, config, tasks, args):
    from experiments import pilot_minif2f as pilot

    source = Path(source).resolve()
    if source == Path(args.output).resolve():
        raise ValueError("recovery requires a fresh output, not the source checkpoint")
    trace_path, manifest_path = pilot.sidecars(source)
    if not all(p.is_file() for p in (source, trace_path, manifest_path)):
        raise ValueError("recovery requires checkpoint, manifest and trace")
    # Validate JSONL under the original writer's exclusive lock. No entries are
    # appended and stale locks are not stolen, even during --check-only.
    with EventTrace(trace_path):
        manifest = pilot.read_json(manifest_path)
        old_config = manifest["config"]
        if old_config.get("recovery") is not None:
            raise ValueError("chained explicit recoveries are not supported")
        for key in ("selection", "selection_sha256", "policies", "controls"):
            if old_config[key] != config[key]:
                raise ValueError(f"recovery {key} mismatch")
        mutable_args = {"output", "connection_retries", "recover_from"}
        old_args = {k: v for k, v in old_config["arguments"].items() if k not in mutable_args}
        new_args = {k: v for k, v in config["arguments"].items() if k not in mutable_args}
        if old_args != new_args:
            raise ValueError("recovery experimental arguments mismatch")
        changed = {
            name: {"before": old_config["sources"].get(name), "after": config["sources"].get(name)}
            for name in old_config["sources"].keys() | config["sources"].keys()
            if old_config["sources"].get(name) != config["sources"].get(name)
        }
        if set(changed) - _ALLOWED_SOURCE_CHANGES:
            raise ValueError("recovery disallows proof-policy/source changes")
        rows, _ = pilot.recover(trace_path, manifest, old_config, tasks, args,
                                source, allow_initial_abort=True)
        if not rows or len(rows) >= len(tasks):
            raise ValueError("recovery requires completed rows followed by an aborted task")
        # EventTrace has checked JSON primitives, line boundaries, IDs and sequences.
        events = [json.loads(line) for line in trace_path.read_text("utf-8").splitlines()]
        completed = [(e["row"], e["allocators"]) for e in events if e["event"] == "task_completed"]
        last = events[-1]
        provenance = {
            "source_output": str(source), "source_run_id": manifest["run_id"],
            "source_manifest": manifest,
            "artifact_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in (source, trace_path, manifest_path)},
            "source_changes": changed,
            "argument_changes": {k: {"before": old_config["arguments"].get(k),
                                      "after": config["arguments"].get(k)}
                                 for k in sorted(mutable_args)
                                 if old_config["arguments"].get(k) != config["arguments"].get(k)},
            "imported_tasks": len(rows), "repeated_task": tasks[len(rows)].task_id,
            "aborted_attempt_id": last["attempt_id"],
            "aborted_started_calls": sum(last["stage_calls"].values()),
            "aborted_reported_tokens": sum(last["stage_tokens"].values()),
            "aborted_actual_tokens": None, "aborted_expenditure_uncertain": True,
            "accounting_note": "Summary counts completed comparisons only; abandoned work is additional and uncertain.",
        }
        return {"provenance": provenance, "completed": completed, "model": manifest["model"]}
