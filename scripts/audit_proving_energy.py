"""Reproduce the v19/v20 offline decomposition and energy audit (stdlib only).

Run from the repository root:
    python -B scripts/audit_proving_energy.py --output docs/proving_energy_audit.md
Without --output, prints Markdown. No model, verifier, experiment, or controller
is imported or launched. Input records are never modified. This is descriptive
accounting, not policy replay or a counterfactual proof-gain estimator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

CHECKPOINTS = (
    "results/v19_minif2f_full_Goedel-Prover-V2-8B.Q8_0.json",
    "results/v20_minif2f_alloc_full_Goedel-Prover-V2-8B.Q8_0.json",
)
SOURCES = (
    "ach/proving/harness.py",
    "ach/proving/allocator.py",
    "ach/proving/decomposer.py",
    "ach/proving/dag.py",
    "ach/proving/states.py",
    "experiments/v19_minif2f_full.py",
    "experiments/v20_minif2f_gaps.py",
)


class AuditError(ValueError):
    """Invalid or unsupported evidence; never silently turn it into a zero."""


def require(ok: bool, where: str, message: str) -> None:
    if not ok:
        raise AuditError(f"{where}: {message}")


def obj(value: Any, where: str) -> dict:
    require(isinstance(value, dict), where, "expected object")
    return value


def array(value: Any, where: str) -> list:
    require(isinstance(value, list), where, "expected array")
    return value


def text(value: Any, where: str) -> str:
    require(isinstance(value, str) and bool(value), where, "expected nonempty string")
    return value


def number(value: Any, where: str, *, integer: bool = False,
           signed: bool = False) -> int | float:
    valid = type(value) is int if integer else type(value) in (int, float)
    require(valid, where, "expected integer" if integer else "expected number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    require(finite and (signed or value >= 0), where, "expected finite "
            + ("number" if signed else "nonnegative number"))
    return value


def probability(value: Any, where: str) -> float:
    number(value, where)
    require(value <= 1, where, "probability must be in [0, 1]")
    return value


def strings(value: Any, where: str) -> list[str]:
    for i, item in enumerate(array(value, where)):
        text(item, f"{where}[{i}]")
    return value


def close(a: float, b: float, where: str, tolerance: float = 0.0002) -> None:
    require(abs(a - b) <= tolerance, where, f"inconsistent values: {a} vs {b}")


def unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        require(key not in result, "JSON", f"duplicate key {key!r}")
        result[key] = value
    return result


def read_json(path: Path) -> tuple[Any, str, int]:
    try:
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    except (OSError, UnicodeError, ValueError) as exc:
        raise AuditError(f"{path}: {exc}") from exc
    return data, hashlib.sha256(raw).hexdigest(), len(raw)


def validate_records(data: Any, label: str = "checkpoint") -> list[dict]:
    records = array(data, label)
    require(bool(records), label, "empty checkpoint")
    seen = set()
    for i, r in enumerate(records):
        w = f"{label}[{i}]"
        obj(r, w)
        task = text(r.get("task_id"), f"{w}.task_id")
        w += f" ({task})"
        require(task not in seen, w, "duplicate task_id")
        seen.add(task)
        require("error" not in r, w, "error record: work/outcomes are incomplete")
        for key in ("domain", "source", "theorem_name", "statement", "structure"):
            text(r.get(key), f"{w}.{key}")
        require(r["structure"] in {"sampling", "decomposition", "skill"}, w,
                "unsupported structure")
        outcomes = obj(r.get("outcomes"), f"{w}.outcomes")
        for arm in "ABCD":
            require(type(outcomes.get(arm)) is bool, f"{w}.outcomes.{arm}",
                    "expected boolean")
        require(outcomes["B"] == outcomes["C"] and
                (not outcomes["A"] or outcomes["B"]) and
                (not outcomes["B"] or outcomes["D"]), w, "inconsistent arm outcomes")
        require(type(r.get("skill_hit")) is bool, w, "skill_hit must be boolean")
        for key in ("samples", "tokens", "plan_calls", "merges", "library_hits",
                    "skill_reuses", "feedback_uses"):
            number(r.get(key), f"{w}.{key}", integer=True)
        if "premise_offers" in r:
            number(r["premise_offers"], f"{w}.premise_offers", integer=True)
        for key in ("budget_spent", "budget_left", "energy"):
            number(r.get(key), f"{w}.{key}")
        strings(r.get("guards"), f"{w}.guards")
        for hit in array(r.get("skill_sources"), f"{w}.skill_sources"):
            obj(hit, w)
            text(hit.get("node"), w)
            require(isinstance(hit.get("source_task"), str), w, "invalid skill source")
        direct = obj(r.get("direct"), f"{w}.direct")
        n = number(direct.get("n_samples"), f"{w}.direct.n_samples", integer=True)
        require("first_success" in direct, w, "missing direct.first_success")
        first = direct["first_success"]
        if first is not None:
            number(first, f"{w}.direct.first_success", integer=True)
            require(first == n - 1, w, "direct stream must stop at first success")
        require(outcomes["B"] == (first is not None) and
                outcomes["A"] == (first == 0), w, "direct/outcome mismatch")
        require(r["samples"] >= n, w, "samples smaller than direct count")
        require("dag" in r, w, "missing dag (use null for absent DAG)")
        nodes = []
        if r["dag"] is not None:
            dag = obj(r["dag"], f"{w}.dag")
            nodes = array(dag.get("nodes"), f"{w}.dag.nodes")
            require(bool(nodes), w, "empty DAG")
            ids = set()
            for node in nodes:
                obj(node, w)
                ident = text(node.get("id"), f"{w}.node.id")
                require(ident not in ids, w, f"duplicate node id {ident}")
                ids.add(ident)
                text(node.get("statement"), f"{w}.{ident}.statement")
                strings(node.get("deps"), f"{w}.{ident}.deps")
                require(len(set(node["deps"])) == len(node["deps"]), w,
                        "duplicate dependency")
                for key in ("depth", "samples_spent", "tokens"):
                    number(node.get(key), f"{w}.{ident}.{key}", integer=True)
                require(node.get("status") in {"OPEN", "PROVED", "FAILED", "PRUNED"},
                        w, "invalid node status")
                require((ident == "root") == (node["depth"] == 0), w,
                        "root/depth mismatch")
            require("root" in ids, w, "DAG missing root")
            by_id = {node["id"]: node for node in nodes}
            for node in nodes:
                require(set(node["deps"]) <= ids, w, "dangling dependency")
            # Iterative removal detects cycles without relying on a depth convention.
            remaining = set(ids)
            while remaining:
                leaves = {ident for ident in remaining
                          if not (set(by_id[ident]["deps"]) & remaining)}
                require(bool(leaves), w, "cyclic DAG")
                remaining -= leaves
            require(outcomes["D"] == (by_id["root"]["status"] == "PROVED"),
                    w, "root/outcome mismatch")
            require(not outcomes["B"], w, "direct success unexpectedly has DAG")
        require(r["samples"] - n == sum(node["samples_spent"] for node in nodes),
                w, "structural sample total differs from DAG counters")
        require((r["structure"] == "decomposition") == (len(nodes) > 1), w,
                "structure/DAG mismatch")
        require((r["structure"] == "skill") == r["skill_hit"], w,
                "structure/skill mismatch")
        if not nodes:
            require(outcomes["B"] or r["skill_hit"], w, "unsolved record missing DAG")
        states = obj(r.get("states"), f"{w}.states")
        strings(states.get("path"), f"{w}.states.path")
        strings(states.get("guards"), f"{w}.states.guards")
        transitions = array(states.get("transitions"), f"{w}.states.transitions")
        for t in transitions:
            obj(t, w)
            for key in ("from", "to", "reason"):
                text(t.get(key), f"{w}.transition.{key}")
            signal = obj(t.get("signal"), f"{w}.transition.signal")
            if t["reason"] in {"assemble", "decompose", "replan"}:
                require(signal.get("node_id") in {node["id"] for node in nodes},
                        w, "transition refers to missing node")
                for key in (("premises",) if t["reason"] == "assemble"
                            else ("depth", "width", "merged")):
                    number(signal.get(key), f"{w}.signal.{key}", integer=True)
        terms = obj(r.get("energy_terms"), f"{w}.energy_terms")
        for key in ("cost", "uncertainty", "communication", "structure"):
            number(terms.get(key), f"{w}.energy_terms.{key}")
        probability(terms["uncertainty"], w)
        close(terms["cost"], r["budget_spent"], w)
        close(terms["communication"], r["plan_calls"], w)
        close(terms["structure"], max(1, len(nodes)), w)
        unresolved = (1 - sum(node["status"] == "PROVED" for node in nodes) / len(nodes)
                      if nodes else 0)
        close(terms["uncertainty"], unresolved, w)
        close(r["energy"], sum(terms[k] for k in
                               ("cost", "uncertainty", "communication", "structure")), w)
        if r.get("allocator") is not None:
            validate_allocator(r["allocator"], task, w)
    return records


def validate_allocator(a: Any, task: str, w: str) -> None:
    obj(a, f"{w}.allocator")
    require(a.get("task_id") == task, w, "allocator task_id mismatch")
    for key in ("successes", "failures"):
        number(a.get(key), f"{w}.allocator.{key}", integer=True)
    probability(a.get("p_hat"), w)
    for p in obj(a.get("node_p_hats"), w).values():
        probability(p, w)
    for d in array(a.get("decisions"), w):
        obj(d, w)
        text(d.get("node_id"), w)
        require(d.get("action") in {"prune", "sample", "decompose"}, w,
                "invalid allocator action")
        text(d.get("reason"), w)
        probability(d.get("p_hat"), w)
        margins = obj(d.get("margins"), w)
        require(margins.get("prune") == 0 and
                set(margins) <= {"prune", "sample", "decompose"}, w,
                "invalid margins")
        for value in margins.values():
            number(value, w, signed=True)
        require(d["action"] in margins, w, "selected action missing margin")
        excluded = strings(d.get("excluded_budget"), w)
        require(set(excluded) <= {"sample", "decompose"}, w, "invalid excluded action")
        number(d.get("node_count"), w, integer=True)
        require(d["node_count"] >= 1, w, "node_count must be positive")
        require("budget_left" in d, w, "missing decision budget_left")
        if d["budget_left"] is not None:
            number(d["budget_left"], w)
        if "width" in d or "decompose" in margins or "decompose" in excluded:
            number(d.get("width"), w, integer=True)
            require(d["width"] >= 1, w, "width must be positive")
            number(d.get("samples_per_child"), w, integer=True)
        if "sample" in margins or "sample" in excluded:
            for key in ("samples_spent", "max_samples"):
                number(d.get(key), w, integer=True)
        # Rounded zero is ambiguous; reject only a clearly contradictory sign.
        if d["action"] == "prune":
            require(min(margins.values()) >= -0.00005, w, "prune despite negative margin")
        else:
            require(margins[d["action"]] <= 0.00005, w,
                    "purchase despite positive margin")


def package_terms(p: float, width: int, window: int, node_count: int = 1,
                  *, child_boost: float = 2.0, assembly_p: float = 0.7,
                  value: float = 24.0) -> dict[str, float]:
    """Source-formula diagnostic at unit costs, gamma=1, delta=0; not replay."""
    probability(p, "p")
    probability(assembly_p, "assembly_p")
    for name, v in (("width", width), ("window", window), ("node_count", node_count)):
        number(v, name, integer=True)
    require(width >= 1 and node_count >= 1, "package", "positive width/node_count required")
    number(child_boost, "child_boost")
    require(child_boost > 0, "child_boost", "must be positive")
    number(value, "value")
    q = min(1.0, child_boost * p)
    per_child = 1 - (1 - q) ** window
    expected_window = per_child / q if q else float(window)
    samples = (width + per_child ** width) * expected_window
    success = per_child ** width * assembly_p
    return {"q": q, "window_success": per_child, "expected_samples": samples,
            "package_success": success,
            "margin": 2 + samples - success * value / node_count}


def summarize(records: list[dict]) -> dict:
    """Aggregate validated terminal records; no inferred per-window labels."""
    nodes = [(r, n) for r in records for n in (r["dag"] or {}).get("nodes", [])]
    children = [(r, n) for r, n in nodes if n["id"] != "root"]
    decomposed = [r for r in records if r["structure"] == "decomposition"]
    decisions = [d for r in records for d in (r.get("allocator") or {}).get("decisions", [])]
    assemblies = [(r, t) for r in records for t in r["states"]["transitions"]
                  if t["reason"] == "assemble"]
    roots_sampled = [(r, n) for r, n in nodes if n["id"] == "root" and n["samples_spent"]]
    zero_proved = [(r, n) for r, n in children
                   if n["status"] == "PROVED" and n["samples_spent"] == 0]
    skill_zero = sum(any(h["node"] == n["id"] for h in r["skill_sources"])
                     for r, n in zero_proved)
    partial = []
    for r, root in roots_sampled:
        by_id = {n["id"]: n for n in r["dag"]["nodes"]}
        if root["deps"] and not all(by_id[x]["status"] == "PROVED" for x in root["deps"]):
            partial.append(r["task_id"])
    totals = {key: sum(r[key] for r in records) for key in
              ("samples", "tokens", "plan_calls", "budget_spent", "budget_left",
               "feedback_uses", "skill_reuses", "library_hits", "merges", "energy")}
    totals["direct_samples"] = sum(r["direct"]["n_samples"] for r in records)
    totals["structural_samples"] = totals["samples"] - totals["direct_samples"]
    # With unit sample cost, this is a residual, not an invented planner ledger.
    totals["non_sample_budget_residual"] = totals["budget_spent"] - totals["samples"]
    totals["unit_draw_proxy_minus_budget"] = (totals["samples"] + totals["plan_calls"]
                                                - totals["budget_spent"])
    return {
        "n": len(records), "arms": {a: sum(r["outcomes"][a] for r in records) for a in "ABCD"},
        "direct_failures": sum(not r["outcomes"]["B"] for r in records),
        "repairs": [r["task_id"] for r in records if r["outcomes"]["D"] and not r["outcomes"]["B"]],
        "decomposed": len(decomposed), "dag_records": sum(r["dag"] is not None for r in records),
        "planner_records": sum(r["plan_calls"] > 0 for r in records),
        "planner_without_children": sum(r["plan_calls"] > 0 and r["structure"] != "decomposition" for r in records),
        "children": len(children), "child_status": dict(Counter(n["status"] for _, n in children)),
        "child_samples": sum(n["samples_spent"] for _, n in children),
        "child_sampled_nodes": sum(n["samples_spent"] > 0 for _, n in children),
        "child_sampled_proved": sum(n["samples_spent"] > 0 and n["status"] == "PROVED" for _, n in children),
        "child_zero_proved": len(zero_proved), "child_zero_skill": skill_zero,
        "child_depths": dict(sorted(Counter(n["depth"] for _, n in children).items())),
        "realized_root_widths": dict(sorted(Counter(len(next(n for n in r["dag"]["nodes"] if n["id"] == "root")["deps"]) for r in decomposed).items())),
        "assembly_transitions": len(assemblies),
        "root_assembly_transitions": sum(t["signal"]["node_id"] == "root" for _, t in assemblies),
        "root_sampled_nodes": len(roots_sampled),
        "root_structural_samples": sum(n["samples_spent"] for _, n in roots_sampled),
        "root_partial_dependency_samples": partial,
        "node_tokens_nonzero": sum(n["tokens"] > 0 for _, n in nodes),
        "node_count": len(nodes),
        "allocator_records": sum(r.get("allocator") is not None for r in records),
        "decision_counts": dict(Counter(d["action"] for d in decisions)),
        "decision_reasons": dict(Counter(d["reason"] for d in decisions)),
        "decompose_refusals": sum(d["action"] == "prune" and ("width" in d) for d in decisions),
        "sample_refusals": sum(d["action"] == "prune" and "max_samples" in d for d in decisions),
        "totals": totals,
    }


def chronology(records: list[dict]) -> dict:
    """Check stored array order, not an asserted execution chronology.

    Compare snapshots only where there are no structural samples: direct
    stop-at-first-success outcomes then determine all observed sample verdicts.
    Differences are evidence of incomplete/mixed history, NOT invalid records.
    """
    previous = (0, 0)
    decreases = []
    delta_mismatches = []
    p_mismatches = []
    checked = 0
    for i, r in enumerate(records):
        a = r.get("allocator")
        if a is None:
            continue
        current = (a["successes"], a["failures"])
        if any(c < p for c, p in zip(current, previous)):
            decreases.append({"row": i + 1, "task_id": r["task_id"],
                              "previous": previous, "current": current})
        if r["samples"] == r["direct"]["n_samples"]:
            success = int(r["direct"]["first_success"] is not None)
            expected = (success, r["samples"] - success)
            delta = tuple(c - p for c, p in zip(current, previous))
            checked += 1
            if delta != expected:
                delta_mismatches.append({"row": i + 1, "task_id": r["task_id"],
                                         "delta": delta, "retained_verdicts": expected})
        expected_p = (2 + current[0]) / (4 + sum(current))
        if abs(expected_p - a["p_hat"]) > 0.000051:
            p_mismatches.append(r["task_id"])
        previous = current
    return {"checked_deltas": checked, "decreases": decreases,
            "delta_mismatches": delta_mismatches,
            "default_prior_p_mismatches": p_mismatches, "last_snapshot": previous}


def inventory(records: list[dict]) -> dict[str, Counter]:
    return {
        "record": Counter(k for r in records for k in r),
        "node": Counter(k for r in records for n in (r["dag"] or {}).get("nodes", []) for k in n),
        "decision": Counter(k for r in records for d in (r.get("allocator") or {}).get("decisions", []) for k in d),
    }


def audit(root: Path) -> dict:
    runs = []
    for name in CHECKPOINTS:
        data, digest, size = read_json(root / name)
        records = validate_records(data, name)
        if name == CHECKPOINTS[1]:
            for i, record in enumerate(records):
                require(record.get("allocator") is not None, f"{name}[{i}]",
                        "v20 allocator-full record missing allocator telemetry")
        sidecar_name = str(Path(name).with_suffix(".counters.json")).replace("\\", "/")
        sidecar, side_hash, side_size = read_json(root / sidecar_name)
        obj(sidecar, sidecar_name)
        scalar_counters = {}
        for key, value in sidecar.items():
            if key == "library_growth":
                require(isinstance(value, (dict, list)), sidecar_name, "invalid library_growth")
            else:
                scalar_counters[key] = number(value, f"{sidecar_name}.{key}")
        runs.append({"path": name, "sha256": digest, "bytes": size,
                     "records": records, "summary": summarize(records),
                     "chronology": chronology(records), "inventory": inventory(records),
                     "sidecar_path": sidecar_name, "sidecar_sha256": side_hash,
                     "sidecar_bytes": side_size, "counters": scalar_counters})
    left, right = ({r["task_id"] for r in run["records"]} for run in runs)
    require(left == right, "comparison", "checkpoint task sets differ")
    sources = []
    for name in SOURCES:
        try:
            raw = (root / name).read_bytes()
        except OSError as exc:
            raise AuditError(f"{name}: {exc}") from exc
        sources.append((name, hashlib.sha256(raw).hexdigest()))
    return {"runs": runs, "sources": sources}


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:,.4f}".rstrip("0").rstrip(".")
    if isinstance(value, int):
        return f"{value:,}"
    return json.dumps(value, sort_keys=True, ensure_ascii=True)


def render_report(result: dict) -> str:
    runs = result["runs"]
    lines = [
        "# Offline proving decomposition / energy audit", "",
        "Generated by `scripts/audit_proving_energy.py`; no model calls, Lean checks, "
        "launches, or controller changes. Outcomes below are **stored kernel verdicts**, "
        "not independently reverified proofs. This is not an offline proof-gain estimate.", "",
        "## Reproduce", "", "```sh",
        "python -B scripts/audit_proving_energy.py --output docs/proving_energy_audit.md",
        "python -B -m pytest tests/test_audit_proving_energy.py -q -p no:cacheprovider",
        "```", "",
        "Run from the repository root (or pass `--root`). Stdlib only; without "
        "`--output`, writes Markdown to stdout. Output is deterministic for the same "
        "input bytes. Missing/malformed records, duplicate JSON keys/task/node IDs, "
        "error rows, invalid numeric values, broken DAGs, and contradictory accounting "
        "fail with a location instead of being silently skipped. Extra fields are "
        "inventoried, not interpreted as new event telemetry.", "",
        "## Provenance", "",
        "Checkpoint names identify the v19 full and v20 allocator-full miniF2F runs "
        "with Goedel-Prover-V2-8B.Q8_0. JSONs are arrays of terminal theorem records, "
        "not run manifests or append-only event logs. Hashes cover exact bytes; source "
        "hashes identify **audit-time** code, not authenticated code-at-execution. "
        "No timestamp or Git HEAD is used as a substitute for missing run provenance.", "",
        "| Evidence | Bytes | SHA-256 |", "|---|---:|---|",
    ]
    for run in runs:
        for prefix in ("", "sidecar_"):
            lines.append(f"| `{run[prefix + 'path']}` | {run[prefix + 'bytes']} | `{run[prefix + 'sha256']}` |")
    lines += ["", "Audit-time source SHA-256:", ""]
    lines += [f"- `{name}`: `{digest}`" for name, digest in result["sources"]]
    lines += ["", "## Observed terminal outcomes", "",
              "A/B/C are the same within-run direct stream; D adds the structural path. "
              "Different runs need not share draws. 'Decomposed' means more than one "
              "stored DAG node, not merely a planner request or an allocator offer.", "",
              "| Metric | v19 | v20 |", "|---|---:|---:|"]
    metrics = (
        ("Retained theorems", "n"), ("Direct failures", "direct_failures"),
        ("Records with a DAG (including root-only)", "dag_records"),
        ("Decomposed theorems", "decomposed"), ("Records with planner draws", "planner_records"),
        ("Planner records without admitted children", "planner_without_children"),
        ("Non-root nodes", "children"), ("Non-root final statuses", "child_status"),
        ("Non-root nodes with paid samples", "child_sampled_nodes"),
        ("Sampled non-root nodes finally PROVED", "child_sampled_proved"),
        ("Zero-sample PROVED non-root nodes", "child_zero_proved"),
        ("Of those, explicitly linked skill reuses", "child_zero_skill"),
        ("Non-root sample total", "child_samples"), ("Non-root depth counts", "child_depths"),
        ("Realized root dependency widths", "realized_root_widths"),
        ("Stored assemble transitions (all nodes)", "assembly_transitions"),
        ("Stored root assemble transitions", "root_assembly_transitions"),
        ("Roots with structural samples", "root_sampled_nodes"),
        ("Root structural samples", "root_structural_samples"),
        ("Allocator reports", "allocator_records"), ("Allocator actions", "decision_counts"),
        ("Allocator reasons", "decision_reasons"),
        ("Decomposition refusals", "decompose_refusals"), ("Sample refusals", "sample_refusals"),
    )
    for arm in "ABCD":
        lines.append(f"| {arm} successes | " + " | ".join(str(r["summary"]["arms"][arm]) for r in runs) + " |")
    for title, key in metrics:
        lines.append(f"| {title} | " + " | ".join(fmt(r["summary"][key]) for r in runs) + " |")
    for tag, run in zip(("v19", "v20"), runs):
        s = run["summary"]
        lines += ["", f"**{tag} D-over-B root repairs ({len(s['repairs'])}):** "
                  + (", ".join(f"`{x}`" for x in s["repairs"]) or "none") + ".",
                  f"Root sampling with at least one final dependency still unproved: "
                  f"{len(s['root_partial_dependency_samples'])} records. This is not an all-child-success assembly denominator."]
    a = {r["task_id"]: r for r in runs[0]["records"]}
    b = {r["task_id"]: r for r in runs[1]["records"]}
    direct_discord = sum(a[k]["outcomes"]["B"] != b[k]["outcomes"]["B"] for k in a)
    lines += ["", f"Across the same {len(a)} task IDs, B differs on {direct_discord} tasks. "
              "The cross-run totals therefore cannot isolate the allocator's causal effect. "
              "A positive refusal margin certifies only the implemented estimator's decision. "
              "**It does not establish that all refusals were correct.** A refused action "
              "has no observed outcome in that run; a different run's success/failure is "
              "not its missing counterfactual.", "", "## Recorded cost versus missing work", "",
              "| Sum over retained rows | v19 | v20 |", "|---|---:|---:|"]
    for key in runs[0]["summary"]["totals"]:
        lines.append(f"| `{key}` | " + " | ".join(fmt(r["summary"]["totals"][key]) for r in runs) + " |")
    lines += ["", "`non_sample_budget_residual = budget_spent - samples` assumes unit "
              "sample cost and includes any skill charges; it is not a per-planner-call ledger. "
              "`unit_draw_proxy_minus_budget = samples + plan_calls - budget_spent` "
              "is an accounting diagnostic, not missing tokens or discarded-work cost.", "",
              "In `ProofHarness._try_decompose`, `_charge(plan_cost)` runs once before "
              "`proposer.propose`. `LemmaProposer.propose` can make several draws; "
              "`last_draws` and `last_tokens` include retries. Thus `plan_calls` counts "
              "draws and the token total includes completed retries, but the pool charges "
              "one plan unit per proposal, **not per draw**. Current experiment defaults "
              "allow three planner tries. A zero-child planner record does not distinguish "
              "parse failure, admission rejection, or other unusable proposals.", "",
              "These tokens are retained-record engine totals, without planner/child/assembly "
              "breakdowns; node `tokens` is serialized but never incremented by the sampled "
              "path. Kernel time, free verbatim-body checks, failed-run token usage, retries "
              "lost before checkpointing, and overwritten error records are not a complete "
              "cost ledger. Budget units and `energy` are not physical joules or wall time. "
              "No total for unknown discarded work can be recovered from these JSONs.", ""]
    for tag, run in zip(("v19", "v20"), runs):
        c = run["counters"]
        samples = run["summary"]["totals"]["samples"]
        lines += [f"- {tag} sidecar scalars: `{json.dumps(c, sort_keys=True)}`."]
        if "prove_calls" in c:
            lines += [f"  `prove_calls - retained samples = {fmt(c['prove_calls'] - samples)}`. "
                      "A mismatch is evidence of different accounting coverage, not a "
                      "reconstructable set of discarded attempts. `planner_calls` here "
                      "is the chat engine's passthrough counter, not harness raw-planner draws."]
    lines += ["", "## Stored telemetry and calibration limits", ""]
    for tag, run in zip(("v19", "v20"), runs):
        lines += [f"### {tag} field coverage", ""]
        for level, counts in run["inventory"].items():
            lines += [f"- {level} field occurrence counts: " +
                      (", ".join(f"`{k}`={v}" for k, v in sorted(counts.items())) or "none") + "."]
        s = run["summary"]
        lines += [f"- Nonzero stored node-token counters: {s['node_tokens_nonzero']}/{s['node_count']}.", ""]
    lines += [
        "| Quantity | What can be said offline |", "|---|---|",
        "| Direct success | `n_samples` and zero-based `first_success` reconstruct the stopped direct verdict sequence, not unseen draws after stopping. Descriptive per-draw frequency is available; a stationary probability for hard residual goals is not established. |",
        "| Child success / `child_boost=2` | Final child statuses, aggregate samples and depths are available. Zero-sample proofs include planner-carried bodies and explicitly recorded skill hits, not paid child sampling successes. Sampled-node terminal success is not a window success rate if nodes reopen. No matched child-versus-parent probability experiment identifies a 2x boost. |",
        "| Assembly / `assembly_p=.7` | Root paid samples and final repairs can describe the historical root structural path. `assemble` transitions record entry/premise counts, not each sample/verdict or whether a premise was actually used. They can also mark non-root goals with extras, can be capped, and are not a complete window ledger. Historical repair frequency does not calibrate the assumed probability conditional on every child succeeding. |",
        "| Planner | Total draws, surviving declarations/dependencies and decomposition transitions are stored. Raw replies, per-draw tokens, rejected candidate counts/reasons, parse stages, per-proposal boundaries and verbatim-check verdicts are missing. Admission and planner usefulness probabilities cannot be separately fitted. |",
        "| Windows | Node `samples_spent` accumulates across initial and reopened windows. No window ID, ordered sample outcomes, prompt/premise version, per-stage token costs, or complete censoring/stop-reason events. In v19's depth-1 path, root/non-root totals describe the executed windows more narrowly, but do not justify replaying the newer adaptive controller. |",
        "| Allocator | v20 stores rounded decision p-hats/margins and node counts, offered width/window, budget, reason, and post-theorem cumulative counts. v19 has no allocator telemetry. v20's refused branch supplies no child/assembly calibration data. Configuration/prior/boost/assembly probability and process epoch are not embedded in each decision. |",
        "", "The shared estimator in `EnergyAllocator.p_hat` is "
        "`(2 + run_successes) / (4 + run_successes + run_failures + node_failures)` "
        "under the defaults. Local failures are deliberately counted again. Direct "
        "and paid structural sample verdicts train the same estimator; free planner-body "
        "checks and skill checks do not. Its mixture changes with task order, policy "
        "selection, stopping, stage, prompt feedback and library history. Flat failure "
        "is evidence about flat sampling, not proof that a useful decomposition is impossible. "
        "Neither the shared estimator nor the 2x/.7 multipliers are calibrated by this audit.", "",
        "Retrospective pooling by family can at most describe this retained dataset. "
        "It is **not a prediction of recoveries**: using later theorems leaks chronology, "
        "family membership does not remove difficulty/selection differences, and no "
        "unexecuted proof becomes observed. A future calibration study needs "
        "chronological held-out evaluation and separately logged stage outcomes; "
        "nothing is fitted or proposed as a verified proof gain here.", "",
        "## Package pricing versus downstream gates", "",
        "At the audit-time defaults, with `p=p_hat(node)`, `q=min(1,2*p)`, "
        "`s=1-(1-q)^m`, `e=s/q` (limit `m` at zero), package price is "
        "`2 + (width+s^width)*e - s^width*.7*24/node_count`. "
        "This assumes independent, identically distributed child windows and prices "
        "an assembly window with the same expected draw count `e`, while assigning "
        "assembly a separate fixed success probability `.7`.", "",
        "That priced package is not the policy actually guaranteed downstream:", "",
        "- Width is the offered maximum before the proposal, not realized children "
        "after parsing, filtering and merging. Planner usefulness has no explicit factor.",
        "- Each child/assembly sample is separately gated by "
        "`1 - p_hat(child_or_parent)*24/current_node_count < 0`. It uses unboosted "
        "p, the enlarged DAG, local failures and intervening observations; it does not "
        "commit to the priced windows or use `assembly_p` at the assembly gate.",
        "- Harness assembly starts with **any** proved dependency, not necessarily "
        "all children. Free planner-body proofs and skill/merge paths alter spending. "
        "Recursion, reopened windows and budget/energy censoring also change the package. "
        "Therefore omissions need not all bias in one direction: cheaper reuse alone "
        "does not prove decomposition is always undervalued.",
        "- Allocator upfront affordability is plan plus one sample; harness reserve "
        "is plan plus `node_samples` samples, not all child and assembly windows. "
        "An accepted offer need not be executable to completion.",
        "- Reported final energy is unit-weight `C+U+R+S`, with U the fraction of "
        "unproved nodes. Controller defaults instead use value-scaled uncertainty "
        "credit (`24/N`) and structural weight zero. A positive margin is not a "
        "measured difference of the final reported energy; proved but unhelpful "
        "children can lower reported U without proving the root.", "",
        "The following is only a numerical formula check on stored v20 offers, "
        "assuming the audit-time defaults. It is not counterfactual replay:", "",
    ]
    offers = [d for r in runs[1]["records"] for d in r["allocator"]["decisions"]
              if "decompose" in d["margins"]]
    if offers:
        ps = [d["p_hat"] for d in offers]
        margins = [d["margins"]["decompose"] for d in offers]
        errors = [abs(package_terms(d["p_hat"], d["width"], d["samples_per_child"],
                                    d["node_count"])["margin"] - d["margins"]["decompose"])
                  for d in offers]
        lines += [f"- Offers: {len(offers)}; p-hat range {min(ps):.4f}–{max(ps):.4f}; "
                  f"stored margin range {min(margins):.4f}–{max(margins):.4f}.",
                  f"- Maximum absolute formula difference using rounded p-hat: {max(errors):.6f}. "
                  "Rounding and missing configuration preclude bit-exact historical reconstruction."]
    else:
        lines += ["- No stored decomposition margins to check."]
    lines += ["", "## Chronology and resume pitfalls", ""]
    for tag, run in zip(("v19", "v20"), runs):
        c = run["chronology"]
        lines += [f"- {tag}: checked {c['checked_deltas']} array-order snapshot deltas; "
                  f"{len(c['decreases'])} decreasing cumulative-count steps, "
                  f"{len(c['delta_mismatches'])} deltas inconsistent with retained direct-only verdicts. "
                  f"Default Beta(2,2) post-theorem p-hat mismatches: {len(c['default_prior_p_mismatches'])}. "
                  "Zero checks means unavailable evidence, not a passing chronology check."]
        for entry in c["delta_mismatches"]:
            lines += [f"  - Row {entry['row']} `{entry['task_id']}`: snapshot delta "
                      f"{entry['delta']}, retained direct verdicts {entry['retained_verdicts']} (successes, failures)."]
    lines += ["", "`experiments/v19_minif2f_full.py` and `v20_minif2f_gaps.py` store "
              "a task-keyed `done` dictionary. Resuming seeds/upserts it; retrying an "
              "error replaces its row without moving its insertion position. Tasks "
              "are grouped by context. Thus array order is not necessarily execution "
              "order, and sorting cumulative counts cannot restore lost events.", "",
              "Exception records reset samples/tokens to zero and omit partial harness "
              "state. Engine counters can still advance; an allocator may already have "
              "observed verdicts before an exception. On retry those costs/events need "
              "not survive in the retained row. No exact discarded-work estimate is made.", "",
              "Sidecar, checkpoint and library are separate writes, not one transaction. "
              "Telemetry is written before the checkpoint and may be deferred; either "
              "can be stale relative to the other after interruption. The current v20 "
              "resume code restores cumulative counts only when sidecar successes is "
              "truthy: an all-failure prefix would not restore its failures. Missing "
              "sidecars, seeding from another output, changed configuration/code and "
              "persistent library reuse also complicate provenance. Post-theorem "
              "snapshots must not be summed as independent counts. Generated experiment "
              "Markdown's elapsed time covers only that invocation, including a "
              "skip-only resume, not necessarily all computation.", "",
              "## What is actionable before v21", "",
              "Retained decomposition outcomes and cost proxies can be audited now; "
              "missing child/assembly/planner traces cannot be manufactured. Before "
              "calibrating or comparing policies, an approved future run should log "
              "append-only process/attempt/window IDs, pre-decision estimator state and "
              "configuration, proposal/draw IDs and rejection reasons, free-body/skill "
              "versus paid verdicts, stage-specific tokens/check time, actual dependencies "
              "and assembly attempts, plus explicit termination/censoring reasons. "
              "Keep a manifest with code/model/dataset hashes and resume epochs, and "
              "account partial/failed attempts rather than overwriting their work. "
              "Reconcile package assumptions with downstream gates before treating "
              "their margins as calibrated action values. This audit makes no controller "
              "change and recommends no proof gain from retrospective family pooling.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, help="Markdown output, relative to --root")
    args = parser.parse_args(argv)
    try:
        report = render_report(audit(args.root))
        if args.output is None:
            sys.stdout.write(report)
        else:
            output = args.root / args.output
            require(output.suffix == ".md", str(output), "output must be Markdown")
            require(output.parent.is_dir(), str(output), "output parent does not exist")
            output.write_text(report, encoding="utf-8", newline="\n")
    except (AuditError, OSError) as exc:
        print(f"audit failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
