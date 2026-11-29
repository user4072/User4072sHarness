"""Offline evidence tests: synthetic schemas plus the two retained checkpoints."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from scripts.audit_proving_energy import (
    CHECKPOINTS,
    AuditError,
    audit,
    chronology,
    main,
    package_terms,
    read_json,
    render_report,
    summarize,
    validate_records,
)

ROOT = Path(__file__).resolve().parents[1]

# The three checkpoint-dependent tests below audit the retained run
# checkpoints under results/, which are gitignored; skip them on clones
# that do not carry the data (e.g. CI) instead of failing.
CHECKPOINTS_PRESENT = all((ROOT / name).exists() for name in CHECKPOINTS)
needs_checkpoints = pytest.mark.skipif(
    not CHECKPOINTS_PRESENT,
    reason="local result checkpoints (results/, gitignored) are absent",
)


def direct_record(task: str = "test") -> dict:
    return {
        "task_id": task, "theorem_name": task, "domain": "synthetic",
        "source": "synthetic", "statement": "theorem test : True := by",
        "structure": "sampling", "skill_hit": False,
        "outcomes": dict.fromkeys("ABCD", True),
        "samples": 1, "tokens": 12, "plan_calls": 0, "merges": 0,
        "library_hits": 0, "skill_reuses": 0, "feedback_uses": 0,
        "skill_sources": [], "guards": [],
        "budget_spent": 1.0, "budget_left": 23.0,
        "energy": 2.0,
        "energy_terms": {"cost": 1.0, "uncertainty": 0.0,
                         "communication": 0, "structure": 1},
        "direct": {"n_samples": 1, "first_success": 0}, "dag": None,
        "states": {"path": ["solo", "resolve"], "guards": [], "transitions": []},
    }


def node(ident: str, *, samples: int = 0, status: str = "PROVED",
         deps: tuple[str, ...] = ()) -> dict:
    return {"id": ident, "statement": "theorem test : True := by trivial",
            "depth": 0 if ident == "root" else 1,
            "status": status, "deps": list(deps), "tokens": 0,
            "samples_spent": samples}


def structural_record() -> dict:
    r = direct_record()
    r.update({
        "outcomes": {"A": False, "B": False, "C": False, "D": True},
        "structure": "decomposition", "samples": 14, "tokens": 999,
        "plan_calls": 3, "budget_spent": 15.1, "budget_left": 8.9,
        "skill_reuses": 1, "library_hits": 1,
        "skill_sources": [{"node": "root.c2", "source_task": "earlier"}],
        "direct": {"n_samples": 8, "first_success": None},
        "dag": {"nodes": [node("root", samples=2, deps=("root.c1", "root.c2", "root.c3")),
                          node("root.c1"), node("root.c2"),
                          node("root.c3", samples=4, status="FAILED")]},
        "energy_terms": {"cost": 15.1, "uncertainty": 0.25,
                         "communication": 3, "structure": 4},
        "energy": 22.35,
    })
    r["states"]["transitions"] = [
        {"from": "solo", "to": "decomposition", "reason": "decompose",
         "signal": {"node_id": "root", "depth": 0, "width": 3, "merged": 0}},
        {"from": "decomposition", "to": "compose", "reason": "assemble",
         "signal": {"node_id": "root", "premises": 2}},
    ]
    return r


def allocator_record(task: str = "test", *, successes: int = 1,
                     failures: int = 0) -> dict:
    r = direct_record(task)
    r["allocator"] = {
        "task_id": task, "successes": successes, "failures": failures,
        "p_hat": round((2 + successes) / (4 + successes + failures), 4),
        "node_p_hats": {}, "decisions": [],
    }
    return r


def set_path(record: dict, path: tuple, value) -> None:
    target = record
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value


def test_separates_free_proofs_paid_samples_root_repairs_and_budget():
    r = structural_record()
    before = copy.deepcopy(r)
    s = summarize(validate_records([r]))
    assert r == before
    assert s["repairs"] == ["test"]
    assert s["children"] == 3
    assert s["child_zero_proved"] == 2
    assert s["child_zero_skill"] == 1
    assert s["child_sampled_proved"] == 0
    assert s["child_samples"] == 4
    assert s["root_structural_samples"] == 2
    assert s["root_partial_dependency_samples"] == ["test"]
    assert s["totals"]["structural_samples"] == 6
    assert s["totals"]["non_sample_budget_residual"] == pytest.approx(1.1)
    assert s["totals"]["unit_draw_proxy_minus_budget"] == pytest.approx(1.9)


def test_no_window_labels_invented_from_accumulated_node_samples():
    r = structural_record()
    r["dag"]["nodes"][3]["samples_spent"] = 8
    r["samples"] += 4
    r["budget_spent"] += 4
    r["budget_left"] -= 4
    r["energy_terms"]["cost"] += 4
    r["energy"] += 4
    s = summarize(validate_records([r]))
    assert s["child_sampled_nodes"] == 1
    assert s["child_samples"] == 8
    assert not any("window" in key for key in s)


@pytest.mark.parametrize(("path", "value", "error"), [
    (("samples",), True, "expected integer"),
    (("tokens",), -1, "finite nonnegative"),
    (("tokens",), "12", "expected integer"),
    (("budget_spent",), float("nan"), "finite nonnegative"),
    (("energy",), float("inf"), "finite nonnegative"),
    (("energy",), 99, "inconsistent values"),
    (("outcomes", "A"), 1, "expected boolean"),
    (("outcomes", "D"), False, "inconsistent arm outcomes"),
    (("direct", "first_success"), 1, "stop at first success"),
    (("samples",), 0, "smaller than direct"),
    (("dag",), {"nodes": []}, "empty DAG"),
    (("states", "transitions"), None, "expected array"),
    (("structure",), "error", "unsupported structure"),
])
def test_bad_record_fails_with_location(path, value, error):
    r = direct_record()
    set_path(r, path, value)
    with pytest.raises(AuditError, match=error) as exc:
        validate_records([r], "fixture.json")
    assert "fixture.json[0] (test)" in str(exc.value)


@pytest.mark.parametrize("field", ["tokens", "direct", "dag", "energy_terms", "states"])
def test_missing_required_field_is_not_zero(field):
    r = direct_record()
    del r[field]
    with pytest.raises(AuditError):
        validate_records([r])


@pytest.mark.parametrize("data", [None, {}, [], [None]])
def test_bad_top_level(data):
    with pytest.raises(AuditError):
        validate_records(data)


def test_duplicate_task_and_error_records_are_rejected():
    with pytest.raises(AuditError, match="duplicate task_id"):
        validate_records([direct_record(), direct_record()])
    r = direct_record()
    r["error"] = "failed after unknown partial work"
    with pytest.raises(AuditError, match="error record"):
        validate_records([r])


@pytest.mark.parametrize(("mutation", "error"), [
    ("duplicate", "duplicate node"), ("dangling", "dangling dependency"),
    ("cycle", "cyclic DAG"), ("status", "invalid node status"),
    ("count", "structural sample total"), ("root", "root/outcome mismatch"),
])
def test_invalid_graph(mutation, error):
    r = structural_record()
    nodes = r["dag"]["nodes"]
    if mutation == "duplicate":
        nodes.append(copy.deepcopy(nodes[1]))
    elif mutation == "dangling":
        nodes[0]["deps"].append("missing")
    elif mutation == "cycle":
        nodes[1]["deps"] = ["root"]
    elif mutation == "status":
        nodes[1]["status"] = "MAYBE"
    elif mutation == "count":
        nodes[1]["samples_spent"] = 100
    else:
        nodes[0]["status"] = "FAILED"
    with pytest.raises(AuditError, match=error):
        validate_records([r])


def decision() -> dict:
    return {"node_id": "root", "action": "prune", "p_hat": 0.2,
            "margins": {"prune": 0.0, "decompose": 2.0},
            "reason": "no_negative_margin", "excluded_budget": [],
            "node_count": 1, "budget_left": 16, "width": 4,
            "samples_per_child": 4}


@pytest.mark.parametrize(("path", "value", "error"), [
    (("p_hat",), 1.1, "probability"),
    (("node_count",), 0, "positive"),
    (("width",), "4", "integer"),
    (("margins", "decompose"), -1, "prune despite negative"),
    (("margins", "decompose"), float("nan"), "finite number"),
    (("action",), "decompose", "purchase despite positive"),
])
def test_invalid_decisions(path, value, error):
    r = allocator_record()
    d = decision()
    set_path(d, path, value)
    r["allocator"]["decisions"] = [d]
    with pytest.raises(AuditError, match=error):
        validate_records([r])


def test_snapshot_anomalies_are_reported_not_sorted_or_silently_repaired():
    records = [allocator_record("first", successes=10, failures=40),
               allocator_record("second", successes=1, failures=0)]
    validate_records(records)
    c = chronology(records)
    assert c["checked_deltas"] == 2
    assert len(c["delta_mismatches"]) == 2
    assert c["decreases"][0]["row"] == 2
    assert records[0]["task_id"] == "first"
    assert c["last_snapshot"] == (1, 0)
    assert chronology([direct_record()])["checked_deltas"] == 0


def test_chronological_direct_only_counts():
    records = [allocator_record("first"), allocator_record("second", successes=2)]
    assert chronology(records)["delta_mismatches"] == []


def test_package_formula_boundary_cases_and_logged_example():
    zero = package_terms(0, 4, 4)
    assert zero["expected_samples"] == 16
    assert zero["package_success"] == 0
    assert zero["margin"] == 18
    certain = package_terms(1, 4, 4)
    assert certain["expected_samples"] == 5
    assert certain["margin"] == pytest.approx(-9.8)
    assert package_terms(0.2, 4, 0)["margin"] == 2
    assert package_terms(0.1724, 4, 4)["margin"] == pytest.approx(5.071, abs=0.006)
    with pytest.raises(AuditError):
        package_terms(float("nan"), 4, 4)


def test_json_hashes_exact_bytes_and_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "input.json"
    raw = b'[ {"task_id": "test"} ]\n'
    path.write_bytes(raw)
    data, digest, size = read_json(path)
    assert data == [{"task_id": "test"}]
    assert digest == hashlib.sha256(raw).hexdigest()
    assert size == len(raw)
    path.write_text('{"samples": 1, "samples": 2}', encoding="utf-8")
    with pytest.raises(AuditError, match="duplicate key"):
        read_json(path)
    path.write_text("[truncated", encoding="utf-8")
    with pytest.raises(AuditError):
        read_json(path)


def test_cli_fails_clearly_and_does_not_overwrite_report(tmp_path, capsys):
    output = tmp_path / "report.md"
    output.write_text("keep me", encoding="utf-8")
    assert main(["--root", str(tmp_path), "--output", "report.md"]) == 2
    assert "audit failed:" in capsys.readouterr().err
    assert output.read_text(encoding="utf-8") == "keep me"


@needs_checkpoints
def test_v20_missing_allocator_fails_clearly(monkeypatch):
    from scripts import audit_proving_energy as module

    original = module.read_json

    def missing_allocator(path):
        data, digest, size = original(path)
        if path.name == Path(CHECKPOINTS[1]).name:
            del data[0]["allocator"]
        return data, digest, size

    monkeypatch.setattr(module, "read_json", missing_allocator)
    with pytest.raises(AuditError, match="missing allocator telemetry"):
        audit(ROOT)


@needs_checkpoints
def test_report_exposes_retry_charge_mismatch_without_repricing_history():
    evidence = audit(ROOT)
    totals = evidence["runs"][0]["summary"]["totals"]
    # 141 planner draws versus 84 proposal charges and one 0.1 skill charge.
    assert totals["plan_calls"] == 141
    assert totals["non_sample_budget_residual"] == pytest.approx(84.1)
    assert totals["unit_draw_proxy_minus_budget"] == pytest.approx(56.9)
    assert totals["budget_spent"] == pytest.approx(1626.1)
    report = render_report(evidence)
    assert "one plan unit per proposal, **not per draw**" in report
    assert "| `unit_draw_proxy_minus_budget` | 56.9 | 0 |" in report
    assert "| `budget_spent` | 1,626.1 | 957 |" in report
    assert "not missing tokens or discarded-work cost" in report


@needs_checkpoints
def test_actual_checkpoints_and_report_are_reproducible():
    # Reads local evidence only: never imports experiments or inference modules.
    evidence = audit(ROOT)
    v19, v20 = (run["summary"] for run in evidence["runs"])
    assert v19["n"] == v20["n"] == 244
    assert v19["decomposed"] == 74
    assert len(v19["repairs"]) == 5
    assert v19["children"] == 204
    assert v19["child_status"] == {"PROVED": 92, "FAILED": 105, "PRUNED": 7}
    assert v19["child_zero_proved"] == 89
    assert v19["child_zero_skill"] == 1
    assert v19["child_sampled_proved"] == 3
    assert v19["root_sampled_nodes"] == 39
    assert v19["totals"]["plan_calls"] == 141
    assert v19["totals"]["budget_spent"] == pytest.approx(1626.1)
    assert v20["decompose_refusals"] == 82
    assert v20["decomposed"] == len(v20["repairs"]) == 0
    assert v20["totals"]["samples"] == 957
    assert evidence["runs"][1]["chronology"]["delta_mismatches"] == []
    report = render_report(evidence)
    assert report == render_report(audit(ROOT))
    assert report == (ROOT / "docs/proving_energy_audit.md").read_text(encoding="utf-8")
    assert "does not establish that all refusals were correct" in report
    assert "not a prediction of recoveries" in report
    assert "No total for unknown discarded work" in report
    for name in CHECKPOINTS:
        raw = (ROOT / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() in report
        assert isinstance(json.loads(raw), list)
