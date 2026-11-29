"""Analyze v19 chain checkpoints (full / nolib / nofb).

Computes the v19 analysis plan (docs/skill_reuse_design.md section 5): the
headline paired B-vs-D comparison at 244 with an exact McNemar test,
the H3 first/second-half learning split, H4 reuse counts and reuse
distances, H5 per-family path distributions, the H8-lite feedback
ablation against v19-nofb (and the reuse ablation against v19-nolib),
dpskcot protocol telemetry, library growth, energy, and full cost
accounting.

Source-of-truth rules:

- Error records (transport failures mid-run) are excluded from every
  outcome statistic and reported as coverage; they are re-run by the
  chain's resume logic.
- Mechanism counts come from per-record fields (``skill_reuses``,
  ``feedback_uses``, ``plan_calls``); the counters sidecar is used only
  for engine-internal telemetry (parse rates) and the library growth
  curve, which have no per-record equivalent.
- Arms reuse :func:`experiments.proof_dag.summarize` so numbers
  match the per-arm reports exactly.
- ``partial`` is true while any loaded run still has error records or
  fewer records than its expected size; the paper splice refuses
  partial analyses.

Run from the repo root:

    .venv/Scripts/python.exe scripts/analyze_skill_reuse.py \\
        --full results/v19_minif2f_full_Goedel-Prover-V2-8B.Q8_0.json \\
        [--nolib results/v19_minif2f_nolib_Goedel-Prover-V2-8B.Q8_0.json] \\
        [--nofb results/v19_minif2f_nofb_Goedel-Prover-V2-8B.Q8_0.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

# scripts/ is stdlib-only by convention; this one deliberately imports
# experiments.proof_dag.summarize (arm numbers must never diverge
# from the arm reports) and experiments.benchmarks.minif2f (canonical
# dataset order for halves and reuse distances) - hence the repo-root
# bootstrap for direct execution.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.benchmarks.minif2f import load_minif2f
from experiments.proof_dag import summarize


def load_records(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "records" in data:
        data = data["records"]
    return data


def load_counters(path: str | Path) -> dict:
    """Load the ``<stem>.counters.json`` sidecar if present."""
    p = Path(path)
    counters = p.with_name(p.stem + ".counters.json")
    if counters.exists():
        return json.loads(counters.read_text(encoding="utf-8"))
    return {}


def split_real(records: list[dict]) -> tuple[list[dict], list[dict]]:
    real = [r for r in records if r and not r.get("error")]
    errors = [r for r in records if r and r.get("error")]
    return real, errors


def exact_mcnemar(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1))
    return min(1.0, 2.0 * tail / (2.0**n))


def paired_bd(real: list[dict]) -> dict:
    both = only_d = only_b = neither = 0
    for r in real:
        b = bool(r["outcomes"].get("B"))
        d = bool(r["outcomes"].get("D"))
        if b and d:
            both += 1
        elif d:
            only_d += 1
        elif b:
            only_b += 1
        else:
            neither += 1
    return {
        "both": both,
        "only_d_repairs": only_d,
        "only_b_breaks": only_b,
        "neither": neither,
        "mcnemar_p": round(exact_mcnemar(only_b, only_d), 4),
    }


def halves(real: list[dict], order: dict[str, int], expected: int) -> dict:
    """H3: first-half vs second-half by canonical dataset position."""
    cut = expected // 2
    out = {}
    for name, lo, hi in (("first", 0, cut), ("second", cut, expected)):
        part = [
            r
            for r in real
            if r["task_id"] in order and lo <= order[r["task_id"]] < hi
        ]
        if not part:
            out[name] = {"n": 0}
            continue
        d = sum(1 for r in part if r["outcomes"].get("D"))
        out[name] = {
            "n": len(part),
            "d_proved": d,
            "d_rate": round(d / len(part), 4),
            "mean_tokens": round(
                sum(r["tokens"] for r in part) / len(part), 1
            ),
            "skill_reuses": sum(r.get("skill_reuses", 0) for r in part),
            "feedback_uses": sum(r.get("feedback_uses", 0) for r in part),
            "library_hits": sum(r.get("library_hits", 0) for r in part),
        }
    return out


def reuse_analysis(real: list[dict], order: dict[str, int]) -> dict:
    """H4: node-level reuses, root hits, and reuse distances."""
    distances: list[int] = []
    sources = 0
    for r in real:
        for src in r.get("skill_sources") or []:
            sources += 1
            # str form: a bare task id; dict form: the harness records
            # {"node": ..., "source_task": ...} (see _try_node_skill)
            src_id = (
                src
                if isinstance(src, str)
                else (src.get("source_task") or src.get("task_id"))
            )
            if src_id and src_id in order and r["task_id"] in order:
                distances.append(abs(order[src_id] - order[r["task_id"]]))
                distances.append(
                    abs(order[src_id] - order[r["task_id"]])
                )
    return {
        "node_reuses": sum(r.get("skill_reuses", 0) for r in real),
        "root_skill_hits": sum(1 for r in real if r.get("skill_hit")),
        "library_hits": sum(r.get("library_hits", 0) for r in real),
        "skill_source_refs": sources,
        "reuse_distances": sorted(distances),
        "mean_distance": round(sum(distances) / len(distances), 2)
        if distances
        else None,
    }


def family_paths(real: list[dict]) -> dict:
    """H5: per miniF2F family - outcome, structure, and path mix."""
    out: dict[str, dict] = {}
    for domain in sorted({r.get("domain", "?") for r in real}):
        part = [r for r in real if r.get("domain", "?") == domain]
        d = sum(1 for r in part if r["outcomes"].get("D"))
        paths = Counter(
            " -> ".join((r.get("states") or {}).get("path") or ["?"])
            for r in part
        )
        reasons = Counter(
            (r.get("states") or {}).get("resolve_reason") or "?"
            for r in part
        )
        out[domain] = {
            "n": len(part),
            "d_proved": d,
            "d_rate": round(d / len(part), 4) if part else 0.0,
            "structures": dict(
                Counter(r.get("structure", "?") for r in part)
            ),
            "resolve_reasons": dict(reasons),
            "top_paths": paths.most_common(3),
            "mean_tokens": round(
                sum(r["tokens"] for r in part) / len(part), 1
            )
            if part
            else 0.0,
        }
    return out


def feedback_within(real: list[dict]) -> dict:
    """H8-lite (descriptive): records where the digest fired.

    Selection is confounded - feedback only fires after a failed
    sample, so fb>0 records skew hard - this is a description of where
    the mechanism spends, not a causal estimate; the causal read is
    the nofb ablation.
    """
    fb = [r for r in real if r.get("feedback_uses", 0) > 0]
    nofb = [r for r in real if not r.get("feedback_uses", 0)]

    def stats(part: list[dict]) -> dict:
        if not part:
            return {"n": 0}
        d = sum(1 for r in part if r["outcomes"].get("D"))
        return {
            "n": len(part),
            "d_rate": round(d / len(part), 4),
            "mean_samples": round(
                sum(r.get("samples", 0) for r in part) / len(part), 2
            ),
            "mean_tokens": round(
                sum(r["tokens"] for r in part) / len(part), 1
            ),
            "mean_feedback_uses": round(
                sum(r.get("feedback_uses", 0) for r in part) / len(part), 2
            ),
        }

    return {
        "note": "descriptive; fb>0 requires a prior failed sample (selection confound); causal estimate is the nofb ablation",
        "with_feedback": stats(fb),
        "without_feedback": stats(nofb),
    }


def telemetry(counters: dict) -> dict:
    prove = counters.get("prove_calls", 0)
    block = counters.get("block_found", 0)
    header = counters.get("header_found", 0)
    growth = counters.get("library_growth") or {}
    curve = [entry.get("size") for entry in growth.values()]
    step = max(1, len(curve) // 12)
    return {
        "note": "engine-internal cumulative attempt counters from the sidecar; failed transport attempts count too (a crash window inflates the denominator, e.g. nofb carries 100 dead attempts)",
        "prove_calls": prove,
        "block_rate": round(block / prove, 4) if prove else None,
        "header_rate": round(header / prove, 4) if prove else None,
        "multi_decl": counters.get("multi_decl", 0),
        "library_final_size": counters.get("library_size", len(growth)),
        "library_growth_points": len(curve),
        "library_growth_curve_sampled": curve[::step][:12],
    }


def energy_stats(real: list[dict]) -> dict:
    vals = [
        r["energy"]
        for r in real
        if isinstance(r.get("energy"), (int, float))
    ]
    terms: Counter = Counter()
    for r in real:
        for key, value in (r.get("energy_terms") or {}).items():
            if isinstance(value, (int, float)):
                terms[key] += value
    return {
        "total": round(sum(vals), 1) if vals else 0.0,
        "mean": round(sum(vals) / len(vals), 3) if vals else 0.0,
        "terms_total": dict(terms),
    }


def cost(real: list[dict]) -> dict:
    total = sum(r["tokens"] for r in real)
    proved = [r for r in real if r["outcomes"].get("D")]
    return {
        "tokens_total": total,
        "tokens_per_proved": round(total / len(proved), 1) if proved else None,
        "samples_total": sum(r.get("samples", 0) for r in real),
        "mean_budget_spent": round(
            sum(r.get("budget_spent", 0) for r in real) / len(real), 2
        )
        if real
        else 0.0,
    }


def coverage(records: list[dict], expected: int) -> dict:
    real, errors = split_real(records)
    return {
        "n_records": len(records),
        "n_real": len(real),
        "n_error": len(errors),
        "expected": expected,
        "complete": len(real) == expected and not errors,
    }


def run_block(
    path: str,
    records: list[dict],
    order: dict[str, int],
    expected: int,
    k_direct: int,
) -> dict:
    real, _errors = split_real(records)
    block = {
        "path": str(path),
        "coverage": coverage(records, expected),
        "arms": summarize(real, k_direct) if real else {"theorems": 0},
        "paired_bd": paired_bd(real),
        "reuse": reuse_analysis(real, order),
        "families": family_paths(real),
        "feedback": feedback_within(real),
        "telemetry": telemetry(load_counters(path)),
        "energy": energy_stats(real),
        "cost": cost(real),
    }
    if order:
        block["halves"] = halves(real, order, expected)
    return block


def paired_ablation(
    full: list[dict], abl: list[dict], label: str
) -> dict:
    """Paired comparison on shared task_ids (real records only)."""
    full_real, _ = split_real(full)
    abl_real, _ = split_real(abl)
    full_by = {r["task_id"]: r for r in full_real}
    abl_by = {r["task_id"]: r for r in abl_real}
    shared = sorted(set(full_by) & set(abl_by))
    both = only_full = only_abl = neither = 0
    tokens_full = tokens_abl = 0
    for task_id in shared:
        f, a = full_by[task_id], abl_by[task_id]
        fd, ad = bool(f["outcomes"].get("D")), bool(a["outcomes"].get("D"))
        if fd and ad:
            both += 1
        elif fd:
            only_full += 1
        elif ad:
            only_abl += 1
        else:
            neither += 1
        tokens_full += f["tokens"]
        tokens_abl += a["tokens"]
    return {
        "label": label,
        "n_shared": len(shared),
        "full_d": both + only_full,
        "abl_d": both + only_abl,
        "both": both,
        "only_full": only_full,
        "only_abl": only_abl,
        "neither": neither,
        "mcnemar_p": round(exact_mcnemar(only_full, only_abl), 4),
        "tokens_full": tokens_full,
        "tokens_abl": tokens_abl,
    }


def render(result: dict) -> str:
    lines: list[str] = []

    def cov_line(name: str, block: dict) -> None:
        cov = block["coverage"]
        state = "COMPLETE" if cov["complete"] else "PARTIAL"
        lines.append(
            f"## {name}: {cov['n_real']}/{cov['expected']} real, "
            f"{cov['n_error']} error records - {state}"
        )

    def arm_line(block: dict) -> None:
        a = block["arms"]
        if a.get("theorems", 0) == 0:
            lines.append("  (no real records yet)")
            return
        lines.append(
            f"  A={a['pass_at_1']} B={a['pass_at_k_fixed']} "
            f"C={a['pass_at_k_adaptive']} D={a['pass_at_dag']} "
            f"(dag_repairs={a['dag_repairs']}, "
            f"decomposed={a['decomposed']}, plan_calls={a['plan_calls']})"
        )
        p = block["paired_bd"]
        lines.append(
            f"  paired B-vs-D: both={p['both']} repairs={p['only_d_repairs']} "
            f"breaks={p['only_b_breaks']} neither={p['neither']} "
            f"(exact McNemar p={p['mcnemar_p']})"
        )

    for name in ("full", "nolib", "nofb"):
        block = result.get(name)
        if not block:
            continue
        cov_line(name, block)
        arm_line(block)
        u = block["reuse"]
        lines.append(
            f"  reuse: node={u['node_reuses']} root_hits={u['root_skill_hits']} "
            f"library_hits={u['library_hits']} "
            f"distances={u['reuse_distances'] or 'n/a'}"
        )
        fb = block["feedback"]["with_feedback"]
        lines.append(
            f"  feedback: fired on {fb.get('n', 0)} records "
            f"(d_rate={fb.get('d_rate', '-')}, "
            f"mean_samples={fb.get('mean_samples', '-')})"
        )
        c = block["cost"]
        lines.append(
            f"  cost: tokens={c['tokens_total']} "
            f"({c['tokens_per_proved']}/proved) "
            f"samples={c['samples_total']}"
        )
        t = block["telemetry"]
        lines.append(
            f"  telemetry: prove_calls={t['prove_calls']} "
            f"block_rate={t['block_rate']} header_rate={t['header_rate']} "
            f"library_size={t['library_final_size']}"
        )
        lines.append("")

    for label, abl in result.get("ablations", {}).items():
        lines.append(f"## ablation {label}")
        lines.append(
            f"  shared={abl['n_shared']} full D={abl['full_d']} "
            f"abl D={abl['abl_d']} | only_full={abl['only_full']} "
            f"only_abl={abl['only_abl']} both={abl['both']} "
            f"(McNemar p={abl['mcnemar_p']})"
        )
        lines.append(
            f"  tokens: full={abl['tokens_full']} abl={abl['tokens_abl']}"
        )
        lines.append("")

    lines.append(f"partial: {result['partial']}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", required=True)
    parser.add_argument("--nolib", default=None)
    parser.add_argument("--nofb", default=None)
    parser.add_argument("--abl-size", type=int, default=100)
    parser.add_argument("--k-direct", type=int, default=8)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    try:
        tasks = load_minif2f(limit=None)
        order = {t.task_id: i for i, t in enumerate(tasks)}
        expected_full = len(tasks)
    except Exception as exc:  # no cache / no network: degrade honestly
        print(f"minif2f order unavailable ({exc}); halves/distances omitted")
        order = {}
        expected_full = 0

    full_records = load_records(args.full)
    if not expected_full:
        expected_full = len(full_records)

    result: dict = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "k_direct": args.k_direct,
        "full": run_block(
            args.full, full_records, order, expected_full, args.k_direct
        ),
    }
    partial = not result["full"]["coverage"]["complete"]

    ablations: dict[str, dict] = {}
    for key, label in (("nolib", "skill reuse OFF"), ("nofb", "feedback OFF")):
        path = getattr(args, key)
        if not path or not Path(path).exists():
            continue
        records = load_records(path)
        result[key] = run_block(
            path, records, order, args.abl_size, args.k_direct
        )
        partial = partial or not result[key]["coverage"]["complete"]
        ablations[key] = paired_ablation(full_records, records, label)
    if ablations:
        result["ablations"] = ablations

    result["partial"] = partial

    out = Path(args.json_out) if args.json_out else (
        Path(args.full).with_name(Path(args.full).stem + "_analysis.json")
    )
    out.write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    print(render(result))
    print(f"analysis written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
