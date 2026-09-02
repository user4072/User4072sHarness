"""Compare the two v18 miniF2F planner arms (single-draw vs retry).

v18 runs twice over the same deterministic 18-theorem stratified sample
(``--limit 18 --stratify``): the single-draw planner arm
(``results/v18_minif2f_pilot.json``) and the retry-planner arm
(``results/v18_minif2f_retry.json``, ``--planner-tries 3`` plus the
``stop: ["sorry"]`` rule). Both arms sample at temperature 1.0, so
direct-sample outcomes are stochastic and flips can go both ways; this
report separates the aggregate arms from the per-theorem flips and the
planner-fired subset where the mechanism actually changed.

Arm summaries reuse :func:`experiments.v16_proof_dag.summarize` — the
same summarizer as the arm reports — so every number here matches the
per-arm ``.md`` reports.

Caveat on ``plan_calls``: the single-draw arm counts *proposals* (its
code predates the retry change) while the retry arm counts *draws*;
``tokens`` is the comparable ledger (every draw is charged in both
arms).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# scripts/ is otherwise stdlib-only by convention; this one deliberately
# imports experiments.v16_proof_dag.summarize so ablation numbers can never
# diverge from the arm reports — hence the repo-root bootstrap for direct
# execution.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.v16_proof_dag import summarize


def load_records(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "records" in data:
        data = data["records"]
    return data


def compare(pilot: list[dict], retry: list[dict], k_direct: int) -> dict:
    """Compare two v18 arms; returns summaries, flips and flags.

    The task sets should be identical (the selection is deterministic);
    if they are not, ``task_mismatch`` lists the difference and the
    per-theorem tables cover the intersection only.
    """
    pilot_by_id = {r["task_id"]: r for r in pilot}
    retry_by_id = {r["task_id"]: r for r in retry}
    only_pilot = sorted(set(pilot_by_id) - set(retry_by_id))
    only_retry = sorted(set(retry_by_id) - set(pilot_by_id))

    flips = []
    for task_id in sorted(set(pilot_by_id) & set(retry_by_id)):
        p, r = pilot_by_id[task_id], retry_by_id[task_id]
        pd, rd = bool(p["outcomes"].get("D")), bool(r["outcomes"].get("D"))
        if pd and not rd:
            cls = "retry-loses"
        elif rd and not pd:
            cls = "retry-repairs"
        elif rd and pd:
            cls = "both-proved"
        else:
            cls = "both-failed"
        flips.append(
            {
                "task_id": task_id,
                "pilot": p,
                "retry": r,
                "pilot_D": pd,
                "retry_D": rd,
                "class": cls,
            }
        )

    def planner_fired(rec: dict) -> bool:
        return bool(rec.get("plan_calls"))

    def tokens(records: list[dict]) -> int:
        return sum(r.get("tokens", 0) for r in records)

    fired_pilot = [f["pilot"] for f in flips if planner_fired(f["pilot"])]
    fired_retry = [f["retry"] for f in flips if planner_fired(f["retry"])]
    return {
        "pilot_summary": summarize(pilot, k_direct),
        "retry_summary": summarize(retry, k_direct),
        "task_mismatch": {"only_pilot": only_pilot, "only_retry": only_retry},
        "flips": flips,
        "n_flips": {
            cls: sum(1 for f in flips if f["class"] == cls)
            for cls in ("retry-repairs", "retry-loses", "both-proved", "both-failed")
        },
        "tokens": {
            "pilot": tokens(pilot),
            "retry": tokens(retry),
            "pilot_planner_fired": tokens(fired_pilot),
            "retry_planner_fired": tokens(fired_retry),
        },
        "pilot_planner_fired": summarize(fired_pilot, k_direct) if fired_pilot
        else {"theorems": 0},
        "retry_planner_fired": summarize(fired_retry, k_direct) if fired_retry
        else {"theorems": 0},
    }


_CLS_LABEL = {
    "retry-repairs": "retry-repairs (D: no -> yes)",
    "retry-loses": "retry-loses (D: yes -> no)",
    "both-proved": "both-proved",
    "both-failed": "both-failed",
}


def render_text(result: dict, k_direct: int) -> str:
    p, r = result["pilot_summary"], result["retry_summary"]
    mis = result["task_mismatch"]
    lines = [
        f"v18 planner ablation — single-draw vs retry (K={k_direct})",
        "",
        "ARM SUMMARY",
        f"{'':34s}{'single-draw':>14s}{'retry':>14s}",
    ]
    rows = [
        ("theorems", p["theorems"], r["theorems"], "{:>14}"),
        ("pass@1 (A)", p["pass_at_1"], r["pass_at_1"], "{:>14.3f}"),
        ("pass@K fixed (B)", p["pass_at_k_fixed"], r["pass_at_k_fixed"],
         "{:>14.3f}"),
        ("pass@K adaptive (C)", p["pass_at_k_adaptive"],
         r["pass_at_k_adaptive"], "{:>14.3f}"),
        ("proof DAG (D)", p["pass_at_dag"], r["pass_at_dag"], "{:>14.3f}"),
        ("D repairs over B", p["dag_repairs"], r["dag_repairs"], "{:>14}"),
        ("decomposed", p["decomposed"], r["decomposed"], "{:>14}"),
        ("planner calls*", p["plan_calls"], r["plan_calls"], "{:>14}"),
        ("samples total",
         round(p["avg_samples_total"] * p["theorems"]),
         round(r["avg_samples_total"] * r["theorems"]), "{:>14}"),
        ("tokens total", result["tokens"]["pilot"], result["tokens"]["retry"],
         "{:>14,}"),
    ]
    for label, pv, rv, fmt in rows:
        lines.append(f"{label:34s}{fmt.format(pv)}{fmt.format(rv)}")
    lines += [
        "",
        "* single-draw arm counts proposals, retry arm counts draws;"
        " tokens is the comparable ledger.",
        "",
    ]

    if mis["only_pilot"] or mis["only_retry"]:
        lines += [
            "TASK-SET MISMATCH (A/B covers the intersection only)",
            f"  only in single-draw arm: {mis['only_pilot']}",
            f"  only in retry arm:       {mis['only_retry']}",
            "",
        ]

    fp, fr = result["pilot_planner_fired"], result["retry_planner_fired"]
    lines += ["PLANNER-FIRED SUBSET (plan_calls > 0)"]
    if fp["theorems"] or fr["theorems"]:
        lines += [
            f"{'':34s}{'single-draw':>14s}{'retry':>14s}",
            f"{'theorems':34s}{fp['theorems']:>14}{fr['theorems']:>14}",
        ]
        if fp["theorems"]:
            lines.append(
                f"{'D rate':34s}{fp['pass_at_dag']:>14.3f}"
                + (f"{fr['pass_at_dag']:>14.3f}" if fr["theorems"] else
                   f"{'n/a':>14s}")
            )
        elif fr["theorems"]:
            lines.append(
                f"{'D rate':34s}{'n/a':>14s}{fr['pass_at_dag']:>14.3f}"
            )
        lines += [
            f"{'tokens':34s}"
            f"{result['tokens']['pilot_planner_fired']:>14,}"
            f"{result['tokens']['retry_planner_fired']:>14,}",
            "",
        ]

    lines += ["PER-THEOREM (D outcome, samples s, tokens t)"]
    for f in result["flips"]:
        p_rec, r_rec = f["pilot"], f["retry"]
        lines.append(
            f"  [{_CLS_LABEL[f['class']]}] {f['task_id']}\n"
            f"      single-draw: D={'Y' if f['pilot_D'] else 'n'} "
            f"s={p_rec.get('samples', 0)} t={p_rec.get('tokens', 0):,}\n"
            f"      retry:       D={'Y' if f['retry_D'] else 'n'} "
            f"s={r_rec.get('samples', 0)} t={r_rec.get('tokens', 0):,}"
        )
    lines += [
        "",
        "Both arms sample at temperature 1.0: direct-sample outcomes are",
        "stochastic, so flips can go both ways; the planner-fired subset",
        "is where the retry mechanism actually changed the protocol.",
    ]
    return "\n".join(lines) + "\n"


def render_md(result: dict, k_direct: int) -> str:
    """A paste-ready markdown block for the paper's ablation section."""
    p, r = result["pilot_summary"], result["retry_summary"]
    n = result["n_flips"]
    md = [
        f"### Planner ablation (v18, miniF2F-18, K={k_direct})",
        "",
        "| arm | theorems | A | B | C | D | D-repairs | tokens |",
        "|---|---|---|---|---|---|---|---|",
        f"| single-draw planner | {p['theorems']} | {p['pass_at_1']:.3f}"
        f" | {p['pass_at_k_fixed']:.3f} | {p['pass_at_k_adaptive']:.3f}"
        f" | {p['pass_at_dag']:.3f} | {p['dag_repairs']}"
        f" | {result['tokens']['pilot']:,} |",
        f"| retry planner (tries=3, stop=sorry) | {r['theorems']}"
        f" | {r['pass_at_1']:.3f} | {r['pass_at_k_fixed']:.3f}"
        f" | {r['pass_at_k_adaptive']:.3f} | {r['pass_at_dag']:.3f}"
        f" | {r['dag_repairs']} | {result['tokens']['retry']:,} |",
        "",
        f"Per-theorem flips: {n['retry-repairs']} retry-repairs,"
        f" {n['retry-loses']} retry-loses, {n['both-proved']} both-proved,"
        f" {n['both-failed']} both-failed. Both arms sample at"
        " temperature 1.0, so direct-sample outcomes are stochastic;",
        " the planner-fired subset is where the mechanism changed.",
        "",
    ]
    md += [
        "| theorem | single-draw D | retry D | single-draw tokens | retry tokens |",
        "|---|---|---|---|---|",
    ]
    for f in result["flips"]:
        md.append(
            f"| `{f['task_id']}` | {'yes' if f['pilot_D'] else 'no'}"
            f" | {'yes' if f['retry_D'] else 'no'}"
            f" | {f['pilot'].get('tokens', 0):,} | {f['retry'].get('tokens', 0):,} |"
        )
    return "\n".join(md) + "\n"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", default="results/v18_minif2f_pilot.json")
    parser.add_argument("--retry", default="results/v18_minif2f_retry.json")
    parser.add_argument("--k-direct", type=int, default=8)
    parser.add_argument(
        "--md", default=None,
        help="also write a paste-ready markdown ablation block here",
    )
    args = parser.parse_args()

    retry_path = Path(args.retry)
    if not retry_path.exists():
        print(
            f"retry arm not found at {retry_path} — the chain has not run "
            "yet; only the single-draw arm exists"
        )
        return 1
    result = compare(
        load_records(args.pilot), load_records(args.retry), args.k_direct
    )
    text = render_text(result, args.k_direct)
    print(text)
    if args.md:
        Path(args.md).write_text(render_md(result, args.k_direct),
                                encoding="utf-8")
        print(f"markdown block written to {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
