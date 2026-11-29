"""v23 analysis: B (pass@8) vs D (proof DAG) vs S (kernel salvage).

Builds the comparable table the paper needs.  S is B plus the
kernel-guided salvage of already-drawn completions, so its inference
cost is *identical* to B: no new model draws, only kernel checks on
drafts that were already paid for.  Every acceptance is a whole-
declaration kernel check against the original statement.

    python -m experiments.v23_analyze
    python -m experiments.v23_analyze --audit results/v23_recovery_audit.json

Writes ``results/v23_analysis.md`` and prints the same report.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def load(path: str) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_table(
    names: list[str],
    arm_a: dict[str, bool],
    arm_b: dict[str, bool],
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    a_only = [n for n in names if arm_a[n] and not arm_b[n]]
    b_only = [n for n in names if arm_b[n] and not arm_a[n]]
    both = [n for n in names if arm_a[n] and arm_b[n]]
    neither = [n for n in names if not arm_a[n] and not arm_b[n]]
    return {
        "a_only": a_only,
        "b_only": b_only,
        "both": both,
        "neither": neither,
        "p": mcnemar_exact(len(a_only), len(b_only)),
        "label": f"{label_b} vs {label_a}",
    }


def formalmath_section(
    v15: list[dict], v16: list[dict], salvage: list[dict]
) -> list[str]:
    """B and S are paired within the v15 stream; D is a separate run.

    v15 and v16 sampled their own direct streams (v16 replayed *its* stream
    when comparing D to B, but that stream is not the one stored in v15),
    so only B-vs-S is a paired test. D enters descriptively.
    """
    v15_by = {r["task_id"]: r for r in v15}
    v16_by = {r["task_id"]: r for r in v16}
    sal_by = {r["task_id"]: r for r in salvage}
    names = [r["task_id"] for r in v15 if r["task_id"] in sal_by]

    B = {n: v15_by[n]["first_success"] is not None for n in names}
    S = {n: B[n] or bool(sal_by[n]["salvaged"]) for n in names}
    D = {
        n: bool(v16_by[n]["outcomes"]["D"]) for n in names if n in v16_by
    }

    lines = ["## FormalMATH-Lite (easy, n=%d)" % len(names), ""]
    lines.append(
        f"- B (pass@8, v15 stream): {sum(B.values())}/{len(names)}"
    )
    lines.append(
        f"- S = B + kernel salvage of the *same* stored draws: "
        f"{sum(S.values())}/{len(names)}"
    )
    if D:
        lines.append(
            f"- D (proof DAG, v16, separate stream): "
            f"{sum(D.values())}/{len(D)} (descriptive only)"
        )
    lines.append("")

    lines.append("| comparison | a only | b only | McNemar p |")
    lines.append("| --- | ---: | ---: | ---: |")
    t = paired_table(names, B, S, "B", "S")
    lines.append(
        f"| B vs S | {len(t['a_only'])} | {len(t['b_only'])} | {t['p']:.4f} |"
    )
    lines.append("")

    newly = [n for n in names if S[n] and not B[n]]
    lost = [n for n in names if B[n] and not S[n]]
    if newly:
        lines.append("### Theorems salvaged beyond pass@8")
        lines.append("")
        lines.append(
            "| theorem | baseline draws | salvage strategy | checks "
            "| fills | D (v16) | v16 samples |"
        )
        lines.append("| --- | ---: | --- | ---: | --- | --- | ---: |")
        for n in newly:
            row = sal_by[n]
            hit = next((s for s in row["samples"] if s.get("verified")), {})
            fills = hit.get("fills") or []
            fill_text = "; ".join(
                f"`{f.get('source', '?')}` {f.get('tactic', '')}".strip()
                for f in fills[:3]
            ) or "-"
            v16row = v16_by.get(n)
            if v16row is None:
                d_cell, s_cell = "-", "-"
            else:
                d_cell = str(int(bool(v16row["outcomes"]["D"])))
                s_cell = str(v16row.get("samples", 0))
            lines.append(
                f"| {row['theorem_name']} | {len(row['samples'])} "
                f"| {hit.get('strategy', '-')} "
                f"| {hit.get('checks', 0)} "
                f"| {fill_text} "
                f"| {d_cell} | {s_cell} |"
            )
        lines.append("")
    if lost:
        lines.append(f"Lost relative to B: {lost}")
        lines.append("")

    # Per-sample recovery rates: what fraction of stored, unverified
    # drafts becomes a proof under the kernel-guided fill.
    samples = [s for r in salvage for s in r["samples"]]
    tried = samples
    verified = [s for s in samples if s.get("verified")]
    by_strategy: dict[str, list[int]] = {}
    for s in verified:
        key = s.get("strategy", "direct")
        by_strategy.setdefault(key, []).append(1)
    lines.append("### Per-draft recovery (stored, unverified drafts only)")
    lines.append("")
    lines.append(f"- drafts re-checked: {len(tried)}")
    lines.append(
        f"- drafts that become kernel-accepted proofs: {len(verified)} "
        f"({100 * len(verified) / max(1, len(tried)):.1f}%)"
    )
    for key, hits in sorted(by_strategy.items()):
        lines.append(f"  - strategy `{key}`: {len(hits)}")
    checks = sum(s.get("checks", 0) for s in samples)
    lines.append(f"- kernel checks spent: {checks}; model draws spent: 0")
    lines.append("")

    # Where the gains sit: was D also stuck on these?  This is the
    # interesting cell — salvage succeeds where the structure machinery
    # could not, at zero draw cost.  Descriptive: streams differ.
    structure_missed = [n for n in newly if n in D and not D[n]]
    lines.append(
        f"- salvaged theorems that D also missed: {len(structure_missed)}"
        f"/{len(newly)}"
    )
    lines.append("")
    return lines


def audit_section(audit: list[dict]) -> list[str]:
    records = [r for r in audit if not r.get("error")]
    n = len(records)
    if not n:
        return ["## miniF2F recovery audit", "", "no records.", ""]
    counts = {
        "strict": sum(1 for r in records if r["strict"]),
        "tolerant": sum(1 for r in records if r["tolerant"]),
        "prefix": sum(1 for r in records if r["prefix"]),
        "repair": sum(1 for r in records if r["repair"]["verified"]),
        "final": sum(1 for r in records if r["final"]),
    }
    samples = [s for r in records for s in r["samples"]]
    blocks = [s for s in samples if s["block"]]
    header = [s for s in blocks if s["header"]]
    recovered = [s for s in samples if s["tolerant"] and not s["strict"]]
    alpha = [s for s in samples if s.get("alpha_same") and s["block_compiles"]]
    drift = [
        s for s in samples if s["block_compiles"] and not s.get("alpha_same")
    ]
    lines = [f"## miniF2F recovery audit (n={n} theorems)", ""]
    lines.append("| arm | theorems |")
    lines.append("| --- | ---: |")
    lines.append(f"| strict splice | {counts['strict']} |")
    lines.append(f"| tolerant splice | {counts['tolerant']} |")
    lines.append(f"| prefix truncation | {counts['prefix']} |")
    lines.append(f"| skeleton repair | {counts['repair']} |")
    lines.append(f"| final (any) | {counts['final']} |")
    lines.append("")
    lines.append(
        f"- draws: {len(samples)}; code blocks: {len(blocks)} "
        f"({100 * len(blocks) / max(1, len(samples)):.0f}%); "
        f"header reproduced: {len(header)}; "
        f"tolerant-only recoveries: {len(recovered)}"
    )
    lines.append(
        f"- discarded blocks that compile standalone but restate the "
        f"proposition (alpha_same): {len(alpha)}; genuine drift: {len(drift)}"
    )
    lines.append("")
    lines.append("| comparison | a only | b only | McNemar p |")
    lines.append("| --- | ---: | ---: | ---: |")
    for label, key in [("tolerant", "tolerant"), ("prefix", "prefix"),
                       ("final", "final")]:
        a = sum(1 for r in records if r[key] and not r["strict"])
        b = sum(1 for r in records if r["strict"] and not r[key])
        lines.append(f"| strict vs {label} | {b} | {a} | {mcnemar_exact(a, b):.4f} |")
    lines.append("")
    total_tokens = sum(s.get("tokens", 0) for s in samples)
    lines.append(
        f"- tokens: {total_tokens}; mean latency "
        f"{sum(s.get('latency_s', 0) for s in samples) / max(1, len(samples)):.0f}s"
    )
    lines.append("")
    return lines


def medium_section(
    v15: list[dict], salvage: list[dict], hammer: list[dict] | None
) -> list[str]:
    v15_by = {r["task_id"]: r for r in v15}
    sal_by = {r["task_id"]: r for r in salvage}
    names = [r["task_id"] for r in v15 if r["task_id"] in sal_by]
    if not names:
        return []
    B = {n: v15_by[n]["first_success"] is not None for n in names}
    S = {n: B[n] or bool(sal_by[n]["salvaged"]) for n in names}
    lines = [f"## FormalMATH-Lite (medium, n={len(names)})", ""]
    lines.append(f"- B (pass@8): {sum(B.values())}/{len(names)}")
    lines.append(
        f"- S = B + salvage: {sum(S.values())}/{len(names)}"
    )
    t = paired_table(names, B, S, "B", "S")
    lines.append(
        f"- B vs S: {len(t['b_only'])} gained, {len(t['a_only'])} lost, "
        f"exact McNemar p={t['p']:.4f}"
    )
    if hammer is not None:
        bare = sum(
            1 for r in hammer
            if r.get("bare_solved") and r["theorem_name"] in {
                sal_by[n]["theorem_name"] for n in names})
        lines.append(
            f"- of the salvaged theorems, {bare} are closed by the same "
            f"portfolio from a bare `sorry` (no draft)"
        )
    lines.append("")
    return lines


def floor_section(
    easy: list[dict] | None, medium: list[dict] | None,
    minif2f: list[dict] | None,
) -> list[str]:
    """The bare-goal portfolio baseline on the theorems each arm missed."""
    lines = ["## The finishing floor (bare goal, no model draft)", ""]
    lines.append("| benchmark | misses probed | closed | checks | rate |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for name, rows in [
        ("FormalMATH easy", easy),
        ("FormalMATH medium", medium),
        ("miniF2F", minif2f),
    ]:
        if not rows:
            continue
        n = len(rows)
        s = sum(1 for r in rows if r.get("solved") or r.get("bare_solved"))
        c = sum(r.get("checks", 0) + r.get("bare_checks", 0) for r in rows)
        lines.append(f"| {name} | {n} | {s} | {c} | {100 * s / n:.1f}% |")
    lines.append("")
    return lines


def minif2f_section(
    v19: list[dict], floor: list[dict] | None
) -> list[str]:
    by = {r["theorem_name"]: r for r in v19}
    n = len(v19)
    B = sum(1 for r in v19 if r["outcomes"]["B"])
    D = sum(1 for r in v19 if r["outcomes"]["D"])
    lines = [f"## miniF2F (n={n}, official chat protocol)", ""]
    lines.append(f"- B: {B}/{n}; D: {D}/{n}")
    if floor:
        hits = [r["theorem_name"] for r in floor if r.get("solved")]
        fresh = [h for h in hits if not by[h]["outcomes"]["D"]]
        lines.append(
            f"- floor closes {len(hits)} of the {len(floor)} B-missed "
            f"theorems: {', '.join(hits) or '-'}"
        )
        lines.append(
            f"- floor adds {len(fresh)} beyond D; union "
            f"{D + len(fresh)}/{n}"
        )
    lines.append("")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v15", default="results/v15_formalmath_easy_full.json")
    parser.add_argument("--v16", default="results/v16_proofdag_easy_full.json")
    parser.add_argument("--salvage", default="results/v23_formalmath_salvage.json")
    parser.add_argument(
        "--medium", default="results/v23_formalmath_medium_salvage.json")
    parser.add_argument("--hammer", default="results/v23_hammer_probe.json")
    parser.add_argument("--audit", default="results/v23_recovery_audit.json")
    parser.add_argument("--output", default="results/v23_analysis.md")
    args = parser.parse_args()

    lines = ["# v23 analysis", ""]
    if Path(args.salvage).exists():
        lines += formalmath_section(
            load(args.v15), load(args.v16), load(args.salvage)
        )
    else:
        lines += ["## FormalMATH", "", "salvage results not available yet.", ""]
    if Path(args.medium).exists():
        lines += medium_section(
            load("results/v15_formalmath_medium40.json"),
            load(args.medium), None,
        )
    lines += floor_section(
        load("results/v23_hammer_control.json")
        if Path("results/v23_hammer_control.json").exists() else None,
        load("results/v23_portfolio_fm_medium.json")
        if Path("results/v23_portfolio_fm_medium.json").exists() else None,
        load("results/v23_portfolio_minif2f.json")
        if Path("results/v23_portfolio_minif2f.json").exists() else None,
    )
    if Path("results/v19_minif2f_full_Goedel-Prover-V2-8B.Q8_0.json").exists():
        lines += minif2f_section(
            load("results/v19_minif2f_full_Goedel-Prover-V2-8B.Q8_0.json"),
            load("results/v23_portfolio_minif2f.json")
            if Path("results/v23_portfolio_minif2f.json").exists() else None,
        )
    if args.audit and Path(args.audit).exists():
        lines += audit_section(load(args.audit))
    else:
        lines += ["## miniF2F recovery audit", "", "audit not available yet.", ""]

    report = "\n".join(lines)
    Path(args.output).write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
