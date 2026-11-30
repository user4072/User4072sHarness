"""Evaluation and reporting for benchmark runs (v13).

Turns raw per-task rows into evidence the harness advantage can be
demonstrated with: a paired analysis (per task, did the harness repair or
break the one-shot answer?) plus a Markdown report suitable for pasting
into a writeup.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from math import comb
from typing import Any

ONE_SHOT = "A: one-shot"

def mcnemar_exact(fixed: int, broke: int) -> float:
    """Exact two-sided McNemar test on the discordant paired outcomes.

    Under the null hypothesis the harness is equally likely to repair a
    one-shot error as to break a one-shot success, so the number of repairs
    among the ``fixed + broke`` discordant pairs is Binomial(n, 0.5). The
    two-sided p-value is twice the smaller tail, capped at 1.0. Zero
    discordant pairs carry no evidence and return 1.0.
    """
    n = fixed + broke
    if n == 0:
        return 1.0
    k = min(fixed, broke)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def paired_analysis(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Pair every harness baseline against the one-shot baseline per task.

    Returns, per non-one-shot baseline, the four outcome buckets plus the
    derived rates:

        fixed        one-shot wrong, harness right
        broke        one-shot right, harness wrong
        both_right   both solved it
        both_wrong   neither solved it
        repair_rate      fixed / one-shot errors
        regression_rate  broke / one-shot successes
        accuracy_delta   harness accuracy - one-shot accuracy
        cost_delta       avg harness cost - avg one-shot cost
    """
    by_task: dict[str, dict[str, dict]] = {}
    for row in rows:
        by_task.setdefault(row["task_id"], {})[row["baseline"]] = row

    analysis: dict[str, dict[str, float]] = {}
    baselines = sorted({row["baseline"] for row in rows})
    for name in baselines:
        if name == ONE_SHOT:
            continue
        fixed = broken = both_right = both_wrong = 0
        cost_a = cost_x = 0.0
        pairs = 0
        for runs in by_task.values():
            a = runs.get(ONE_SHOT)
            x = runs.get(name)
            if a is None or x is None:
                continue
            # Endpoint failures (after all engine retries) are not harness
            # outcomes; excluding them keeps repair/break rates honest.
            if a.get("error") or x.get("error"):
                continue
            pairs += 1
            cost_a += a["cost"]
            cost_x += x["cost"]
            if a["quality"] >= 1.0 and x["quality"] >= 1.0:
                both_right += 1
            elif a["quality"] >= 1.0:
                broken += 1
            elif x["quality"] >= 1.0:
                fixed += 1
            else:
                both_wrong += 1
        a_right = both_right + broken
        a_wrong = both_wrong + fixed
        analysis[name] = {
            "pairs": pairs,
            "fixed": fixed,
            "broke": broken,
            "both_right": both_right,
            "both_wrong": both_wrong,
            "accuracy_a": a_right / pairs if pairs else 0.0,
            "accuracy_x": (both_right + fixed) / pairs if pairs else 0.0,
            "accuracy_delta": (fixed - broken) / pairs if pairs else 0.0,
            "repair_rate": fixed / a_wrong if a_wrong else 0.0,
            "regression_rate": broken / a_right if a_right else 0.0,
            "avg_cost_a": cost_a / pairs if pairs else 0.0,
            "avg_cost_x": cost_x / pairs if pairs else 0.0,
            "cost_delta": (cost_x - cost_a) / pairs if pairs else 0.0,
            "p_value": mcnemar_exact(fixed, broken),
        }
    return analysis


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def render_markdown(
    meta: Mapping[str, Any],
    summary: Mapping[str, Mapping[str, float]],
    analysis: Mapping[str, Mapping[str, float]],
    rows: list[dict],
) -> str:
    """Render the full run report as Markdown."""
    out: list[str] = []
    out.append(f"# Harness benchmark report: {meta.get('benchmark')} on {meta.get('model')}")
    out.append("")
    out.append(
        f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} | "
        f"{meta.get('tasks')} tasks | elapsed {meta.get('elapsed_s')}s"
    )
    out.append("")
    out.append(_table(
        ["setting", "value"],
        [
            ["benchmark", str(meta.get("benchmark"))],
            ["model", str(meta.get("model"))],
            ["engine", str(meta.get("engine", "-"))],
            ["endpoint", str(meta.get("base_url"))],
            ["budget/task", str(meta.get("budget"))],
            ["uncertainty threshold", str(meta.get("threshold"))],
            ["self-consistency samples", str(meta.get("samples"))],
        ],
    ))
    out.append("")

    out.append("## Summary")
    out.append("")
    out.append(_table(
        ["baseline", "accuracy", "solved", "avg cost", "avg tokens", "efficiency"],
        [
            [
                name,
                f"{stats['accuracy']:.3f}",
                f"{stats['solved']:.0f}/{stats['tasks']:.0f}",
                f"{stats['avg_cost']:.2f}",
                f"{stats['avg_tokens']:.0f}",
                f"{stats['efficiency']:.3f}",
            ]
            for name, stats in sorted(summary.items())
        ],
    ))
    out.append("")

    if analysis:
        out.append("## Paired analysis (per task vs one-shot)")
        out.append("")
        out.append(_table(
            ["baseline", "fixed", "broke", "both right", "both wrong",
             "repair rate", "regression rate", "acc delta", "cost delta", "p"],
            [
                [
                    name,
                    f"{stats['fixed']:.0f}",
                    f"{stats['broke']:.0f}",
                    f"{stats['both_right']:.0f}",
                    f"{stats['both_wrong']:.0f}",
                    f"{stats['repair_rate']:.2f}",
                    f"{stats['regression_rate']:.2f}",
                    f"{stats['accuracy_delta']:+.3f}",
                    f"{stats['cost_delta']:+.2f}",
                    f"{stats['p_value']:.4f}",
                ]
                for name, stats in sorted(analysis.items())
            ],
        ))
        out.append("")
        for name, stats in sorted(analysis.items()):
            verdict = (
                f"{name}: repaired {stats['fixed']:.0f} of "
                f"{stats['fixed'] + stats['both_wrong']:.0f} one-shot errors, "
                f"broke {stats['broke']:.0f} of "
                f"{stats['broke'] + stats['both_right']:.0f} one-shot successes "
                f"(accuracy {stats['accuracy_delta']:+.3f}, "
                f"avg cost {stats['cost_delta']:+.2f}, "
                f"exact McNemar p={stats['p_value']:.4f})."
            )
            out.append(f"- {verdict}")
        out.append("")

    out.append("## Per-task detail")
    out.append("")
    by_task: dict[str, dict[str, dict]] = {}
    order: list[str] = []
    for row in rows:
        if row["task_id"] not in by_task:
            order.append(row["task_id"])
            by_task[row["task_id"]] = {}
        by_task[row["task_id"]][row["baseline"]] = row
    baselines = sorted({row["baseline"] for row in rows})
    headers = ["task", "gold"] + [f"{b} answer" for b in baselines] + [f"{b} ok" for b in baselines]
    detail: list[list[str]] = []
    for task_id in order:
        runs = by_task[task_id]
        gold = next(iter(runs.values()))["gold"]
        answers = [
            "ERROR" if runs.get(b, {}).get("error")
            else (runs.get(b, {}).get("answer", "") or "")[:30].replace("|", "/")
            for b in baselines
        ]
        oks = [
            "yes" if runs.get(b, {}).get("quality", 0.0) >= 1.0 else "no"
            for b in baselines
        ]
        detail.append([task_id, gold] + answers + oks)
    out.append(_table(headers, detail))
    out.append("")
    return "\n".join(out)
