"""Summarize every v24 composition arm into one artifact.

    python -m experiments.summarize_nearmisses
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from experiments.lift_children import binder_names, split_head

NEAR = Path("results/v24_composition_nearmisses.json")
NEAR_FM = Path("results/v24_composition_nearmisses_fm.json")
OFFLINE = Path("results/v24_offline_compose.json")
OFFLINE_FM = Path("results/v24_offline_compose_fm.json")
GUIDED = Path("results/v24_model_guided.json")
LIFT = Path("results/v24_lift.json")
PORTFOLIO = Path("results/v24_lift_portfolio.json")
REWRITE = Path("results/v24_lift_rewrite.json")
STRICT_ALL = Path("results/v24_strict_all.json")
BARE = Path("results/v24_bare_control.json")
FLOOR55 = Path("results/v23_floor_easy_all55.json")
ABLATION = Path("results/v24_lift_ablation.json")
OUT = Path("results/v24_composition_summary.json")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def exact_mcnemar(b: int, c: int) -> float:
    """Two-sided exact McNemar p for b gains and c regressions."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


TACTIC_WORDS = set(
    "fun by at from with have show exact intro intros apply rw simp omega "
    "norm_num ring linarith nlinarith aesop decide assumption contradiction "
    "constructor cases obtain let in if then else do match this sorry".split())


def conclusion_symbols(prop: str) -> set[str]:
    """Identifiers in a proposition: numerals and tactic words excluded."""
    words = set(re.findall(r"[A-Za-z_\u0370-\u03ff][\w'\u0370-\u03ff]*", prop))
    return words - TACTIC_WORDS


def child_flags(n: dict) -> dict:
    """Interface facts for every child, strict parse.

    ``free_root_vars``: root variables or hypotheses the child's conclusion
    mentions without binding them --- the silent disconnection.
    ``shared_symbols``: identifiers common to the child's conclusion and
    the root's conclusion (numerals and tactic keywords excluded).
    """
    parts = split_head(n["root_statement"])
    root_names = set(binder_names(parts[1])) if parts else set()
    root_syms = conclusion_symbols(parts[2]) if parts else set()
    out = []
    for c in n["children"]:
        cp = split_head(c["statement"])
        if cp is None:
            out.append({"id": c["id"], "parsed": False})
            continue
        bound = set(binder_names(cp[1]))
        words = conclusion_symbols(cp[2])
        free = sorted((words & root_names) - bound)
        out.append({"id": c["id"], "parsed": True, "vacuous": c["vacuous"],
                    "free_root_vars": free, "shared_symbols": sorted(words & root_syms),
                    "binder_count": len(bound)})
    return {"root_binders": sorted(root_names), "children": out}


def main() -> int:
    near = load(NEAR)
    offline = {r["theorem_name"]: r for r in (load(OFFLINE) or [])}
    guided = {r["theorem_name"]: r for r in (load(GUIDED) or [])}
    lift = {r["theorem_name"]: r for r in (load(LIFT) or [])}
    port = {r["theorem_name"]: r for r in (load(PORTFOLIO) or [])}
    rewrite = {r["theorem_name"]: r for r in (load(REWRITE) or [])}
    strict_all = load(STRICT_ALL) or []
    bare = {r.get("theorem_name", r.get("name", "")): r for r in (load(BARE) or [])}
    floor55 = {r["theorem_name"]: r for r in (load(FLOOR55) or [])}
    ablation = load(ABLATION) or []
    near_fm = load(NEAR_FM)
    offline_fm = {r["theorem_name"]: r for r in (load(OFFLINE_FM) or [])}

    rows, flags = [], []
    for n in near["near_misses"]:
        name = n["theorem_name"]
        g = guided.get(name, {})
        gs = g.get("samples") or []
        lift_row = lift.get(name, {})
        ls = lift_row.get("samples") or []
        p = port.get(name, {})
        nf = child_flags(n)
        rows.append({
            "theorem_name": name,
            "children": n["n_children"],
            "vacuous": n["n_vacuous"],
            "no_shared_symbol": all(not c.get("shared_symbols")
                                    for c in nf["children"] if c.get("parsed")),
            "lifted": len(lift_row.get("children") or []),
            "lift_dropped": len(lift_row.get("dropped") or []),
            "portfolio_hit": bool(p.get("verified")),
            "portfolio_checks": int(p.get("checks") or 0),
            "offline_have": bool((offline.get(name, {}).get("arm_have_auto") or {}).get("verified")),
            "guided_draws": len(gs),
            "guided_hits": sum(1 for s in gs if s.get("verified")),
            "guided_cites_child": any(
                s.get("verified") and "thm_aux" in (s.get("body") or "")
                for s in gs),
            "lift_draws": len(ls),
            "lift_hits": sum(1 for s in ls if s.get("verified")),
            "lift_used": [u for s in ls if s.get("verified") for u in (s.get("used") or [])],
            "rewrite_hit": bool(rewrite.get(name, {}).get("verified")),
            "rewrite_checks": int(rewrite.get(name, {}).get("checks") or 0),
            "floor": bool(bare.get(name, {}).get("floor_verified")),
        })
        flags.append({"theorem_name": name, **child_flags(n)})

    def count(key: str) -> int:
        return sum(1 for r in rows if r[key])

    kids = [c for f in flags for c in f["children"]]
    conversion = [r["theorem_name"] for r in rows
                  if r["portfolio_hit"] or r["guided_hits"] or r["lift_hits"]
                  or r["rewrite_hit"] or r["offline_have"]]
    composed = [r["theorem_name"] for r in rows
                if r["portfolio_hit"] or r["rewrite_hit"] or r["lift_used"]]

    summary = {
        "minif2f": {
            "decomposed_roots": near["decomposed_roots"],
            "partition": near["partition"],
            "near_misses": len(rows),
            "children": len(kids),
            "children_parsed": sum(1 for c in kids if c.get("parsed")),
            "vacuous_children": sum(r["vacuous"] for r in rows),
            "disconnected_children": sum(
                1 for c in kids if c.get("free_root_vars")),
            "roots_strict_ok": sum(1 for r in (load(LIFT) or [])
                                   if r.get("root_strict_ok")),
            "lifted_children": sum(r["lifted"] for r in rows),
            "lift_dropped_children": sum(r["lift_dropped"] for r in rows),
            "portfolio_hits": count("portfolio_hit"),
            "portfolio_checks": sum(r["portfolio_checks"] for r in rows),
            "rewrite_hits": count("rewrite_hit"),
            "rewrite_checks": sum(r["rewrite_checks"] for r in rows),
            "offline_have": count("offline_have"),
            "offline_have_rebind": sum(
                1 for r in rows
                if (offline.get(r["theorem_name"], {}).get("arm_have_auto_rebind_ok"))),
            "offline_have_checks": sum(
                int(((offline.get(r["theorem_name"], {}).get("arm_have_auto") or {})
                     .get("checks")) or 0) for r in rows),
            "theorems_no_shared_symbol": count("no_shared_symbol"),
            "draws_no_shared_symbol": 4 * count("no_shared_symbol"),
            "guided_hits": count("guided_hits"),
            "guided_draws": sum(r["guided_draws"] for r in rows),
            "guided_citing_child": count("guided_cites_child"),
            "guided_tokens": sum(int(s.get("tokens") or 0) for r in rows
                                 for s in (guided.get(r["theorem_name"], {}).get("samples") or [])),
            "lift_hits": count("lift_hits"),
            "lift_draws": sum(r["lift_draws"] for r in rows),
            "lift_tokens": sum(int(s.get("tokens") or 0) for r in rows
                               for s in (lift.get(r["theorem_name"], {}).get("samples") or [])),
            "lift_composed": len(composed),
            "lift_citing_child": count("lift_used"),
            "lift_draws_citing_child": sum(
                1 for r in rows for s in (lift.get(r["theorem_name"], {}).get("samples") or [])
                if s.get("used")),
            "ablation_rows": len(ablation),
            "ablation_without_preamble": sum(
                1 for r in ablation if r.get("without_preamble_verified")),
            "floor_closes": count("floor"),
            "floor_checks": sum(int(bare.get(r["theorem_name"], {}).get("checks") or 0)
                                for r in rows),
            "union": len(conversion),
            "zero_draw_checks": (
                sum(r["portfolio_checks"] for r in rows)
                + sum(r["rewrite_checks"] for r in rows)
                + sum(int(((offline.get(r["theorem_name"], {}).get("arm_have_auto") or {})
                          .get("checks")) or 0) for r in rows)
                + sum(int(bare.get(r["theorem_name"], {}).get("checks") or 0)
                      for r in rows)),
            "mcnemar_p_lift": exact_mcnemar(count("lift_hits"), 0),
            "mcnemar_p_union": exact_mcnemar(len(conversion), 0),
            "rows": rows,
        },
        "formalmath": {
            "decomposed_roots": near_fm["decomposed_roots"],
            "partition": near_fm["partition"],
            "near_misses": len(near_fm["near_misses"]),
            "rows": [{"theorem_name": n["theorem_name"],
                      "children": n["n_children"],
                      "offline_have": bool((offline_fm.get(n["theorem_name"], {}).get("arm_have_auto") or {}).get("verified")),
                      "floor": bool(floor55.get(n["theorem_name"], {}).get("solved")),
                      "floor_checks": int(floor55.get(n["theorem_name"], {}).get("checks") or 0),
                      "floor_tactic": ((floor55.get(n["theorem_name"], {}).get("fills") or [{}])[0].get("tactic"))}
                     for n in near_fm["near_misses"]],
        },
        "strict_all": {
            "roots": len(strict_all),
            "proved_children": sum(r["proved"] for r in strict_all),
            "lifted_children": sum(r["lifted"] for r in strict_all),
            "roots_strict_ok": sum(1 for r in strict_all if r["root_strict_ok"]),
            "seconds": round(sum(r.get("seconds") or 0 for r in strict_all), 1),
        },
        "child_flags": flags,
    }
    OUT.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    heads = {k: v for k, v in summary["minif2f"].items() if k != "rows"}
    print(json.dumps(heads, indent=1))
    print(json.dumps(summary["formalmath"], indent=1))
    print(json.dumps(summary["strict_all"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
