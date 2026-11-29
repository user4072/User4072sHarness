"""Extract all-children-proved root failures from the v19 DAG checkpoint.

A *near-miss* is a decomposed root whose every child node was PROVED but
whose assembly still failed. This script writes one JSON artifact with the
root statement, every child declaration, and cheap relevance flags, plus the
partition of all decomposed roots.

    python -m experiments.v24_extract_nearmisses
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

RESULTS = Path("results/v19_minif2f_full_Goedel-Prover-V2-8B.Q8_0.json")
OUT = Path("results/v24_composition_nearmisses.json")

VACUOUS = re.compile(r"False\s*(?:\u2192|->)")
DECLARED = re.compile(r"\btheorem\b|\blemma\b|\bexample\b")


def conclusion(stmt: str) -> str:
    """Text after the last top-level ':' that precedes ':=' or end."""
    body = stmt.split(":=", 1)[0]
    if ":" not in body:
        return body
    return body.rsplit(":", 1)[1]


def symbols(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", text))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(RESULTS))
    parser.add_argument("--output", default=str(OUT))
    args = parser.parse_args()
    results_path = Path(args.checkpoint)
    out_path = Path(args.output)
    rows = json.loads(results_path.read_text(encoding="utf-8"))
    dag_rows = [r for r in rows if r.get("dag")]
    partition = {"root_proved": 0, "all_children_proved_root_failed": 0,
                 "some_child_failed": 0, "no_children": 0}
    near: list[dict] = []
    for row in dag_rows:
        nodes = row["dag"]["nodes"]
        root = next((n for n in nodes if n["id"] == "root"), None)
        kids = [n for n in nodes if n["id"] != "root"]
        if root is None:
            continue
        if root["status"] == "PROVED":
            partition["root_proved"] += 1
            continue
        if not kids:
            partition["no_children"] += 1
            continue
        if not all(k["status"] == "PROVED" for k in kids):
            partition["some_child_failed"] += 1
            continue
        partition["all_children_proved_root_failed"] += 1
        root_concl = conclusion(root["statement"])
        root_syms = symbols(root_concl)
        children = []
        for kid in kids:
            stmt = kid["statement"]
            concl = conclusion(stmt)
            children.append({
                "id": kid["id"],
                "statement": stmt,
                "complete_declaration": bool(DECLARED.search(stmt)),
                "vacuous": bool(VACUOUS.search(stmt)),
                "conclusion_shared_symbols": sorted(
                    symbols(concl) & root_syms - {"theorem", "lemma"}
                ),
                "samples_spent": kid.get("samples_spent"),
            })
        near.append({
            "task_id": row["task_id"],
            "theorem_name": row["theorem_name"],
            "domain": row["domain"],
            "root_statement": root["statement"],
            "root_samples_spent": root.get("samples_spent"),
            "root_conclusion": root_concl.strip(),
            "children": children,
            "n_children": len(children),
            "n_vacuous": sum(c["vacuous"] for c in children),
        })
    out = {
        "source": str(results_path),
        "decomposed_roots": len(dag_rows),
        "partition": partition,
        "near_misses": near,
    }
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(partition, indent=1))
    print("near-misses:", len(near), "->", out_path)
    for n in near:
        print(f"  {n['theorem_name']:<48} kids={n['n_children']} "
              f"vac={n['n_vacuous']} root_samples={n['root_samples_spent']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
