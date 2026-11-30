"""depth-2 arm: does a second decomposition level rescue failed children?

Population: the miniF2F roots whose v19 depth-1 DAG had exactly one FAILED
child (20 of the 52 roots that lost a child; the 17 all-children-proved
roots are excluded because depth 2 cannot fire when no child fails).

Protocol parity with v19: same model, chat protocol, K=8, node_samples=4,
max_width=4, planner tries=3, error feedback on, library off (v19's 20
roots had at most one library hit / skill reuse, so the ablation removes
a convenience, never a proof).  Two deliberate differences:

* ``max_depth=2`` -- the treatment;
* ``budget=36`` -- 24 plus one extra level (plan + 3 children x 4).  The
  depth-1 caps (k=8, node_samples=4) bind below 24, so extra budget can
  only fund the second level, not extra flat draws.
* the direct phase is *replayed* from the v19 checkpoint (all eight
  samples failed), so no engine time is spent re-buying the flat stream
  and budget accounting stays exact.

Every record carries the DAG including proof texts; the root proof of a
closure is written out for the strict-lift/relevance audit.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ach.inference.dpsk import DpskProverEngine
from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from ach.inference.llm import OllamaEngine
from ach.io_utils import atomic_write
from ach.proving.dag import ProofDAG
from ach.proving.decomposer import LemmaProposer
from ach.proving.harness import ProofHarness
from experiments.benchmarks.minif2f import load_minif2f

SKILL_REUSE_CK = Path("results/v19_minif2f_full_Goedel-Prover-V2-8B.Q8_0.json")
OUT = Path("results/v24_depth2.json")

# Experiment-local serialization patch: dag.to_dict() drops proof texts, but
# a closure here is a composition and its proof is the evidence.  Patching
# the method only inside this process keeps shared artifacts untouched.
_ORIG_TO_DICT = ProofDAG.to_dict


def _to_dict_with_proofs(self: ProofDAG) -> dict:
    data = _ORIG_TO_DICT(self)
    for entry in data["nodes"]:
        node = self.nodes.get(entry["id"])
        if node is not None and node.proof_text:
            entry["proof_text"] = node.proof_text
    return data


ProofDAG.to_dict = _to_dict_with_proofs


def population() -> list[dict]:
    """The 20 depth-1 roots with exactly one failed child, dataset order."""
    if not SKILL_REUSE_CK.exists():
        raise SystemExit(f"missing v19 checkpoint {SKILL_REUSE_CK}")
    records = [
        r for r in json.loads(SKILL_REUSE_CK.read_text(encoding="utf-8"))
        if isinstance(r, dict) and "theorem_name" in r
    ]
    selected = []
    for r in records:
        nodes = (r.get("dag") or {}).get("nodes", [])
        kids = [n for n in nodes if n["depth"] == 1]
        failed = [n for n in kids if n["status"] == "FAILED"]
        if (
            kids
            and not r["outcomes"]["D"]
            and len(failed) == 1
            and r["direct"]["first_success"] is None
        ):
            selected.append(
                {
                    "theorem_name": r["theorem_name"],
                    "task_id": r["task_id"],
                    "direct_n": int(r["direct"]["n_samples"]),
                    "depth1_siblings": len(kids),
                    "depth1_budget": float(r.get("budget_spent") or 0.0),
                }
            )
    return selected


def summarize(out_path: Path) -> int:
    if not out_path.exists():
        raise SystemExit(f"no results at {out_path}")
    data = json.loads(out_path.read_text(encoding="utf-8"))
    rows = data["rows"]
    done = [r for r in rows if not r.get("error")]
    closed = [r for r in done if r["outcomes"]["D"]]
    splits = [r for r in done if any(
        n["depth"] >= 2 for n in (r.get("dag") or {}).get("nodes", []))]
    print(f"rows {len(rows)} done {len(done)} closed {len(closed)}")
    print(f"roots where a depth-2 split executed: {len(splits)}")
    for r in done:
        nodes = (r.get("dag") or {}).get("nodes", [])
        d2 = [n for n in nodes if n["depth"] >= 2]
        print(f"  {r['theorem_name']:<48} "
              f"{'CLOSED' if r['outcomes']['D'] else 'failed':<6} "
              f"samples {r['samples']:>2} budget {r['budget_spent']:>4.1f} "
              f"nodes {len(nodes)} d2 {len(d2)}")
    if closed:
        print("\naccepted root proofs:")
        for r in closed:
            root = [n for n in (r.get("dag") or {}).get("nodes", [])
                    if n["id"] == "root"][0]
            print(f"--- {r['theorem_name']} ---")
            print(root.get("proof_text", "(no proof text)")[:3000])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(OUT))
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--model", default="Goedel-Prover-V2-8B.Q8_0")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--budget", type=float, default=36.0)
    parser.add_argument("--k-direct", type=int, default=8)
    parser.add_argument("--node-samples", type=int, default=4)
    parser.add_argument("--max-width", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--planner-tries", type=int, default=3)
    parser.add_argument("--num-predict", type=int, default=4096)
    parser.add_argument("--num-ctx", type=int, default=16384)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--planner-timeout", type=float, default=360.0,
        help="per planner draw; added after three roots stalled >900 s on "
        "a single draw, losing the root with zero samples (a successful "
        "planner draw in this arm is <~100 s)",
    )
    parser.add_argument("--check-timeout", type=float, default=300.0)
    parser.add_argument(
        "--strict-children", action=argparse.BooleanOptionalAction, default=True,
        help="check depth>=1 declarations under autoImplicit false",
    )
    parser.add_argument(
        "--auto-lift", action=argparse.BooleanOptionalAction, default=True,
        help="mechanically lift a strict-failed child over the parent's binders",
    )
    parser.add_argument(
        "--relevance-gate", action=argparse.BooleanOptionalAction, default=True,
        help="drop proposals whose conclusion shares no symbol with the goal",
    )
    parser.add_argument(
        "--compose-note", action=argparse.BooleanOptionalAction, default=True,
        help="tell the completer the proved lemmas are available",
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    if args.summarize:
        return summarize(out_path)

    selected = population()
    if args.only:
        wanted = set(args.only)
        selected = [s for s in selected if s["theorem_name"] in wanted]
    if args.limit > 0:
        selected = selected[: args.limit]
    if not selected:
        print("no roots selected")
        return 1

    tasks = {t.theorem_name: t for t in load_minif2f(limit=None)}
    missing = [s["theorem_name"] for s in selected if s["theorem_name"] not in tasks]
    if missing:
        raise SystemExit(f"missing tasks: {missing}")

    data = {"config": {
        "treatment": "max_depth=2",
        "population": "v19 roots with exactly one failed depth-1 child",
        "budget": args.budget, "k_direct_replayed": args.k_direct,
        "node_samples": args.node_samples, "max_width": args.max_width,
        "max_depth": args.max_depth, "planner_tries": args.planner_tries,
        "library": "off", "error_feedback": True,
        "model": args.model,
    }, "rows": []}
    if out_path.exists() and not args.force:
        data = json.loads(out_path.read_text(encoding="utf-8"))
        data.setdefault("config", {})
    done = {r["theorem_name"]: r for r in data["rows"]}

    print(
        f"{len(selected)} roots | max_depth {args.max_depth} | budget "
        f"{args.budget} | replay direct | library off | "
        f"model={args.model}"
    )
    engine = DpskProverEngine(
        args.model, args.base_url, timeout=args.timeout,
        num_predict=args.num_predict, num_ctx=args.num_ctx,
        keep_alive="60m", connection_retries=3,
    )
    planner_engine = OllamaEngine(
        model=args.model, base_url=args.base_url, response_format=None,
        num_predict=args.num_predict, timeout=args.planner_timeout,
        extra_payload={"template": "{{ .Prompt }}", "keep_alive": "60m"},
        temperature=1.0, top_p=0.95, stop=None,  # parser drops sorry bodies; stopping at 'sorry' truncated degenerate draws to nothing
        connection_retries=3,
    )
    repl_dir, env_dir = default_repl_paths()

    by_context: dict[str, list] = {}
    for sel in selected:
        task = tasks[sel["theorem_name"]]
        by_context.setdefault(task.context, []).append((sel, task))

    for context, group in by_context.items():
        verifier = LeanReplVerifier(
            repl_dir, env_dir, check_timeout=args.check_timeout,
            startup_timeout=600)
        try:
            try:
                verifier.load_context(context)
            except (RuntimeError, OSError) as exc:
                print(f"  context load failed ({exc!r}); group skipped")
                continue
            for sel, task in group:
                name = sel["theorem_name"]
                row = done.get(name)
                if row is not None and not row.get("error") and not args.force:
                    print(f"skip {name}")
                    continue
                started = time.time()
                harness = ProofHarness(
                    engine, verifier,
                    total_budget=args.budget,
                    k_direct=args.k_direct,
                    node_samples=args.node_samples,
                    max_width=args.max_width,
                    max_depth=args.max_depth,
                    library=None,
                    proposer=LemmaProposer(
                        planner_engine, max_width=args.max_width,
                        tries=args.planner_tries,
                        catch_draw_errors=True),
                    error_feedback=True,
                    strict_children=args.strict_children,
                    auto_lift=args.auto_lift,
                    relevance_gate=args.relevance_gate,
                    compose_note=args.compose_note,
                )
                try:
                    record = harness.solve(
                        context=context,
                        statement=task.statement,
                        task_id=task.task_id,
                        theorem_name=name,
                        domain=task.category,
                        source=task.category,
                        replay_direct=[False] * sel["direct_n"],
                    )
                except Exception as exc:  # keep the chain alive
                    record = {
                        "task_id": task.task_id, "theorem_name": name,
                        "outcomes": {"A": False, "B": False, "C": False, "D": False},
                        "samples": 0, "tokens": 0, "dag": None,
                        "structure": "error", "error": repr(exc)[:300],
                    }
                record["seconds"] = round(time.time() - started, 1)
                record["depth2_meta"] = {
                    "depth1_siblings": sel["depth1_siblings"],
                    "depth1_budget": sel["depth1_budget"],
                    "replayed_direct": sel["direct_n"],
                }
                done[name] = record
                data["rows"] = list(done.values())
                atomic_write(
                    out_path,
                    json.dumps(data, ensure_ascii=False, indent=1),
                )
                dag = record.get("dag") or {}
                nodes = dag.get("nodes", [])
                maxd = max((n["depth"] for n in nodes), default=0)
                verdict = "CLOSED" if record["outcomes"]["D"] else "failed"
                print(
                    f"  {name}: {verdict} samples={record['samples']} "
                    f"budget={record.get('budget_spent')} nodes={len(nodes)} "
                    f"depth={maxd} ({record['seconds']}s)"
                )
        finally:
            verifier.close()

    return summarize(out_path)


if __name__ == "__main__":
    raise SystemExit(main())
