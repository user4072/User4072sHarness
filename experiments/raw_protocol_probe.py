"""Does the chat protocol suppress the prover's native emission?

The protocol audit found 27 of 56 failed chat draws carried no code block
and 17 were bare-sorry bodies. Goedel-Prover-V2 is trained on raw Lean-file
completion; this probe samples the stored best-of-8 misses in exactly that
mode (identity template, no chat framing) and measures the same quantities:
pass@K, emission rate (a non-empty tactic body), and sorry bodies.

Every accepted proof is a whole-declaration kernel check against the
original statement. No floor, no finisher, no structure — one variable
changes: the emission protocol.

    .venv/Scripts/python.exe -m experiments.raw_protocol_probe
    .venv/Scripts/python.exe -m experiments.raw_protocol_probe --limit 20 --k 8
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from ach.inference.llm import OllamaEngine
from ach.io_utils import atomic_write
from ach.proving.harness import PROMPT_PREFIX
from ach.proving.syntax import clean_completion
from experiments.benchmarks.minif2f import load_minif2f

SKILL_REUSE_CK = Path("results/v19_minif2f_full_Goedel-Prover-V2-8B.Q8_0.json")
OUT = Path("results/raw_protocol_probe.json")

#: A continuation counts as an emission when it carries at least one line
#: that looks like tactic syntax (the audit's "usable code" notion).
_TACTIC_LINE = re.compile(
    r"^\s*(?:have|let|show|calc|by|·|case|next|rw|simp|simpa|exact|apply|"
    r"refine|intro|intros|constructor|obtain|rcases|cases|induction|use|"
    r"exists|exfalso|contrapose|push_neg|by_cases|specialize|subst|"
    r"norm_num|norm_cast|push_cast|ring|ring_nf|linarith|nlinarith|omega|"
    r"positivity|field_simp|aesop|decide|trivial|assumption|rfl|done|"
    r"all_goals|any_goals|repeat|try|first|suffices|trans|convert|gcongr|"
    r"conv|set|letI|sorry|admit)\b",
    re.MULTILINE,
)
_SORRY_BODY = re.compile(r"^\s*sorry\s*$", re.MULTILINE)


def misses() -> list[str]:
    records = json.loads(SKILL_REUSE_CK.read_text(encoding="utf-8"))
    return [
        r["theorem_name"] for r in records
        if isinstance(r, dict) and "outcomes" in r and not r["outcomes"].get("B")
    ]


def emission_class(body: str) -> str:
    if not body.strip():
        return "empty"
    if _SORRY_BODY.search(body) and not _TACTIC_LINE.search(body.replace("sorry", "")):
        return "bare_sorry"
    if _TACTIC_LINE.search(body):
        return "tactics"
    return "prose"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="Goedel-Prover-V2-8B.Q8_0")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--num-predict", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--check-timeout", type=float, default=300.0)
    parser.add_argument("--output", default=str(OUT))
    args = parser.parse_args()

    names = misses()
    rng = random.Random(args.seed)
    sample = sorted(rng.sample(names, min(args.limit, len(names))))
    tasks = {t.theorem_name: t for t in load_minif2f(limit=None)}
    selected = [tasks[n] for n in sample if n in tasks]
    print(f"raw-protocol probe: {len(selected)} misses x K={args.k} | "
          f"model={args.model}")

    out_path = Path(args.output)
    done: dict[str, dict] = {}
    if out_path.exists():
        done = {r["theorem_name"]: r for r in json.loads(out_path.read_text(encoding="utf-8"))}

    engine = OllamaEngine(
        model=args.model, base_url=args.base_url,
        response_format=None,  # raw file completion, not JSON/chat
        num_predict=args.num_predict, timeout=args.timeout,
        extra_payload={"template": "{{ .Prompt }}", "keep_alive": "60m"},
        temperature=1.0, top_p=0.95,
    )
    repl_dir, env_dir = default_repl_paths()
    verifier = LeanReplVerifier(
        repl_dir, env_dir, check_timeout=args.check_timeout, startup_timeout=600
    )
    try:
        verifier.load_context(selected[0].context if selected else "")
        for task in selected:
            name = task.theorem_name
            row = done.get(name)
            if row is not None and len(row.get("draws") or []) >= args.k:
                print(f"skip {name}")
                continue
            row = row or {"theorem_name": name, "domain": task.category,
                          "draws": [], "first_success": None}
            prompt = PROMPT_PREFIX + task.context + task.statement
            started = time.time()
            for index in range(len(row["draws"]), args.k):
                try:
                    reply = engine.infer(prompt)
                    body = clean_completion(reply.text or "")
                    tokens = reply.stats.total_tokens
                except Exception as exc:  # keep the probe alive
                    body, tokens = "", 0
                    print(f"  {name} draw {index + 1}: engine error {exc!r}")
                result = verifier.check(task.statement + body) if body.strip() else None
                verified = bool(result and result.verified)
                row["draws"].append({
                    "draw": index + 1,
                    "emission": emission_class(body),
                    "verified": verified,
                    "tokens": tokens,
                    "chars": len(body),
                })
                if verified and row["first_success"] is None:
                    row["first_success"] = index
                done[name] = row
                atomic_write(out_path, json.dumps(list(done.values()), indent=1,
                                                  ensure_ascii=False))
            row["seconds"] = round(time.time() - started, 1)
            done[name] = row
            atomic_write(out_path, json.dumps(list(done.values()), indent=1,
                                              ensure_ascii=False))
            hits = sum(1 for d in row["draws"] if d["verified"])
            classes = {}
            for d in row["draws"]:
                classes[d["emission"]] = classes.get(d["emission"], 0) + 1
            print(f"  {name:<36} verified {hits}/{len(row['draws'])} "
                  f"{classes} ({row['seconds']}s)")
    finally:
        verifier.close()

    rows = list(done.values())
    total = sum(len(r["draws"]) for r in rows)
    hits = sum(sum(1 for d in r["draws"] if d["verified"]) for r in rows)
    classes = {}
    for r in rows:
        for d in r["draws"]:
            classes[d["emission"]] = classes.get(d["emission"], 0) + 1
    solved = [r["theorem_name"] for r in rows if r["first_success"] is not None]
    print(f"\n{len(rows)} theorems, {total} draws, {hits} verified draws")
    print(f"pass@K theorems: {len(solved)}/{len(rows)}: {solved}")
    print(f"emission classes: {classes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
