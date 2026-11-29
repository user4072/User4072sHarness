"""Lift proved children into the root's binder context, then assemble.

The v19 harness offered a proved child as a *preceding declaration*.
Because Lean's ``autoImplicit`` is on in the REPL context, a child that
mentions a root variable or hypothesis without binding it still compiles ---
as a fresh implicitly quantified lemma --- and is then logically
disconnected from the root it was supposed to help.  This script repairs
the interface:

  lift      close the child over the root's binders (``∀ (x : ℝ) (h₀ : ...),
            <child type>``), replay its proof after the corresponding
            ``intro``, and re-check it with ``autoImplicit false`` so no
            free name can survive silently.  Lifted children that fail the
            strict check are dropped and counted.
  assemble  put the lifted lemmas in the checked preamble and spend ``--k``
            draws on the root, telling the model the lemmas are available
            by name.

``--strict-only`` runs the offline audit (no draws) and writes the lifted
preamble for inspection.

    python -m experiments.lift_children --strict-only
    python -m experiments.lift_children --assemble --k 4
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from ach.inference.dpsk import DpskProverEngine
from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from ach.io_utils import atomic_write
from ach.proving.harness import PROMPT_PREFIX
from ach.proving.skeleton import (
    fill_skeleton,
    raw_reply_text,
    tolerant_body,
    tolerant_code_block,
)
from experiments.benchmarks.minif2f import load_minif2f

NEAR = Path("results/v24_composition_nearmisses.json")
OUT = Path("results/v24_lift.json")

GUIDE = (
    "-- The lemmas above are already proved and kernel-checked.  Use one\n"
    "-- with its name when it applies (e.g. `exact thm_aux1 ...`).  Ignore\n"
    "-- any lemma that does not apply: prove the theorem directly then.\n"
    "-- Do not restate or reprove the lemmas.\n"
)

BINDER = re.compile(r"[({\[]([^{}()\[\]]*)[)}\]]")


def split_head(stmt: str) -> tuple[str, str, str] | None:
    """(name, binder_text, prop) for ``theorem name <binders> : prop := by``."""
    idx = stmt.find(":= by")
    if idx == -1:
        return None
    head = stmt[:idx].strip()
    # A docstring or comment may precede the declaration.
    starts = list(re.finditer(r"(?m)^[ \t]*(?:theorem|lemma|example)\b", head))
    if not starts:
        return None
    head = head[starts[-1].start():].strip()
    m = re.match(r"^(?:theorem|lemma|example)\s+([A-Za-z0-9_'.]+)?", head)
    if not m:
        return None
    name = m.group(1) or "thm"
    rest = head[m.end():].strip()
    depth = 0
    cut = -1
    for i, ch in enumerate(rest):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == ":" and depth == 0:
            # The *first* top-level colon separates name from type; further
            # ones (``∀ a b : ℕ, ...``) belong to the type.
            cut = i
            break
    if cut == -1:
        return None
    binders = rest[:cut].strip()
    prop = rest[cut + 1:].strip()
    if not prop:
        return None
    return name, binders, prop


def binder_groups(binders: str) -> list[tuple[str, str]]:
    """Top-level ``(...)`` / ``{...}`` / ``[...]`` groups, nest-aware."""
    groups: list[tuple[str, str]] = []
    i, n = 0, len(binders)
    while i < n:
        ch = binders[i]
        if ch in "({[":
            depth, j = 0, i
            while j < n:
                if binders[j] in "({[":
                    depth += 1
                elif binders[j] in ")}]":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            groups.append((ch, binders[i + 1:j]))
            i = j + 1
        else:
            i += 1
    return groups


def binder_names(binders: str) -> list[str]:
    """Names a sequence of binder groups introduces, in order.

    ``(x y : ℝ) {α : Type} [inst : Foo] (h : P)`` -> ``[x, y, α, inst, h]``.
    Anonymous ``_`` binders are kept as ``_`` (``intro _`` is legal).
    """
    names: list[str] = []
    for _kind, inner in binder_groups(binders):
        if ":" not in inner:
            continue  # typeclass bracket without a name, e.g. [Group G]
        left = inner.split(":", 1)[0]
        for part in re.split(r"[\s,]+", left.strip()):
            if re.fullmatch(r"[A-Za-z_\u0370-\u03ff][\w'\u0370-\u03ff]*", part):
                names.append(part)
    return names


def reindent(proof: str, pad: str = "    ") -> str:
    lines = [line for line in proof.splitlines() if line.strip()]
    if not lines:
        return ""
    base = min(len(line) - len(line.lstrip()) for line in lines)
    return "\n".join(pad + line[base:] for line in lines)


def lift(root: tuple[str, str, str], child_stmt: str, child_id: str) -> dict | None:
    """Close a child over the root's binders and replay its proof.

    The child proof already begins at the child's own binders (its
    ``intro`` names them), so only the root's binders are introduced here.
    A root name shadowed by a child binder is left to the child's own
    ``intro``.
    """
    parts = split_head(child_stmt)
    if not parts:
        return None
    cname, cbinders, cprop = parts
    body = child_stmt[child_stmt.find(":= by") + len(":= by"):]
    rbinders = root[1]
    rnames = binder_names(rbinders)
    cnames = set(binder_names(cbinders))
    if rbinders:
        lead = f"∀ {rbinders}, " if ":" in rbinders else ""
    else:
        lead = ""
    cquant = f"∀ {cbinders}, " if cbinders and ":" in cbinders else ""
    sig = f"{lead}{cquant}{cprop}"
    intro = " ".join(n for n in rnames if n not in cnames)
    intro_line = f"  intro {intro}\n" if intro.strip() else ""
    name = child_id.replace(".", "_")
    # The proof must sit at the same column as the intro line: a deeper
    # tactic is parsed as a continuation of the preceding `intro`.
    code = f"theorem {name} : {sig} := by\n{intro_line}{reindent(body, '  ')}"
    return {"id": child_id, "name": name, "code": code,
            "root_intro": intro.split() if intro.strip() else [],
            "child_binders": binder_names(cbinders)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assemble", action="store_true", help="spend draws")
    parser.add_argument("--strict-only", action="store_true")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default="Goedel-Prover-V2-8B.Q8_0")
    parser.add_argument("--num-predict", type=int, default=4096)
    parser.add_argument("--num-ctx", type=int, default=16384)
    parser.add_argument("--output", default=str(OUT))
    args = parser.parse_args()

    data = json.loads(NEAR.read_text(encoding="utf-8"))
    tasks = {t.theorem_name: t for t in load_minif2f(limit=None)}
    items = data["near_misses"]
    if args.only:
        items = [n for n in items if n["theorem_name"] in set(args.only)]
    if args.limit:
        items = items[: args.limit]

    out_path = Path(args.output)
    done: dict[str, dict] = {}
    if out_path.exists():
        done = {r["theorem_name"]: r for r in json.loads(out_path.read_text(encoding="utf-8"))}

    engine = None
    if args.assemble:
        engine = DpskProverEngine(
            args.model, timeout=600.0, num_predict=args.num_predict,
            num_ctx=args.num_ctx, keep_alive="60m", connection_retries=3,
        )
    repl_dir, env_dir = default_repl_paths()

    for n in items:
        name = n["theorem_name"]
        row = done.get(name)
        if row and (not args.assemble or len(row.get("samples", [])) >= args.k):
            print(f"skip {name}")
            continue
        task = tasks[name]
        root = split_head(n["root_statement"])
        if root is None:
            print(f"  {name}: unparsable root")
            continue

        verifier = LeanReplVerifier(
            repl_dir, env_dir, check_timeout=300, startup_timeout=240)
        try:
            verifier.load_context(task.context)
        except (RuntimeError, OSError) as exc:
            print(f"  {name}: context failed ({exc!r}); skipped")
            continue

        root_strict = verifier.check(
            f"set_option autoImplicit false in\n{n['root_statement']}\n  sorry")
        lifted, dropped = [], []
        for child in n["children"]:
            item = lift(root, child["statement"], child["id"])
            if item is None:
                dropped.append({"id": child["id"], "why": "unparsable"})
                continue
            res = verifier.check(f"set_option autoImplicit false in\n{item['code']}")
            if res.verified:
                lifted.append(item)
            else:
                dropped.append({"id": child["id"], "why": "strict_fail",
                                "errors": list(res.errors or [])[:2]})

        row = row or {
            "theorem_name": name, "task_id": n["task_id"],
            "root_strict_ok": bool(root_strict.sorries and not root_strict.errors),
            "root_strict_errors": list(root_strict.errors or [])[:2],
            "children": [], "samples": [],
        }
        row["children"] = [
            {"id": c["id"], "name": c["name"], "vacuous": child["vacuous"],
             "root_intro": c["root_intro"]}
            for c, child in zip(lifted, [x for x in n["children"]
                                         if x["id"] in {c2["id"] for c2 in lifted}])
        ]
        row["dropped"] = dropped
        preamble = "\n\n".join(c["code"] for c in lifted) + "\n\n" if lifted else ""
        row["preamble"] = preamble
        print(f"{name}: root_strict={row['root_strict_ok']} lifted={len(lifted)} "
              f"dropped={len(dropped)}")

        if not args.assemble:
            done[name] = row
            out_path.write_text(json.dumps(list(done.values()), indent=1,
                                           ensure_ascii=False), encoding="utf-8")
            verifier.close()
            continue

        code = f"{task.context}\n{preamble}{GUIDE}{n['root_statement']}"
        prompt = PROMPT_PREFIX + code
        for index in range(len(row["samples"]), args.k):
            started = time.time()
            try:
                reply = engine.infer(prompt)
                raw = raw_reply_text(reply)
                body = reply.text or ""
                if not body.strip():
                    body = tolerant_body(tolerant_code_block(raw),
                                         n["root_statement"]) or ""
                tokens = reply.stats.total_tokens
            except Exception as exc:
                raw, body, tokens = "", "", 0
                print(f"  {name} draw {index + 1}: engine error {exc!r}")
            verified, errors, sorries, fill = False, 0, 0, None
            if body.strip():
                check_code = f"{preamble}{n['root_statement']}\n{body}"
                res = verifier.check(check_code)
                verified, errors, sorries = bool(res.verified), len(res.errors or []), int(res.sorries or 0)
                if not verified and not res.errors and res.sorries:
                    filled = fill_skeleton(
                        verifier.check, check_code,
                        statement=n["root_statement"], max_checks=60,
                    )
                    verified = bool(filled.verified)
                    fill = {"holes": filled.initial_holes,
                            "remaining": filled.remaining,
                            "checks": filled.checks,
                            "code": filled.code[:4000] if filled.verified else ""}
            used = [c["name"] for c in lifted if re.search(
                r"\b" + re.escape(c["name"]) + r"\b", body)]
            row["samples"].append({
                "draw": index + 1, "verified": verified, "errors": errors,
                "sorries": sorries, "used": used, "fill": fill,
                "tokens": tokens, "latency_s": round(time.time() - started, 1),
                "body": body[:4000], "raw": raw[:2000],
            })
            done[name] = row
            atomic_write(out_path, json.dumps(list(done.values()), indent=1,
                                              ensure_ascii=False))
            print(f"{name} draw {index + 1}: verified={verified} errors={errors} "
                  f"used={used} ({row['samples'][-1]['latency_s']}s)")
        # A full-Mathlib session costs about a gigabyte; leak one per theorem
        # and the twelfth REPL cannot start.
        verifier.close()

    rows = list(done.values())
    if args.assemble:
        conv = [r["theorem_name"] for r in rows if any(s["verified"] for s in r["samples"])]
        used = [r["theorem_name"] for r in rows
                if any(s["verified"] and s["used"] for s in r["samples"])]
        print(f"\n{len(rows)} theorems, "
              f"{sum(len(r['samples']) for r in rows)} draws, converted {len(conv)}: {conv}; "
              f"with a child cited: {len(used)}: {used}")
    else:
        print(f"\n{len(rows)} rows; strict roots "
              f"{sum(1 for r in rows if r['root_strict_ok'])}, lifted children "
              f"{sum(len(r['children']) for r in rows)}, dropped "
              f"{sum(len(r['dropped']) for r in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
