"""Offline composition experiment on the 17 all-children-proved near-misses.

The v19 DAG spent four assembly samples per root with each proved child
offered as a *preceding declaration*. Because Lean's ``autoImplicit`` is on
in the REPL context, a child that mentions a root variable without binding
it still compiles --- as a fresh implicitly quantified lemma --- and is then
logically disconnected from the root it was supposed to help.

This script tests the diagnosis and two composition-aware arms with no
model draws:

  child_check   each stored child declaration, checked standalone
  have_auto     the child proofs replayed as ``have`` inside the root's
                binder context (dependency-aware rebinding), then closed by
                a fixed tactic portfolio
  have_auto_pruned   same, with vacuous / ``False ->`` children dropped

Every arm checks the whole declaration. The checkpoint is rewritten after
each theorem, so an interrupted run resumes.

    python -m experiments.v24_offline_compose --limit 3
    python -m experiments.v24_offline_compose
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from ach.inference.lean_repl import LeanReplVerifier, default_repl_paths
from experiments.benchmarks.minif2f import load_minif2f

NEAR = Path("results/v24_composition_nearmisses.json")
OUT = Path("results/v24_offline_compose.json")

DECL = re.compile(r"^\s*(?:theorem|lemma|example)\s+([A-Za-z0-9_'.]+)?\s*", re.I)


def split_declaration(text: str) -> tuple[str, str] | None:
    """Return (type_text_with_binders, proof_body) for a theorem/lemma.

    The proof body is kept *verbatim* (including its leading newline and
    indentation): the model's layout is meaningful, and the common indent is
    removed later by :func:`reindent` rather than guessed here.
    """
    idx = text.find(":= by")
    if idx == -1:
        return None
    head = text[:idx].strip()
    if not DECL.match(head) or ":" not in head:
        return None
    # The declaration type is everything after the last top-level colon
    # before ``:=`` (binder colons sit inside brackets).
    depth = 0
    cut = -1
    i = 0
    while i < len(head):
        ch = head[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == ":" and depth == 0:
            cut = i
        i += 1
    if cut == -1:
        return None
    sig = head[cut + 1 :].strip()
    if not sig:
        return None
    return sig, text[idx + len(":= by") :]


def reindent(proof: str, pad: str = "    ") -> str:
    """Drop the common indent of a proof body and re-indent it under ``pad``."""
    lines = [line for line in proof.splitlines() if line.strip()]
    if not lines:
        return ""
    base = min(len(line) - len(line.lstrip()) for line in lines)
    return "\n".join(pad + line[base:] for line in lines)


def binder_names(statement: str) -> set[str]:
    """Names introduced by the root signature, at any parenthesis depth."""
    head = statement.split(":=", 1)[0]
    names: set[str] = set()
    depth = 0
    stack: list[int] = []
    for i, ch in enumerate(head):
        if ch in "([{":
            stack.append(i)
            depth += 1
        elif ch in ")]}":
            if stack:
                start = stack.pop()
                depth -= 1
                inner = head[start + 1 : i]
                if ":" in inner:
                    left = inner.split(":", 1)[0]
                    for part in re.split(r"[\s,]+", left.strip()):
                        if re.fullmatch(r"[A-Za-z_\u0370-\u03ff][\w'\u0370-\u03ff]*", part):
                            names.add(part)
    # top-level binder group before the final colon
    return names


def mentions_free(decl_type: str, root_names: set[str]) -> set[str]:
    bound = binder_names("theorem x " + decl_type)
    words = set(re.findall(r"[A-Za-z_\u0370-\u03ff][\w'\u0370-\u03ff]*", decl_type))
    return (words & root_names) - bound


TACTICS = (
    "assumption",
    "simp_all",
    "linarith",
    "nlinarith",
    "omega",
    "positivity",
    "norm_num",
    "ring_nf",
    "field_simp",
    "aesop",
)


def forallize(ctype: str) -> str:
    """``(x : T) (y : T), P`` -> ``∀ x : T, ∀ y : T, P`` for a local have."""
    out = ctype.strip()
    while re.match(r"^\([^()]*\)\s*,", out):
        m = re.match(r"^\(([^()]*)\)\s*,(.*)$", out, re.S)
        assert m
        out = f"∀ {m.group(1).strip()}, {m.group(2).lstrip()}"
    return out


def indent(text: str, pad: str = "    ") -> str:
    return "\n".join(pad + line if line.strip() else line for line in text.splitlines())


def have_block(children: list[tuple[str, str]]) -> str:
    """``have`` block replaying each child proof in the root's context."""
    haves = []
    for i, (ctype, cproof) in enumerate(children):
        haves.append(f"  have h{i} : {forallize(ctype)} := by\n{reindent(cproof)}")
    return "\n".join(haves) + "\n"


def compose(children: list[tuple[str, str]]) -> list[str]:
    """Root proof bodies that replay the children as local haves."""
    prelude = have_block(children)
    names = [f"h{i}" for i in range(len(children))]
    uses = ", ".join(names)
    bodies = [prelude + f"  {t}" for t in TACTICS]
    bodies.append(prelude + f"  simp_all [{uses}]")
    bodies.append(prelude + f"  linarith [{uses}]")
    bodies.append(prelude + f"  nlinarith [{uses}]")
    bodies.append(prelude + "  omega")
    for name in names:
        bodies.append(prelude + f"  exact {name}")
        bodies.append(prelude + f"  simpa using {name}")
        bodies.append(prelude + f"  linarith [{name}]")
    return bodies


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--max-checks", type=int, default=60)
    parser.add_argument("--near", default=str(NEAR))
    parser.add_argument("--output", default=str(OUT))
    parser.add_argument("--loader", choices=("minif2f", "formalmath"), default="minif2f")
    args = parser.parse_args()

    data = json.loads(Path(args.near).read_text(encoding="utf-8"))
    if args.loader == "formalmath":
        from experiments.benchmarks.formalmath import load_formalmath
        tasks = {t.theorem_name: t for t in load_formalmath(limit=None)}
    else:
        tasks = {t.theorem_name: t for t in load_minif2f(limit=None)}
    out_path = Path(args.output)
    done: dict[str, dict] = {}
    if out_path.exists():
        done = {r["theorem_name"]: r for r in json.loads(out_path.read_text(encoding="utf-8"))}

    items = data["near_misses"]
    if args.only:
        items = [n for n in items if n["theorem_name"] in set(args.only)]
    if args.limit:
        items = items[: args.limit]

    repl_dir, env_dir = default_repl_paths()
    for n in items:
        name = n["theorem_name"]
        if name in done and done[name].get("status") == "done":
            print(f"skip {name}")
            continue
        task = tasks[name]
        root_names = binder_names(n["root_statement"])
        parsed = []
        for child in n["children"]:
            parts = split_declaration(child["statement"])
            parsed.append({
                "id": child["id"],
                "type": parts[0] if parts else None,
                "proof": parts[1] if parts else None,
                "free_root_vars": sorted(mentions_free(parts[0], root_names)) if parts else [],
                "vacuous": child["vacuous"],
            })
        usable = [c for c in parsed if c["type"] and c["proof"]]
        pruned = [c for c in usable if not c["vacuous"]]

        row = {
            "theorem_name": name,
            "task_id": n["task_id"],
            "root_names": sorted(root_names),
            "children": parsed,
            "arm_child_compiles": [],
            "arm_have_auto": None,
            "arm_have_auto_pruned": None,
            "status": "done",
        }

        verifier = LeanReplVerifier(repl_dir, env_dir, check_timeout=300)
        verifier.load_context(task.context)

        for c in parsed:
            if not c["type"] or not c["proof"]:
                row["arm_child_compiles"].append({"id": c["id"], "compiles": None})
                continue
            code = (f"theorem {c['id'].replace('.', '_')} : {c['type']} := by\n"
                    f"{reindent(c['proof'], '  ')}")
            res = verifier.check(code)
            row["arm_child_compiles"].append({
                "id": c["id"], "compiles": bool(res.verified),
                "errors": len(res.errors or []),
            })

        def try_arm(
            children: list[dict], label: str,
            row=row, verifier=verifier, n=n,
        ) -> None:
            if not children:
                row[label] = {"verified": False, "checks": 0, "reason": "no_children"}
                return
            bodies = compose([(c["type"], c["proof"]) for c in children])
            # Does the rebinding itself work? The have block plus a final
            # ``sorry`` must leave exactly one sorry and no errors.
            probe = verifier.check(n["root_statement"] + "\n" + have_block(
                [(c["type"], c["proof"]) for c in children]) + "  sorry")
            row[label + "_rebind_ok"] = bool(probe.sorries and not probe.errors)
            row[label + "_rebind_errors"] = list(probe.errors or [])[:2]
            checks = 0
            for body in bodies:
                if checks >= args.max_checks:
                    break
                checks += 1
                res = verifier.check(n["root_statement"] + "\n" + body)
                if res.verified:
                    row[label] = {"verified": True, "checks": checks, "code": n["root_statement"] + "\n" + body,
                                  "children": [c["id"] for c in children]}
                    return
            row[label] = {"verified": False, "checks": checks}

        try_arm(usable, "arm_have_auto")
        try_arm(pruned, "arm_have_auto_pruned")
        done[name] = row
        out_path.write_text(json.dumps(list(done.values()), indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{name}: child_compile={sum(1 for c in row['arm_child_compiles'] if c['compiles'])}"
              f"/{len(parsed)} have_auto={row['arm_have_auto']['verified']}"
              f" pruned={row['arm_have_auto_pruned']['verified']}")

    rows = list(done.values())
    print(f"\n{len(rows)} rows; have_auto "
          f"{sum(1 for r in rows if (r['arm_have_auto'] or {}).get('verified'))}, "
          f"pruned {sum(1 for r in rows if (r['arm_have_auto_pruned'] or {}).get('verified'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
