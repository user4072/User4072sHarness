"""Read v20 pilot D, D2, B checkpoints and print the three-way comparison."""
import io
import json
import sys
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def armcount(recs, arm):
    return sum(1 for r in recs if r.get("outcomes", {}).get(arm))

def name(r):
    return r.get("theorem_name") or r.get("task_id", "?")

def stats(recs, label):
    n = len(recs)
    samples = sum(r.get("samples", 0) for r in recs)
    tokens = sum(r.get("tokens", 0) for r in recs)
    plans = sum(r.get("plan_calls", 0) for r in recs)
    dec = sum(1 for r in recs for _ in (r.get("allocator") or {}).get("decisions", []))
    maxd = 0
    nodes = 0
    for r in recs:
        for nd in (r.get("dag") or {}).get("nodes", []):
            nodes += 1
            maxd = max(maxd, nd.get("depth", 0))
    print(f"{label}: n={n} A={armcount(recs,'A')} B={armcount(recs,'B')} C={armcount(recs,'C')} D={armcount(recs,'D')}"
          f" | samples={samples} ({samples/n:.2f}/thm) tokens={tokens} ({tokens/n:.0f}/thm)"
          f" | plan_calls={plans} decisions={dec} dag_nodes={nodes} max_depth={maxd}")
    return recs

D  = stats(load("results/v20_pilotD.json"),  "Pilot D  (pre-fix allocator, degenerate refusals)")
D2 = stats(load("results/v20_pilotD2.json"), "Pilot D2 (fixed allocator + adaptive depth)")
B  = stats(load("results/v20_pilotB.json"),  "Pilot B  (fixed depth-2 policy, no allocator)")

def within(recs, label):
    rep, brk = [], []
    for r in recs:
        oc = r.get("outcomes", {})
        if not oc.get("B") and oc.get("D"):
            rep.append(name(r))
        if oc.get("B") and not oc.get("D"):
            brk.append(name(r))
    print(f"{label}: repairs(D|B=0)={len(rep)} {rep}  breaks={len(brk)} {brk}")

print()
within(D,  "D  within-run")
within(D2, "D2 within-run")
within(B,  "B  within-run")

# decision reasons per run
print()
for recs, label in ((D, "D"), (D2, "D2"), (B, "B")):
    reasons = Counter()
    for r in recs:
        for dcd in (r.get("allocator") or {}).get("decisions", []):
            reasons[dcd.get("reason", "?")] += 1
    print(f"{label} decision reasons: {dict(reasons)}")

# B's decomposed theorems: outcome
print()
print("B decomposed theorems (did structure pay?):")
for r in B:
    dg = r.get("dag") or {}
    nn = len(dg.get("nodes", []))
    if nn > 1 or r.get("plan_calls", 0) > 0:
        oc = r.get("outcomes", {})
        print(f"  {name(r)}: nodes={nn} plan_calls={r.get('plan_calls')} samples={r.get('samples')} tokens={r.get('tokens')} A/B/C/D={int(bool(oc.get('A')))}/{int(bool(oc.get('B')))}/{int(bool(oc.get('C')))}/{int(bool(oc.get('D')))}")

# cross-run per-theorem table (D arm)
print()
print("Cross-run per-theorem (proved?): name | D2(B,C,D) | B(B,C,D) | D(B,C,D)")


def _outcome(o: dict) -> str:
    return (
        f"{int(bool(o.get('B')))}/{int(bool(o.get('C')))}"
        f"/{int(bool(o.get('D')))}"
    )


for rd2, rb, rd in zip(D2, B, D):
    o2, ob, od = rd2["outcomes"], rb["outcomes"], rd["outcomes"]
    print(f"  {name(rd2):40s} D2={_outcome(o2)}  B={_outcome(ob)}  D={_outcome(od)}")

# domains
print()
doms = Counter(name(r).split("_")[0] for r in D2)
print("D2 domain mix:", dict(doms))
print("D2 task order:", [name(r) for r in D2])
