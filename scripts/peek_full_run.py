"""Quick interim stats for the running v20 full-244 allocator checkpoint."""
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else (
    "results/v20_minif2f_alloc_full_Goedel-Prover-V2-8B.Q8_0.json"
)
recs = json.load(open(path, encoding="utf-8"))
clean = [r for r in recs if not r.get("error")]
n = len(clean)


def out(r, arm):
    return bool((r.get("outcomes") or {}).get(arm))


A = sum(1 for r in clean if out(r, "A"))
B = sum(1 for r in clean if out(r, "B"))
C = sum(1 for r in clean if out(r, "C"))
D = sum(1 for r in clean if out(r, "D"))
tok = sum(r.get("tokens") or 0 for r in clean)
samples = sum(r.get("samples") or 0 for r in clean)
print(f"clean={n} errors={len(recs)-n} remaining={244-len(recs)}")
print(f"A={A} B={B} C={C} D={D}  (acc: A={A/n:.3f} B={B/n:.3f} C={C/n:.3f} D={D/n:.3f})")
print(f"tokens={tok} ({tok/n:.0f}/thm)  samples={samples} ({samples/n:.2f}/thm)")

# Allocator summary
acts = {}
margins = []
for r in clean:
    for d in r["allocator"].get("decisions") or []:
        a = d.get("action") or "none"
        acts[a] = acts.get(a, 0) + 1
        m = d.get("margin")
        if m is not None:
            margins.append((d.get("p_hat"), m, d.get("reason") or ""))
print("allocator actions:", sum(acts.values()), acts)
for m in margins:
    print("  margin p_hat=%s m=%s reason=%s" % m)

# Purchases (decompose bought via negative margin) vs refusals detail
for r in clean:
    for d in r["allocator"].get("decisions") or []:
        if d.get("action") in ("decompose", "sample"):
            print("PURCHASE", r["task_id"], d)
refusal_rows = [
    (r["task_id"], d.get("p_hat"), (d.get("margins") or {}).get("decompose"),
     d.get("reason"))
    for r in clean
    for d in (r["allocator"].get("decisions") or [])
    if d.get("action") == "prune"
]
if refusal_rows:
    print("refusals (task, p_hat, decompose margin, reason):")
    for row in refusal_rows:
        print("  ", row)

# Current run-level state
last = clean[-1]["allocator"] if clean else {}
print(
    "run-level: p_hat=%s successes=%s failures=%s"
    % (last.get("p_hat"), last.get("successes"), last.get("failures"))
)

# Depth / structure
def sget(r, k, default=0):
    s = r.get("structure")
    return s.get(k, default) if isinstance(s, dict) else default


maxd = max(sget(r, "max_depth_reached", 0) for r in clean)
dec_n = sum(1 for r in clean if sget(r, "decomposed", False))
plan_calls = sum(r.get("plan_calls") or 0 for r in clean)
fb = sum(r.get("feedback_uses") or 0 for r in clean)
paths = {}
for r in clean:
    p = " -> ".join((r.get("states") or {}).get("path") or ["?"])
    paths[p] = paths.get(p, 0) + 1
print(f"max_depth_reached(max)={maxd} decomposed={dec_n} plan_calls={plan_calls} feedback_uses={fb}")
print("paths:", paths)

# D vs B repairs/breaks (within-run)
only_b = [r["task_id"] for r in clean if out(r, "B") and not out(r, "D")]
only_d = [r["task_id"] for r in clean if out(r, "D") and not out(r, "B")]
print(f"repairs(D only)={len(only_d)} {only_d}")
print(f"breaks(B only)={len(only_b)} {only_b}")
