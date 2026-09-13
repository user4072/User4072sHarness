"""Compare running v20 full checkpoint vs v19 full on shared task_ids."""
import json

v20 = json.load(
    open("results/v20_minif2f_alloc_full_Goedel-Prover-V2-8B.Q8_0.json", encoding="utf-8")
)
v19 = json.load(
    open("results/v19_minif2f_full_Goedel-Prover-V2-8B.Q8_0.json", encoding="utf-8")
)
v20c = [r for r in v20 if not r.get("error")]
v19c = [r for r in v19 if not r.get("error")]
v19_by = {r["task_id"]: r for r in v19c}
shared = [r for r in v20c if r["task_id"] in v19_by]
print(f"v20 clean={len(v20c)} v19 clean={len(v19c)} shared={len(shared)}")

d20 = sum(1 for r in shared if r["outcomes"].get("D"))
d19 = sum(1 for r in shared if v19_by[r["task_id"]]["outcomes"].get("D"))
print(f"D on shared: v20={d20}/{len(shared)} v19={d19}/{len(shared)}")
only20 = [r["task_id"] for r in shared
          if r["outcomes"].get("D") and not v19_by[r["task_id"]]["outcomes"].get("D")]
only19 = [r["task_id"] for r in shared
          if not r["outcomes"].get("D") and v19_by[r["task_id"]]["outcomes"].get("D")]
print("only-v20-D:", only20)
print("only-v19-D:", only19)

t20 = sum(r.get("tokens") or 0 for r in shared)
t19 = sum(v19_by[r["task_id"]].get("tokens") or 0 for r in shared)
s20 = sum(r.get("samples") or 0 for r in shared)
s19 = sum(v19_by[r["task_id"]].get("samples") or 0 for r in shared)
dec19 = sum(1 for r in shared if v19_by[r["task_id"]].get("structure") == "decomposition")
print(f"tokens shared: v20={t20} v19={t19} ratio={t20/t19:.3f}")
print(f"samples shared: v20={s20} v19={s19} ratio={s20/s19:.3f}")
print(f"v19 decomposed on shared: {dec19} (v20: 0 so far)")
