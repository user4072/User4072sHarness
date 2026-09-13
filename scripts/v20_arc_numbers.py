"""Compute the official v20 §5.7 arc numbers from the real checkpoints.

Calls the committed splice functions directly (same code that will fill
the paper block), so the numbers reported now are the numbers the paper
will get once the nofb chain is complete and the splice can run.
"""
import importlib.util
import io
import json
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

spec = importlib.util.spec_from_file_location(
    "splice_proving_paper", "scripts/splice_proving_paper.py"
)
mod = importlib.util.module_from_spec(spec)
sys.modules["splice_proving_paper"] = mod
spec.loader.exec_module(mod)


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


pilotD = load("results/v20_pilotD.json")
pilotD2 = load("results/v20_pilotD2.json")
pilotB = load("results/v20_pilotB.json")

print("== summarize(pilotD2, k=8) ==")
print(json.dumps(mod.summarize(pilotD2, 8), indent=1, default=str))
print()
print("== summarize(pilotB, k=8) ==")
print(json.dumps(mod.summarize(pilotB, 8), indent=1, default=str))
print()
print("== v20_extras(pilotD) ==")
print(json.dumps(mod.v20_extras(pilotD), indent=1, default=str))
print()
print("== v20_extras(pilotD2) ==")
print(json.dumps(mod.v20_extras(pilotD2), indent=1, default=str))
print()
print("== v20_extras(pilotB) ==")
print(json.dumps(mod.v20_extras(pilotB), indent=1, default=str))
print()
print("== v20_replay_fixed_margins(pilotD) ==")
print(json.dumps(mod.v20_replay_fixed_margins(pilotD), indent=1, default=str))
print()
print("== v20_break_even() ==")
print(mod.v20_break_even())
print()
print("== v20_paired_outcomes(pilotD2, pilotB) ==")
print(json.dumps(mod.v20_paired_outcomes(pilotD2, pilotB), indent=1, default=str))
