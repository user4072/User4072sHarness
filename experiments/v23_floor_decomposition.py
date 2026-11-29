"""Four-way decomposition: best-of-K, floor, and draft finisher.

Reads a stored best-of-K stream, the empty-draft floor on the same
theorems, and the offline salvage file, and reports the partition

    both / model-only / floor-only / draft-only / none

so the model's unique contribution can be read off directly.  All
acceptance decisions are already kernel-checked in the inputs.

    python -m experiments.v23_floor_decomposition \
        --baseline results/v15_formalmath_easy_full.json \
        --floor results/v23_floor_easy_all55.json \
        --salvage results/v23_formalmath_salvage.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: str) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True,
                        help="stored stream with first_success or outcomes.B")
    parser.add_argument("--floor", required=True,
                        help="floor JSON with theorem_name and solved")
    parser.add_argument("--salvage", required=True,
                        help="offline salvage JSON with salvaged per theorem")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    base = load(args.baseline)
    floor = {r["theorem_name"]: bool(r.get("solved")) for r in load(args.floor)}
    salvage = {r["theorem_name"]: bool(r.get("salvaged"))
               for r in load(args.salvage)}

    def b_solved(r: dict) -> bool:
        if "outcomes" in r:
            return bool(r["outcomes"].get("B"))
        return r.get("first_success") is not None

    names = [r["theorem_name"] for r in base]
    missing = [n for n in names if n not in floor]
    b = {n for n in names if b_solved(next(r for r in base if r["theorem_name"] == n))}
    f = {n for n in names if floor.get(n)}
    s = {n for n in names if salvage.get(n)}

    both = b & f
    model_only = b - f
    floor_only = f - b
    draft_only = s - b - f
    none = set(names) - b - f - s
    n = len(names)

    print(f"theorems: {n}")
    print(f"  both (B and floor):      {len(both)}")
    print(f"  model-only (B, no floor):{len(model_only)}")
    print(f"  floor-only:              {len(floor_only)}")
    print(f"  draft-only:              {len(draft_only)}")
    print(f"  none:                    {len(none)}")
    print(f"  B={len(b)} floor={len(f)} salvage={len(s)} union={n - len(none)}")
    if missing:
        print(f"  floor missing {len(missing)}: {missing[:5]}")

    if args.output:
        Path(args.output).write_text(
            json.dumps(
                {
                    "n": n,
                    "both": sorted(both),
                    "model_only": sorted(model_only),
                    "floor_only": sorted(floor_only),
                    "draft_only": sorted(draft_only),
                    "none": sorted(none),
                    "counts": {
                        "both": len(both),
                        "model_only": len(model_only),
                        "floor_only": len(floor_only),
                        "draft_only": len(draft_only),
                        "none": len(none),
                    },
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        print(f"written: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
