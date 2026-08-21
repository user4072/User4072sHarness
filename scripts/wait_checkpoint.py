"""Poll a benchmark checkpoint file until it reaches a target task count.

Usage: python scripts/wait_checkpoint.py <checkpoint.json> <target> [interval_s] [stall_polls]

Exits 0 when the checkpoint holds at least ``target`` distinct tasks, and 2
when no progress is seen for ``stall_polls`` consecutive polls (the run is
presumed dead). Designed to be disposable: killing it never affects the run.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def main() -> int:
    path = Path(sys.argv[1])
    target = int(sys.argv[2])
    interval = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    stall_limit = int(sys.argv[4]) if len(sys.argv) > 4 else 20

    last = -1
    stalls = 0
    while True:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            done = len({row["task_id"] for row in data.get("rows", [])})
        except Exception as exc:  # checkpoint mid-write or missing
            print(f"checkpoint unreadable: {exc}", flush=True)
            done = last
        stamp = time.strftime("%H:%M:%S")
        print(f"[{stamp}] {done}/{target} tasks done", flush=True)
        if done >= target:
            print("TARGET REACHED", flush=True)
            return 0
        if done == last:
            stalls += 1
            if stalls >= stall_limit:
                print("STALLED - run appears dead", flush=True)
                return 2
        else:
            stalls = 0
            last = done
        time.sleep(interval)


if __name__ == "__main__":
    sys.exit(main())
