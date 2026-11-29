"""Foreground pilot supervisor: capture worker exit status without retrying work.

Run from an independent terminal for overnight work, not an editor-owned child
process. A supervisor cannot record its own forced termination or a power loss;
a status still marked 'running' is not proof the process remains alive.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def supervise(command, prefix: Path):
    paths = [Path(str(prefix) + suffix) for suffix in (".stdout.log", ".stderr.log", ".execution.json")]
    # Exclusive creation preserves previous execution history, including failures.
    with paths[2].open("x", encoding="utf-8") as status_file:
        def save(status):
            status_file.seek(0)
            json.dump(status, status_file, indent=2)
            status_file.truncate()
            status_file.flush()
            os.fsync(status_file.fileno())

        status = {"state": "starting", "started_utc": datetime.datetime.now(datetime.UTC).isoformat()}
        save(status)
        try:
            with paths[0].open("x", encoding="utf-8") as stdout, paths[1].open("x", encoding="utf-8") as stderr:
                process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr,
                                           env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                status.update(state="running", worker_pid=process.pid)
                save(status)
                code = process.wait()
        except BaseException as exc:
            # No claim that the worker has stopped: it may have outlived this supervisor.
            status.update(state="supervision_interrupted", error_type=type(exc).__name__)
            save(status)
            raise
        status.update(state="exited", exit_code=code,
                      finished_utc=datetime.datetime.now(datetime.UTC).isoformat())
        save(status)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-prefix", type=Path, required=True)
    parser.add_argument("pilot_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    pilot_args = args.pilot_args
    if pilot_args[:1] == ["--"]:
        pilot_args = pilot_args[1:]
    if not pilot_args:
        parser.error("supply v21 arguments after --")
    return supervise([sys.executable, "-u", "-X", "faulthandler", "-m",
                      "experiments.pilot_minif2f", *pilot_args], args.log_prefix)


if __name__ == "__main__":
    raise SystemExit(main())
