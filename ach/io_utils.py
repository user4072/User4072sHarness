"""Atomic file writes that survive Windows replace-lock contention.

``os.replace`` on Windows raises ``PermissionError`` (WinError 5) when
another process -- antivirus, the search indexer, or a sync client --
briefly holds the destination open. On a multi-day unattended run this
is a routine event, not an error: the v19 chain was killed exactly this
way at its per-theorem library save. Writes retry with backoff,
rewriting the tmp file on every attempt so a stale tmp left by a
killed holder is never trusted.
"""

from __future__ import annotations

import os
import time
from pathlib import Path


def atomic_write(
    path: str | os.PathLike[str],
    text: str,
    *,
    attempts: int = 6,
    backoff: float = 1.0,
) -> None:
    """Write ``text`` to ``path`` via tmp+replace, retrying locked replaces.

    The default schedule retries for roughly 31 s (1+2+4+8+16 between
    tries), rewriting the tmp each time. If the lock outlives the window
    the final ``PermissionError`` is re-raised to the caller.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    for attempt in range(attempts):
        tmp.write_text(text, encoding="utf-8")
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(backoff * (2 ** attempt))
