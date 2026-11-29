"""Retry only connection establishment refusals, never response/read failures."""
from __future__ import annotations

import time
import urllib.error


def open_with_refusal_retry(opener, request, *, timeout, retries=0, on_retry=None):
    """Keep one inference authorization; refused connections sent no request.

    Only exceptions raised while opening qualify. Reading the returned response
    stays outside this loop. HTTP errors, timeouts and resets are ambiguous and
    must propagate. Callers record retry events before sleeping/reconnecting.
    """
    if type(retries) is not int or retries < 0:
        raise ValueError("connection_retries must be a non-negative integer")
    for attempt in range(retries + 1):
        try:
            return opener(request, timeout=timeout)
        except urllib.error.URLError as exc:
            if not isinstance(exc.reason, ConnectionRefusedError) or attempt == retries:
                raise
            delay = min(2 ** attempt, 8)
            if on_retry is not None:
                on_retry(attempt + 1, delay)
            time.sleep(delay)
