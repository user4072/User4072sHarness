"""Lock-tolerant atomic writes (the WinError-5 crash of the v19 chain).

The chain died when an external holder (AV / indexer) locked the lemma
library during ``os.replace``. These tests pin the recovery contract:
one transient lock is retried through, a persistent lock re-raises, and
``LemmaLibrary.save`` inherits both behaviors.
"""

import json
import os

import pytest

from ach.io_utils import atomic_write


def _flaky_replace(calls: dict, fail_first: int = 1):
    real_replace = os.replace

    def replace(src, dst):
        if calls["n"] < fail_first:
            calls["n"] += 1
            raise PermissionError(5, "Access is denied")
        calls["n"] += 1
        return real_replace(src, dst)

    return replace


class TestAtomicWrite:
    def test_retries_then_succeeds(self, monkeypatch, tmp_path):
        """A one-shot replace lock is retried through, not fatal."""
        calls = {"n": 0}
        monkeypatch.setattr(
            "ach.io_utils.os.replace", _flaky_replace(calls, fail_first=1)
        )
        monkeypatch.setattr("ach.io_utils.time.sleep", lambda _s: None)

        target = tmp_path / "state.json"
        atomic_write(target, '{"ok": true}')

        assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}
        assert calls["n"] == 2  # one lock, one success
        assert not (tmp_path / "state.json.tmp").exists()

    def test_lock_longer_than_window_still_lands(self, monkeypatch, tmp_path):
        """A lock outlasting one attempt but not the window still lands."""
        calls = {"n": 0}
        monkeypatch.setattr(
            "ach.io_utils.os.replace", _flaky_replace(calls, fail_first=3)
        )
        monkeypatch.setattr("ach.io_utils.time.sleep", lambda _s: None)

        target = tmp_path / "state.json"
        atomic_write(target, "payload")

        assert target.read_text(encoding="utf-8") == "payload"
        assert calls["n"] == 4

    def test_raises_when_lock_persists(self, monkeypatch, tmp_path):
        """A lock outliving the whole window re-raises PermissionError."""

        def locked_replace(_src, _dst):
            raise PermissionError(5, "Access is denied")

        monkeypatch.setattr("ach.io_utils.os.replace", locked_replace)
        monkeypatch.setattr("ach.io_utils.time.sleep", lambda _s: None)

        target = tmp_path / "state.json"
        with pytest.raises(PermissionError):
            atomic_write(target, "data")

        # The tmp survives as evidence of the last attempted content.
        assert (tmp_path / "state.json.tmp").read_text(encoding="utf-8") == "data"

    def test_rewrites_stale_tmp(self, monkeypatch, tmp_path):
        """A leftover tmp from a killed run is rewritten, never trusted."""
        target = tmp_path / "state.json"
        stale = tmp_path / "state.json.tmp"
        stale.write_text("STALE CONTENT FROM A KILLED RUN", encoding="utf-8")

        atomic_write(target, "fresh")

        assert target.read_text(encoding="utf-8") == "fresh"
        # The replace consumed the tmp; only fresh content ever landed.
        assert not stale.exists()


class TestLemmaLibrarySave:
    def test_save_survives_transient_lock(self, monkeypatch, tmp_path):
        """LemmaLibrary.save() retries through a one-shot replace lock."""
        from ach.proving.library import LemmaLibrary

        CTX = "import Mathlib\n\n"
        STMT = "theorem foo : forall n : Nat, n + 0 = n := by"

        lib = LemmaLibrary(tmp_path / "lib.json")
        key = lib.add(CTX, STMT, "theorem foo ... := by rfl")
        assert key is not None and len(lib.entries) == 1

        calls = {"n": 0}
        monkeypatch.setattr(
            "ach.io_utils.os.replace", _flaky_replace(calls, fail_first=1)
        )
        monkeypatch.setattr("ach.io_utils.time.sleep", lambda _s: None)

        lib.record_use(key, success=True)
        lib.save()

        on_disk = json.loads((tmp_path / "lib.json").read_text(encoding="utf-8"))
        assert on_disk[0]["uses"] == 1
        assert calls["n"] == 2

    def test_save_raises_when_lock_persists(self, monkeypatch, tmp_path):
        """A persistent lock re-raises so callers can defer or abort."""
        from ach.proving.library import LemmaLibrary

        lib = LemmaLibrary(tmp_path / "lib.json")
        lib.add(
            "import Mathlib\n\n",
            "theorem foo : forall n : Nat, n + 0 = n := by",
            "theorem foo ... := by rfl",
        )

        def locked_replace(_src, _dst):
            raise PermissionError(5, "Access is denied")

        monkeypatch.setattr("ach.io_utils.os.replace", locked_replace)
        monkeypatch.setattr("ach.io_utils.time.sleep", lambda _s: None)

        with pytest.raises(PermissionError):
            lib.save()
