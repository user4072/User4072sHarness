"""Tests for the miniF2F loader and the dpskcot chat engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import ach.inference.dpsk as dpsk
from ach.inference.dpsk import (
    DpskProverEngine,
    extract_code_block,
    last_declaration,
    splice_proof_body,
)
from ach.proving.harness import PROMPT_PREFIX, ProofHarness
from experiments.benchmarks.minif2f import (
    COMMON_PREAMBLE,
    MiniF2FTask,
    load_minif2f,
    split_lean4_code,
    stratified_sample,
)

# ---------------------------------------------------------------------------
# fixtures


LEAN_ROW = {
    "name": "mathd_algebra_478",
    "informal_prefix": "What is the volume ...",
    "lean4_code": (
        "import Mathlib\n"
        "import Aesop\n"
        "\n"
        "set_option maxHeartbeats 0\n"
        "\n"
        "open BigOperators Real Nat Topology Rat\n"
        "\n"
        "/-- informal statement -/\n"
        "theorem mathd_algebra_478 (b h v : ℝ) : v = 65 := by sorry"
    ),
    "problem_id": "mathd_algebra_478",
    "split": "test",
}


def _write_cache(tmp_path, rows):
    path = tmp_path / "minif2f.jsonl"
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    return str(path)


# ---------------------------------------------------------------------------
# loader


def test_split_produces_official_prompt_form(tmp_path):
    cache = _write_cache(tmp_path, [LEAN_ROW])
    (task,) = load_minif2f(cache_path=cache)
    assert task.context == COMMON_PREAMBLE
    assert task.statement.endswith(":= by")
    assert task.statement.startswith("/-- informal statement -/")
    assert "theorem mathd_algebra_478" in task.statement
    # Appending ' sorry' to the statement reproduces the official
    # formal_statement: lean4_code.split(':= by')[0] + ':= by sorry'.
    official = LEAN_ROW["lean4_code"].split(":= by")[0] + ":= by sorry"
    assert COMMON_PREAMBLE + task.statement + " sorry" == official
    assert task.task_id == "minif2f-mathd_algebra_478"
    assert task.category == "mathd"


def test_split_rejects_rows_without_theorem():
    import pytest

    with pytest.raises(ValueError):
        split_lean4_code("import Mathlib\n\n-- no theorem here")
    with pytest.raises(ValueError):
        split_lean4_code("theorem t : True := sorry")  # no ':= by'


def test_stratified_sample_covers_every_family(tmp_path):
    rows = []
    for name in (
        "mathd_a", "mathd_b", "mathd_c", "algebra_x", "imo_y", "aime_z",
    ):
        row = dict(LEAN_ROW)
        row["name"] = name
        row["lean4_code"] = row["lean4_code"].replace(
            "mathd_algebra_478", name
        )
        rows.append(row)
    cache = _write_cache(tmp_path, rows)
    tasks = load_minif2f(cache_path=cache)
    picked = stratified_sample(tasks, 4)
    assert [t.category for t in picked] == ["aime", "algebra", "imo", "mathd"]
    # limit 0 or >= len returns everything
    assert len(stratified_sample(tasks, 0)) == 6
    assert len(stratified_sample(tasks, 99)) == 6


def test_real_dataset_if_cached():
    """Runs only when the 244-row cache is present (dev machines)."""
    cache = Path("data/minif2f_test.jsonl")
    if not cache.exists():
        pytest.skip("miniF2F cache not downloaded yet (first real run "
                    "fetches it)")
    tasks = load_minif2f(cache_path=str(cache), download=False)
    assert len(tasks) == 244
    contexts = {t.context for t in tasks}
    assert contexts == {COMMON_PREAMBLE}
    assert all(t.statement.endswith(":= by") for t in tasks)


# ---------------------------------------------------------------------------
# dpsk extraction helpers


def test_extract_code_block_prefers_last_lean4():
    reply = (
        "Plan: use norm_num.\n\n```lean4\ntheorem a : False := by sorry\n```\n"
        "Better plan.\n\n```lean4\ntheorem a : True := by trivial\n```\n"
    )
    assert "trivial" in extract_code_block(reply)
    assert extract_code_block("```lean\ntheorem a : True := by trivial\n```") \
        == "theorem a : True := by trivial"
    assert extract_code_block("no fences at all") is None


def test_last_declaration_takes_final_theorem():
    formal = (
        "import Mathlib\n\ntheorem dep : 1 = 1 := by rfl\n\n"
        "theorem goal : 2 = 2 := by"
    )
    assert last_declaration(formal) == "theorem goal : 2 = 2 := by"
    # statement without a leading newline (no context)
    assert (
        last_declaration("theorem solo : True := by") == "theorem solo : True := by"
    )


def test_splice_exact_and_flexible():
    declaration = "theorem mathd_algebra_478 (b h v : ℝ) : v = 65 := by"
    block = (
        "/-- doc -/\ntheorem mathd_algebra_478 (b h v : ℝ) : v = 65 := by\n"
        "  norm_num\n  ring_nf"
    )
    body, found, multi = splice_proof_body(block, declaration)
    assert found and not multi
    assert body == "\n  norm_num\n  ring_nf"

    # Re-wrapped signature still splices (whitespace-flexible match).
    wrapped = (
        "theorem mathd_algebra_478 (b h v : ℝ)\n    : v = 65 := by\n"
        "  norm_num"
    )
    body, found, multi = splice_proof_body(wrapped, declaration)
    assert found
    assert body == "\n  norm_num"


def test_splice_rejects_drift_and_flags_extra_declarations():
    declaration = "theorem goal : 2 = 2 := by"
    # Statement drift: the model changed the goal; nothing may be spliced.
    body, found, multi = splice_proof_body(
        "theorem goal : 3 = 3 := by\n  rfl", declaration
    )
    assert body == "" and not found
    # Extra declarations before the header: spliced, but counted.
    block = (
        "theorem helper : 1 = 1 := by rfl\n\n"
        "theorem goal : 2 = 2 := by\n  rfl"
    )
    body, found, multi = splice_proof_body(block, declaration)
    assert found and multi
    assert body == "\n  rfl"


# ---------------------------------------------------------------------------
# engine transport (urlopen monkeypatched)


class _FakeResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _patch_chat(monkeypatch, replies):
    """Capture /api/chat payloads; serve canned replies in order."""
    captured: list[dict] = []

    def fake_urlopen(request, timeout=None):
        captured.append(json.loads(request.data.decode("utf-8")))
        return _FakeResponse(
            {
                "message": {"role": "assistant", "content": replies.pop(0)},
                "prompt_eval_count": 700,
                "eval_count": 120,
            }
        )

    monkeypatch.setattr(dpsk.urllib.request, "urlopen", fake_urlopen)
    return captured


TASK = MiniF2FTask(
    task_id="minif2f-mathd_algebra_478",
    theorem_name="mathd_algebra_478",
    context=COMMON_PREAMBLE,
    statement=(
        "/-- volume of a cone -/\n"
        "theorem mathd_algebra_478 (b h v : ℝ) : v = 65 := by"
    ),
    category="mathd",
)


def test_prove_builds_official_message_and_splices(monkeypatch):
    engine = DpskProverEngine("goedel")
    reply = (
        "Plan: compute the volume.\n\n```lean4\n"
        "/-- volume of a cone -/\n"
        "theorem mathd_algebra_478 (b h v : ℝ) : v = 65 := by\n"
        "  norm_num\n```\n"
    )
    captured = _patch_chat(monkeypatch, [reply])
    prompt = PROMPT_PREFIX + TASK.context + TASK.statement
    result = engine.infer(prompt)

    assert len(captured) == 1
    message = captured[0]["messages"][0]["content"]
    # The official dpskcot message, byte-for-byte in its statement form.
    formal = (
        TASK.context + TASK.statement + " sorry"
    )
    assert message == (
        "Complete the following Lean 4 code:\n\n"
        f"```lean4\n{formal}```\n\n"
        "Before producing the Lean 4 code to formally prove the given "
        "theorem, provide a detailed proof plan outlining the main proof "
        "steps and strategies.\n"
        "The plan should highlight key ideas, intermediate lemmas, and "
        "proof structures that will guide the construction of the final "
        "formal proof."
    )
    options = captured[0]["options"]
    assert options["temperature"] == 1.0 and options["top_p"] == 0.95
    assert result.text == "\n  norm_num"  # the spliced body
    assert result.stats.total_tokens == 820
    assert engine.counters["prove_calls"] == 1
    assert engine.counters["block_found"] == 1
    assert engine.counters["header_found"] == 1


def test_prove_without_block_is_a_failed_sample(monkeypatch):
    engine = DpskProverEngine("goedel")
    _patch_chat(monkeypatch, ["I cannot prove this."])
    result = engine.infer(PROMPT_PREFIX + TASK.context + TASK.statement)
    assert result.text == ""
    assert engine.counters["block_found"] == 0
    assert result.meta["block_found"] is False


def test_truncated_reply_is_reported_without_inventing_proof(monkeypatch):
    from ach.core.types import StepStats
    from ach.inference.base import InferenceResult

    engine = DpskProverEngine("goedel")
    response = InferenceResult(
        text="Plan continues without a completed Lean block",
        stats=StepStats(prompt_tokens=289, completion_tokens=4096, total_tokens=4385),
        meta={"done_reason": "length"},
    )
    monkeypatch.setattr(engine, "_chat", lambda message: response)
    result = engine.infer(PROMPT_PREFIX + TASK.context + TASK.statement)
    assert result.text == ""
    assert result.meta["done_reason"] == "length"
    assert result.meta["block_found"] is False
    assert result.meta["header_found"] is False
    assert result.stats.total_tokens == 4385


def test_planner_prompt_passes_through(monkeypatch):
    engine = DpskProverEngine("goedel")
    captured = _patch_chat(
        monkeypatch, ['```lean4\ntheorem aux1 : 1 = 1 := by rfl\n```']
    )
    result = engine.infer("import Mathlib\n\n-- Plan: first prove 2 to 4")
    assert captured[0]["messages"][0]["content"].startswith("import Mathlib")
    assert "theorem aux1" in result.text
    assert engine.counters["planner_calls"] == 1


# ---------------------------------------------------------------------------
# end-to-end with the real ProofHarness


class ScriptedVerifier:
    """Accepts any command block containing GOODMARK."""

    def __init__(self):
        self.checked = []

    def check(self, code, env=None):
        self.checked.append(code)
        ok = "GOODMARK" in code
        return _vr(ok)


def _vr(ok):
    from ach.inference.lean_repl import VerifyResult

    return VerifyResult(verified=ok, errors=[] if ok else ["tactic failed"])


def test_harness_direct_phase_over_chat_protocol(monkeypatch):
    """A dpskcot chat reply flows through ProofHarness unchanged."""
    engine = DpskProverEngine("goedel")
    reply = (
        "Plan.\n\n```lean4\n"
        "theorem mathd_algebra_478 (b h v : ℝ) : v = 65 := by\n"
        "  exact GOODMARK\n```\n"
    )
    _patch_chat(monkeypatch, [reply])
    verifier = ScriptedVerifier()
    harness = ProofHarness(engine, verifier, k_direct=1)
    record = harness.solve(
        context=TASK.context,
        statement=TASK.statement,
        task_id=TASK.task_id,
        theorem_name=TASK.theorem_name,
    )
    # First sample verified -> all arms true, no decomposition spent.
    assert record["outcomes"] == {"A": True, "B": True, "C": True, "D": True}
    assert record["samples"] == 1
    # The kernel saw the ORIGINAL statement + spliced body.
    assert verifier.checked[-1] == TASK.statement + "\n  exact GOODMARK"
