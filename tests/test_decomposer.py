"""Tests for the model-driven lemma proposer (no engine, no kernel)."""

from __future__ import annotations

import json

from ach.proving.decomposer import LemmaProposer, parse_lemma_plan, parse_lemma_reply

ROOT = "theorem main_thm : P := by"
L1 = "theorem aux_1 : forall n : Nat, n + 0 = n := by\n  exact Nat.add_zero"
L2 = "lemma helper_two : 1 = 1 := by rfl"

REPLY = '{"lemmas": %s}' % json.dumps([L1, L2])


def test_parse_valid_reply():
    out = parse_lemma_reply(REPLY, base_name="main_thm", max_width=4)
    assert len(out) == 2
    # Canonical renaming: collisions with the root are impossible.
    assert out[0].startswith("theorem main_thm_aux1 ")
    assert out[1].startswith("lemma main_thm_aux2 ")


def test_parse_tolerates_fences_and_prose():
    text = "Here is my plan:\n```json\n" + REPLY + "\n```\nHope this helps!"
    assert parse_lemma_reply(text, base_name="m", max_width=4) != []


def test_parse_rejects_garbage():
    assert parse_lemma_reply("", base_name="m", max_width=4) == []
    assert parse_lemma_reply("no json here", base_name="m", max_width=4) == []
    assert parse_lemma_reply('{"lemmas": 42}', base_name="m", max_width=4) == []


def test_parse_drops_incomplete_and_sorry():
    bad = '{"lemmas": %s}' % json.dumps(
        ["theorem x : P := by", "theorem y : Q := by sorry", L2]
    )
    out = parse_lemma_reply(bad, base_name="m", max_width=4)
    assert [item.split()[1] for item in out] == ["m_aux1"]


def test_parse_dedupes_by_proposition():
    twin = L1.replace("aux_1", "whatever")
    reply = '{"lemmas": %s}' % json.dumps([L1, twin])
    out = parse_lemma_reply(reply, base_name="m", max_width=4)
    assert len(out) == 1


def test_parse_caps_width():
    reply = '{"lemmas": %s}' % json.dumps(
        [L1, L2, "theorem third : True := by trivial"]
    )
    out = parse_lemma_reply(reply, base_name="m", max_width=2)
    assert len(out) == 2


def _scripted_engine(text: str):
    class Engine:
        last_prompt = ""

        def infer(self, prompt, budget=None, response_format=None):
            from ach.core.types import StepStats
            from ach.inference.base import InferenceResult

            Engine.last_prompt = prompt
            return InferenceResult(
                text=text, stats=StepStats(total_tokens=7)
            )

    return Engine()


def _degenerate_engine(texts: list[str]):
    """Yields each reply once, then repeats the last one forever.

    Each draw reports a different token count so tests can assert that
    retried draws are all charged, not just the successful one.
    """

    class Engine:
        last_prompt = ""
        calls = 0

        def infer(self, prompt, budget=None, response_format=None):
            from ach.core.types import StepStats
            from ach.inference.base import InferenceResult

            Engine.last_prompt = prompt
            Engine.calls += 1
            text = texts[min(Engine.calls - 1, len(texts) - 1)]
            return InferenceResult(
                text=text, stats=StepStats(total_tokens=100 * Engine.calls)
            )

    return Engine()


def test_proposer_builds_prompt_and_counts_tokens():
    engine = _scripted_engine(REPLY)
    proposer = LemmaProposer(engine, max_width=4)
    lemmas = proposer.propose(ROOT)
    assert len(lemmas) == 2
    assert "theorem main_thm : P := by" in engine.last_prompt
    assert proposer.last_tokens == 7


def test_proposer_validation():
    assert LemmaProposer(_scripted_engine(""), max_width=4).propose(ROOT) == []


# -- Lean-native planner protocol -------------------------------------------
#
# The prover is a raw completion model: the planning prompt ends with the head
# of the first auxiliary lemma, and the reply continues the Lean file.

HEAD = "theorem main_thm_aux1 :"

LEAN_REPLY = (
    " True := by\n"
    "  trivial\n"
    "\n"
    "theorem main_thm_aux2 : 1 + 1 = 2 := by\n"
    "  norm_num\n"
)


def test_parse_plan_extracts_continuation_declarations():
    out = parse_lemma_plan(HEAD + LEAN_REPLY, base_name="main_thm", max_width=4)
    assert len(out) == 2
    assert out[0].startswith("theorem main_thm_aux1 ")
    assert "True" in out[0]
    assert out[1].startswith("theorem main_thm_aux2 ")
    assert "1 + 1 = 2" in out[1]


def test_parse_plan_drops_incomplete_and_sorry():
    text = (
        "theorem a_aux1 : P := by sorry\n"
        "theorem a_aux2 : True := by trivial\n"
        "theorem a_aux3 : Q := by"
    )
    out = parse_lemma_plan(text, base_name="a", max_width=4)
    assert len(out) == 1
    assert out[0].split()[1] == "a_aux1"  # survivor renamed into sequence
    assert "True" in out[0]


def test_parse_plan_dedupes_by_proposition():
    text = (
        "theorem x_aux1 : 1 = 1 := by rfl\n"
        "theorem x_other : 1 = 1 := by rfl\n"
    )
    out = parse_lemma_plan(text, base_name="x", max_width=4)
    assert len(out) == 1


def test_parse_plan_caps_width():
    text = (
        "theorem x_aux1 : True := by trivial\n"
        "theorem x_aux2 : 1 = 1 := by rfl\n"
        "theorem x_aux3 : 2 = 2 := by rfl\n"
    )
    out = parse_lemma_plan(text, base_name="x", max_width=2)
    assert len(out) == 2


def test_parse_plan_trims_prose_after_proof():
    text = (
        "theorem x_aux1 : True := by trivial\n"
        "Now the second helper fact:\n"
        "theorem x_aux2 : 1 = 1 := by rfl\n"
    )
    out = parse_lemma_plan(text, base_name="x", max_width=4)
    assert len(out) == 2
    assert "Now the second" not in out[0]


def test_parse_plan_rejects_garbage():
    assert parse_lemma_plan("", base_name="m", max_width=4) == []
    assert parse_lemma_plan("no lean here", base_name="m", max_width=4) == []
    assert (
        parse_lemma_plan("theorem only_head : P := by", base_name="m", max_width=4)
        == []
    )


def test_proposer_prefills_first_lemma_head():
    engine = _scripted_engine(LEAN_REPLY)
    proposer = LemmaProposer(engine, max_width=4)
    lemmas = proposer.propose(ROOT)
    assert len(lemmas) == 2
    assert engine.last_prompt.rstrip().endswith(HEAD)
    assert "theorem main_thm : P := by" in engine.last_prompt
    assert proposer.last_tokens == 7


def test_proposer_json_reply_still_understood():
    # A model that answers with JSON despite the Lean framing is not punished.
    engine = _scripted_engine(REPLY)
    proposer = LemmaProposer(engine, max_width=4)
    assert len(proposer.propose(ROOT)) == 2


# -- Retry semantics (v18 planner) -------------------------------------------
#
# A single raw draw of the completion model can degenerate into
# sorry-regurgitation; the proposer re-draws until one parses. Every draw
# is charged (tokens and plan_calls), so retries cannot hide their cost.

SORRY_LOOP = (
    "theorem lean_workbook_plus_58435 : P := by sorry\n"
    "theorem lean_workbook_plus_58436 : Q := by sorry\n"
)


def test_proposer_retries_until_one_draw_parses():
    engine = _degenerate_engine([SORRY_LOOP, LEAN_REPLY])
    proposer = LemmaProposer(engine, max_width=4, tries=3)
    lemmas = proposer.propose(ROOT)
    assert len(lemmas) == 2
    assert proposer.last_draws == 2  # stopped at the first good draw
    assert proposer.last_tokens == 300  # 100 + 200: both draws charged


def test_proposer_retry_exhaustion_charges_every_draw():
    engine = _degenerate_engine([SORRY_LOOP])
    proposer = LemmaProposer(engine, max_width=4, tries=3)
    assert proposer.propose(ROOT) == []
    assert proposer.last_draws == 3
    assert proposer.last_tokens == 600  # 100 + 200 + 300


def test_proposer_good_first_draw_makes_one_call_despite_tries():
    engine = _degenerate_engine([LEAN_REPLY])
    proposer = LemmaProposer(engine, max_width=4, tries=3)
    assert len(proposer.propose(ROOT)) == 2
    assert proposer.last_draws == 1


def test_proposer_default_is_single_draw():
    # The pre-v18 behavior every earlier experiment relied on.
    proposer = LemmaProposer(_scripted_engine(SORRY_LOOP), max_width=4)
    assert proposer.propose(ROOT) == []
    assert proposer.last_draws == 1
    assert proposer.last_tokens == 7


def test_proposer_rejects_nonpositive_tries():
    import pytest

    with pytest.raises(ValueError):
        LemmaProposer(_scripted_engine(REPLY), max_width=4, tries=0)
