"""Tests for the model-driven lemma proposer (no engine, no kernel)."""

from __future__ import annotations

import json

from ach.proving.decomposer import LemmaProposer, parse_lemma_reply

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
            from ach.inference.base import InferenceResult
            from ach.core.types import StepStats

            Engine.last_prompt = prompt
            return InferenceResult(
                text=text, stats=StepStats(total_tokens=7)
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
