"""Tests for core data types and decision parsing."""

from __future__ import annotations

import json

from ach.core.agent import parse_decision
from ach.core.types import (
    AgentStatus,
    Decision,
    DecisionKind,
    Message,
    TaskState,
)


def test_parse_decision_json_answer():
    raw = json.dumps({"action": "ANSWER", "content": "42"})
    decision = parse_decision(raw)
    assert decision.kind is DecisionKind.ANSWER
    assert decision.content == "42"


def test_parse_decision_answer_key_without_action():
    raw = json.dumps({"answer": 402})
    decision = parse_decision(raw)
    assert decision.kind is DecisionKind.ANSWER
    assert decision.content == "402"


def test_parse_decision_critic_shape():
    raw = json.dumps({"verdict": "INCORRECT", "correction": "391"})
    decision = parse_decision(raw)
    assert decision.kind is DecisionKind.ANSWER
    assert decision.verdict == "INCORRECT"
    assert decision.correction == "391"


def test_parse_decision_plain_text_is_answer():
    decision = parse_decision("just some text")
    assert decision.kind is DecisionKind.ANSWER
    assert decision.content == "just some text"


def test_parse_decision_unknown_action_falls_back_to_continue():
    raw = json.dumps({"action": "NOT_A_REAL_ACTION", "content": "x"})
    decision = parse_decision(raw)
    assert decision.kind is DecisionKind.CONTINUE


def test_parse_decision_malformed_json_does_not_raise():
    decision = parse_decision("{not valid json}")
    assert decision.kind is DecisionKind.CONTINUE

def test_parse_decision_empty_is_continue():
    decision = parse_decision("")
    assert decision.kind is DecisionKind.CONTINUE

def test_parse_decision_final_key_variant():
    raw = json.dumps({"final": "260"})
    decision = parse_decision(raw)
    assert decision.kind is DecisionKind.ANSWER
    assert decision.content == "260"

def test_parse_decision_final_answer_key_variant():
    raw = json.dumps({"final_answer": "160"})
    decision = parse_decision(raw)
    assert decision.kind is DecisionKind.ANSWER
    assert decision.content == "160"

def test_parse_decision_truncated_json_recovers_answer():
    # Token cap hit mid-string: the answer inside must not be lost.
    decision = parse_decision('{"action": "ANSWER", "content": "18"')
    assert decision.kind is DecisionKind.ANSWER
    assert decision.content == "18"

def test_parse_decision_truncated_json_no_content_is_continue():
    decision = parse_decision('{"action": "ANSWER", "con')
    assert decision.kind is DecisionKind.CONTINUE

def test_parse_decision_carries_reasoning():
    raw = json.dumps({"action": "ANSWER", "content": "4"})
    decision = parse_decision(raw, reasoning="2+2 is 4")
    assert decision.reasoning == "2+2 is 4"


def test_task_state_lifecycle():
    task = TaskState(id="t1", goal="do something")
    assert not task.is_complete()
    task.mark_complete()
    assert task.is_complete()
    assert task.progress == 1.0
    assert task.uncertainty == 0.0


def test_task_state_failed():
    task = TaskState(id="t2", goal="x")
    task.mark_failed()
    assert task.is_complete()
    assert task.state == "FAILED"


def test_message_to_dict_roundtrip():
    msg = Message(sender="a", receiver="b", goal="g", claim="c")
    d = msg.to_dict()
    assert d["sender"] == "a"
    assert d["receiver"] == "b"
    assert d["goal"] == "g"
    assert d["claim"] == "c"


def test_agent_status_values():
    assert AgentStatus.ACTIVE.value == "ACTIVE"
    assert AgentStatus.TERMINATED.value == "TERMINATED"


def test_decision_defaults():
    d = Decision()
    assert d.kind is DecisionKind.CONTINUE
    assert d.content == ""
    assert d.messages == []
