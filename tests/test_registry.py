"""Tests for the backend registry."""

from __future__ import annotations

import pytest

from ach.inference.llm import OllamaEngine
from ach.inference.mock import MockEngine
from ach.inference.registry import create_engine


def test_create_mock_engine():
    engine = create_engine("mock")
    assert isinstance(engine, MockEngine)


def test_create_ollama_engine():
    engine = create_engine("ollama:llama3.2:3b")
    assert isinstance(engine, OllamaEngine)
    assert engine.model == "llama3.2:3b"
    assert engine.response_format == "json"


def test_create_ollama_custom_base_url():
    engine = create_engine("ollama:gemma3:4b", base_url="http://other:1234")
    assert engine.base_url == "http://other:1234"
    assert engine.model == "gemma3:4b"


def test_unknown_spec_rejected():
    with pytest.raises(ValueError):
        create_engine("openai:gpt-4")


def test_empty_ollama_model_rejected():
    with pytest.raises(ValueError):
        create_engine("ollama:")
