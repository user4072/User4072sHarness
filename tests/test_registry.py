"""Tests for the backend registry."""

from __future__ import annotations

import pytest

from ach.inference.llm import OllamaEngine
from ach.inference.mock import MockEngine
from ach.inference.openai_compat import OpenAICompatEngine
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


def test_create_openai_engine(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    engine = create_engine("openai:gpt-4o-mini")
    assert isinstance(engine, OpenAICompatEngine)
    assert engine.model == "gpt-4o-mini"
    assert engine.base_url == "https://api.openai.com/v1"
    assert engine.response_format == "json"


def test_create_openai_custom_base_url(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    engine = create_engine(
        "openai:openai/gpt-4o-mini", base_url="https://openrouter.ai/api/v1"
    )
    assert engine.base_url == "https://openrouter.ai/api/v1"
    assert engine.model == "openai/gpt-4o-mini"


def test_openai_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        create_engine("openai:gpt-4o-mini")


def test_unknown_spec_rejected():
    with pytest.raises(ValueError):
        create_engine("anthropic:claude")


def test_empty_ollama_model_rejected():
    with pytest.raises(ValueError):
        create_engine("ollama:")


def test_empty_openai_model_rejected(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    with pytest.raises(ValueError):
        create_engine("openai:")
