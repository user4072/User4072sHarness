"""Backend registry: one factory for interchangeable inference engines.

Model independence (Phase 10) means the Harness must not know which engine it
runs on. ``create_engine`` builds any registered backend from a spec string,
so experiments and configs can swap models without touching harness code:

    mock                 -> deterministic in-process engine
    ollama:<model>       -> Ollama server, e.g. ollama:llama3.2:3b
    openai:<model>       -> any OpenAI-compatible /chat/completions endpoint
                            (OpenAI, OpenRouter, Groq, vLLM, LM Studio, ...)

``base_url`` defaults per backend when omitted: localhost:11434 for ollama,
https://api.openai.com/v1 for openai.
"""

from __future__ import annotations

from ach.inference.base import InferenceEngine
from ach.inference.llm import OllamaEngine
from ach.inference.mock import MockEngine
from ach.inference.openai_compat import OpenAICompatEngine

OLLAMA_DEFAULT_URL = "http://localhost:11434"
OPENAI_DEFAULT_URL = "https://api.openai.com/v1"


def create_engine(spec: str, base_url: str | None = None) -> InferenceEngine:
    """Create an inference engine from a spec string.

    Raises ValueError for unknown specs.
    """
    if spec == "mock":
        return MockEngine()
    if spec.startswith("ollama:"):
        model = spec[len("ollama:") :]
        if not model:
            raise ValueError("ollama spec needs a model: ollama:<model>")
        return OllamaEngine(
            model=model,
            base_url=base_url or OLLAMA_DEFAULT_URL,
            response_format="json",
        )
    if spec.startswith("openai:"):
        model = spec[len("openai:") :]
        if not model:
            raise ValueError("openai spec needs a model: openai:<model>")
        return OpenAICompatEngine(
            model=model,
            base_url=base_url or OPENAI_DEFAULT_URL,
            response_format="json",
        )
    raise ValueError(f"unknown engine spec: {spec}")
