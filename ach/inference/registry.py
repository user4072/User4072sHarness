"""Backend registry: one factory for interchangeable inference engines.

Model independence (Phase 10) means the Harness must not know which engine it
runs on. ``create_engine`` builds any registered backend from a spec string,
so experiments and configs can swap models without touching harness code:

    mock                 -> deterministic in-process engine
    ollama:<model>       -> local Ollama server, e.g. ollama:llama3.2:3b
"""

from __future__ import annotations

from ach.inference.base import InferenceEngine
from ach.inference.llm import OllamaEngine
from ach.inference.mock import MockEngine


def create_engine(spec: str, base_url: str = "http://localhost:11434") -> InferenceEngine:
    """Create an inference engine from a spec string.

    Raises ValueError for unknown specs.
    """
    if spec == "mock":
        return MockEngine()
    if spec.startswith("ollama:"):
        model = spec[len("ollama:") :]
        if not model:
            raise ValueError("ollama spec needs a model: ollama:<model>")
        return OllamaEngine(model=model, base_url=base_url, response_format="json")
    raise ValueError(f"unknown engine spec: {spec}")
