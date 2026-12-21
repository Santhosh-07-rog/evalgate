"""Factory for LLM generation providers."""

from __future__ import annotations

from evalgate.providers.base import GenerationResponse, LLMProvider
from evalgate.providers.mock import MockProvider
from evalgate.providers.ollama import OllamaProvider
from evalgate.providers.openai_compat import OpenAICompatProvider
from evalgate.schemas import ProviderConfig


def build_provider(config: ProviderConfig, abstention_threshold: float) -> LLMProvider:
    """Build the configured LLM provider instance."""
    if config.kind == "mock":
        return MockProvider(
            model=config.model,
            mode=config.mock_mode,
            abstention_threshold=abstention_threshold,
        )
    if config.kind == "ollama":
        return OllamaProvider(config)
    if config.kind == "openai_compat":
        return OpenAICompatProvider(config)
    raise ValueError(f"Unsupported provider kind: {config.kind}")


__all__ = [
    "GenerationResponse",
    "LLMProvider",
    "MockProvider",
    "OllamaProvider",
    "OpenAICompatProvider",
    "build_provider",
]
