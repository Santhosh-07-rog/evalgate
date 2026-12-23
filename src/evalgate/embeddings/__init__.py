"""Factory for embedding providers."""

from __future__ import annotations

from evalgate.embeddings.base import EmbeddingProvider, cosine_similarity, l2_normalize
from evalgate.embeddings.char_ngram import HashNGramEmbedder
from evalgate.embeddings.ollama import OllamaEmbedder
from evalgate.embeddings.openai_compat import OpenAICompatEmbedder
from evalgate.schemas import EmbeddingConfig


def build_embedder(config: EmbeddingConfig) -> EmbeddingProvider:
    """Instantiate the configured embedding provider."""
    if config.kind == "char_ngram":
        return HashNGramEmbedder(
            dimensions=config.dimensions,
            model_name=config.model or f"hash-ngram-{config.dimensions}",
        )
    if config.kind == "ollama":
        return OllamaEmbedder(config)
    if config.kind == "openai_compat":
        return OpenAICompatEmbedder(config)
    raise ValueError(f"Unsupported embedding kind: {config.kind}")


__all__ = [
    "EmbeddingProvider",
    "HashNGramEmbedder",
    "OllamaEmbedder",
    "OpenAICompatEmbedder",
    "build_embedder",
    "cosine_similarity",
    "l2_normalize",
]
