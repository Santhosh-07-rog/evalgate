"""Embedding provider protocol and pure-Python vector similarity helpers."""

from __future__ import annotations

import math
from typing import Protocol


class EmbeddingProvider(Protocol):
    """Common interface for local feature-hash, Ollama, and API embedding models."""

    model_name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def l2_normalize(vec: list[float]) -> list[float]:
    """Scale a vector to unit L2 norm; zero vectors remain unchanged."""
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity in [-1, 1] between two dense vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if denom == 0.0:
        return 0.0
    return dot / denom
