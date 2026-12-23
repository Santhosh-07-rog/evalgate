"""Zero-cost deterministic signed feature-hash embedder over word and char n-grams."""

from __future__ import annotations

import hashlib
import re

from evalgate.embeddings.base import l2_normalize

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")


def _feature_bucket(feature: str, dimensions: int) -> tuple[int, float]:
    """Deterministically map a feature string to (bucket_index, sign in {-1, +1})."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, byteorder="big")
    bucket = raw % dimensions
    sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
    return bucket, sign


def _extract_features(text: str) -> list[tuple[str, float]]:
    """Extract word unigrams and bounded character 3..5-grams for morphology resilience."""
    lowered = text.lower().strip()
    if not lowered:
        return []
    compact = _WS_RE.sub(" ", lowered)
    features: list[tuple[str, float]] = []

    for word in _WORD_RE.findall(compact):
        features.append((f"w:{word}", 1.5))
        padded = f"<{word}>"
        for n in (3, 4, 5):
            if len(padded) < n:
                continue
            for idx in range(len(padded) - n + 1):
                features.append((f"c{n}:{padded[idx : idx + n]}", 0.6))
    return features


class HashNGramEmbedder:
    """Offline fixed-dimension embedding model using signed feature hashing.

    Gives CI a deterministic, $0 dense-vector baseline that captures subword
    morphology (e.g., verify/verification, revoke/revocation, expire/expiry)
    behind the same `EmbeddingProvider` interface as Ollama and API embeddings.
    """

    def __init__(self, dimensions: int = 256, model_name: str = "hash-ngram-256") -> None:
        if dimensions < 16:
            raise ValueError("dimensions must be >= 16")
        self._dimensions = dimensions
        self.model_name = model_name

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dimensions
            for feature, weight in _extract_features(text):
                bucket, sign = _feature_bucket(feature, self._dimensions)
                vec[bucket] += sign * weight
            vectors.append(l2_normalize(vec))
        return vectors
