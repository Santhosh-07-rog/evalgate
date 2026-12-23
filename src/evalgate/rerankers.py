"""Second-stage reranker protocol and lightweight lexical-overlap cross-scorer."""

from __future__ import annotations

from typing import Protocol

from evalgate.retrievers import tokenize
from evalgate.schemas import RerankerKind, RetrievedChunk


class Reranker(Protocol):
    """Protocol implemented by second-stage candidate rerankers."""

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]: ...


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


class LexicalOverlapReranker:
    """Zero-cost second-stage reranker rewarding heading, bigram, and term coverage.

    Blends the normalized first-stage retriever score with phrase/bigram and heading
    matches so multi-word technical terms (e.g., `tls 1.3`, `net 30`, `retry-after`)
    bubble to rank 1 behind a clean swappable `Reranker` hook.
    """

    def __init__(
        self,
        base_weight: float = 0.45,
        coverage_weight: float = 0.30,
        bigram_weight: float = 0.15,
        heading_weight: float = 0.10,
    ) -> None:
        self._base_weight = base_weight
        self._coverage_weight = coverage_weight
        self._bigram_weight = bigram_weight
        self._heading_weight = heading_weight

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        if not candidates or top_k <= 0:
            return []
        q_tokens = tokenize(query)
        q_set = set(q_tokens)
        q_bi = _bigrams(q_tokens)
        max_base = max((max(item.score, 0.0) for item in candidates), default=0.0) or 1.0

        scored: list[tuple[float, int, RetrievedChunk]] = []
        for idx, item in enumerate(candidates):
            c_tokens = tokenize(item.chunk.text)
            c_set = set(c_tokens)
            h_set = set(tokenize(item.chunk.heading)) if item.chunk.heading else set()

            base_norm = max(item.score, 0.0) / max_base
            coverage = (len(q_set & c_set) / len(q_set)) if q_set else 0.0
            bigram = (len(q_bi & _bigrams(c_tokens)) / len(q_bi)) if q_bi else 0.0
            heading = (len(q_set & h_set) / len(q_set)) if q_set else 0.0

            combined = (
                self._base_weight * base_norm
                + self._coverage_weight * coverage
                + self._bigram_weight * bigram
                + self._heading_weight * heading
            )
            scored.append((combined, -idx, item))

        scored.sort(reverse=True)
        return [
            RetrievedChunk(chunk=item.chunk, score=round(score, 6), rank=rank)
            for rank, (score, _, item) in enumerate(scored[:top_k], start=1)
        ]


def build_reranker(kind: RerankerKind) -> Reranker | None:
    """Return a reranker instance, or None when second-stage reranking is disabled."""
    if kind == "none":
        return None
    if kind == "lexical_overlap":
        return LexicalOverlapReranker()
    raise ValueError(f"Unsupported reranker kind: {kind}")
