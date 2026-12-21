"""Information-retrieval metrics computed at document level (deduplicated ranks)."""

from __future__ import annotations

import math

from evalgate.schemas import RetrievedChunk


def _unique_doc_ids(retrieved: list[RetrievedChunk]) -> list[str]:
    """Preserve rank order while deduplicating chunks from the same document."""
    ordered: list[str] = []
    seen: set[str] = set()
    for item in retrieved:
        if item.chunk.doc_id not in seen:
            seen.add(item.chunk.doc_id)
            ordered.append(item.chunk.doc_id)
    return ordered


def recall_at_k(expected_doc_ids: list[str], retrieved: list[RetrievedChunk], k: int) -> float:
    """Fraction of expected docs present among the top-k unique retrieved doc IDs."""
    if not expected_doc_ids:
        return 1.0
    expected = set(expected_doc_ids)
    hits = set(_unique_doc_ids(retrieved)[:k]) & expected
    return len(hits) / len(expected)


def precision_at_k(expected_doc_ids: list[str], retrieved: list[RetrievedChunk], k: int) -> float:
    """Fraction of top-k retrieved chunks that belong to an expected document."""
    if not expected_doc_ids:
        return 1.0
    window = retrieved[:k]
    if not window:
        return 0.0
    expected = set(expected_doc_ids)
    hits = sum(1 for item in window if item.chunk.doc_id in expected)
    return hits / len(window)


def mrr(expected_doc_ids: list[str], retrieved: list[RetrievedChunk]) -> float:
    """Mean Reciprocal Rank of the first relevant document."""
    if not expected_doc_ids:
        return 1.0
    expected = set(expected_doc_ids)
    for rank, doc_id in enumerate(_unique_doc_ids(retrieved), start=1):
        if doc_id in expected:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(expected_doc_ids: list[str], retrieved: list[RetrievedChunk], k: int) -> float:
    """Binary-relevance Normalized Discounted Cumulative Gain at k unique documents."""
    if not expected_doc_ids:
        return 1.0
    expected = set(expected_doc_ids)
    ranked_docs = _unique_doc_ids(retrieved)[:k]
    dcg = 0.0
    for idx, doc_id in enumerate(ranked_docs, start=1):
        if doc_id in expected:
            dcg += 1.0 / math.log2(idx + 1.0)
    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(idx + 1.0) for idx in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def score_retrieval(
    expected_doc_ids: list[str],
    retrieved: list[RetrievedChunk],
    top_k: int,
) -> dict[str, float]:
    """Compute the standard retrieval metric bundle for a single case."""
    return {
        "recall_at_k": round(recall_at_k(expected_doc_ids, retrieved, top_k), 4),
        "precision_at_k": round(precision_at_k(expected_doc_ids, retrieved, top_k), 4),
        "mrr": round(mrr(expected_doc_ids, retrieved), 4),
        "ndcg_at_k": round(ndcg_at_k(expected_doc_ids, retrieved, top_k), 4),
    }
