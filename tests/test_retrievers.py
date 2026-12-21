"""Tests for BM25, TF-IDF cosine, Hybrid RRF retrievers, and evidence coverage."""

from __future__ import annotations

from evalgate.chunkers import chunk_documents
from evalgate.retrievers import build_retriever, compute_evidence_coverage, tokenize
from evalgate.schemas import ChunkerConfig, Document, RetrieverConfig


def test_tokenizer_preserves_codes_and_splits_subparts() -> None:
    toks = tokenize("HTTP 429 returns ERR_RATE_LIMIT with X-Request-Id")
    assert "429" in toks
    assert "err_rate_limit" in toks
    assert "rate" in toks
    assert "x-request-id" in toks


def test_all_retrievers_rank_relevant_doc_first(sample_documents: list[Document]) -> None:
    chunks = chunk_documents(
        sample_documents, ChunkerConfig(kind="heading", chunk_size=80, overlap=10)
    )
    for kind in ("bm25", "tfidf", "hybrid"):
        retriever = build_retriever(chunks, RetrieverConfig(kind=kind, top_k=2))
        hits = retriever.retrieve("What error code returns on HTTP 429?", top_k=2)
        assert hits
        assert hits[0].chunk.doc_id == "rate_doc"
        assert hits[0].rank == 1


def test_evidence_coverage_distinguishes_supported_vs_missing(
    sample_documents: list[Document],
) -> None:
    chunks = chunk_documents(
        sample_documents, ChunkerConfig(kind="heading", chunk_size=80, overlap=10)
    )
    retriever = build_retriever(chunks, RetrieverConfig(kind="hybrid", top_k=2))
    supported_hits = retriever.retrieve("full refund within 14 calendar days", top_k=2)
    missing_hits = retriever.retrieve("HIPAA Business Associate Agreement hospitals", top_k=2)

    assert compute_evidence_coverage("full refund within 14 calendar days", supported_hits) >= 0.8
    assert (
        compute_evidence_coverage("HIPAA Business Associate Agreement hospitals", missing_hits)
        < 0.3
    )
