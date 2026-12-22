"""Tests for BM25, TF-IDF cosine, Hybrid RRF retrievers, and evidence coverage."""

from __future__ import annotations

from evalgate.chunkers import chunk_documents
from evalgate.providers.mock import _extract_best_sentences
from evalgate.retrievers import (
    build_retriever,
    compute_evidence_coverage,
    compute_idf_evidence_coverage,
    tokenize,
)
from evalgate.schemas import ChunkerConfig, Document, RetrieverConfig


def test_tokenizer_preserves_codes_and_splits_subparts() -> None:
    toks = tokenize("What is Acme's HTTP 429 error ERR_RATE_LIMIT with X-Request-Id?")
    assert "429" in toks
    assert "err_rate_limit" in toks
    assert "rate" in toks
    assert "x-request-id" in toks
    assert "s" not in toks
    assert "acme" in toks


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


def test_mmr_diversity_and_idf_coverage(sample_documents: list[Document]) -> None:
    chunks = chunk_documents(
        sample_documents, ChunkerConfig(kind="heading", chunk_size=80, overlap=10)
    )
    retriever = build_retriever(chunks, RetrieverConfig(kind="hybrid", top_k=2, mmr_lambda=0.6))
    hits = retriever.retrieve("full refund calendar days", top_k=2)
    assert len(hits) == 2
    assert hits[0].chunk.doc_id == "refund_doc"

    supported_cov = compute_idf_evidence_coverage("full refund calendar days", hits, chunks)
    missing_cov = compute_idf_evidence_coverage(
        "HIPAA Business Associate Agreement hospitals", hits, chunks
    )
    assert supported_cov > missing_cov
    assert missing_cov < 0.25


def test_marginal_coverage_picks_complementary_sentences() -> None:
    doc = Document(
        doc_id="retention",
        title="Data Retention",
        text=(
            "Production records are purged within 30 calendar days after account deletion. "
            "Deletion removes production account records from active databases. "
            "Encrypted backups expire automatically on a rolling 90-day cycle."
        ),
        source_path="retention.md",
    )
    chunks = chunk_documents([doc], ChunkerConfig(kind="heading", chunk_size=120, overlap=10))
    hits = build_retriever(chunks, RetrieverConfig(kind="bm25", top_k=1)).retrieve(
        "When are production records purged and backups expired after account deletion?", top_k=1
    )
    picked = _extract_best_sentences(
        "When are production records purged and backups expired after account deletion?",
        hits,
        limit=2,
    )
    combined = " ".join(text for _, text in picked)
    assert "30 calendar days" in combined
    assert "90-day" in combined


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
