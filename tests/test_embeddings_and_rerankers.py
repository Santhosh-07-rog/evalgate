"""Tests for dense embeddings, 3-way Hybrid RRF, and second-stage reranking."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from evalgate.chunkers import chunk_documents
from evalgate.embeddings import (
    HashNGramEmbedder,
    OllamaEmbedder,
    OpenAICompatEmbedder,
    cosine_similarity,
)
from evalgate.rerankers import LexicalOverlapReranker, build_reranker
from evalgate.retrievers import DenseCosineRetriever, build_retriever
from evalgate.runner import load_config, run_evaluation
from evalgate.schemas import (
    Chunk,
    ChunkerConfig,
    Document,
    EmbeddingConfig,
    RetrievedChunk,
    RetrieverConfig,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_hash_ngram_embedder_is_deterministic_normalized_and_morphological() -> None:
    embedder = HashNGramEmbedder(dimensions=256)
    vecs = embedder.embed(
        [
            "token revocation endpoint",
            "revoke compromised oauth token",
            "annual invoice tax exemption",
        ]
    )
    assert len(vecs) == 3
    for vec in vecs:
        assert len(vec) == 256
        norm = math.sqrt(sum(v * v for v in vec))
        assert norm == pytest.approx(1.0, abs=1e-6)

    assert vecs[0] == embedder.embed(["token revocation endpoint"])[0]
    related = cosine_similarity(vecs[0], vecs[1])
    unrelated = cosine_similarity(vecs[0], vecs[2])
    assert related > unrelated


def test_hash_ngram_embedder_rejects_tiny_dimensions() -> None:
    with pytest.raises(ValueError, match="dimensions"):
        HashNGramEmbedder(dimensions=8)


def test_dense_and_three_way_hybrid_retrievers(sample_documents: list[Document]) -> None:
    chunks = chunk_documents(
        sample_documents, ChunkerConfig(kind="heading", chunk_size=80, overlap=10)
    )
    dense = DenseCosineRetriever(chunks, HashNGramEmbedder(dimensions=256))
    dense_hits = dense.retrieve("HTTP 429 ERR_RATE_LIMIT quota", top_k=2)
    assert dense_hits[0].chunk.doc_id == "rate_doc"

    cfg = RetrieverConfig(
        kind="hybrid",
        top_k=2,
        bm25_weight=0.45,
        tfidf_weight=0.25,
        dense_weight=0.30,
        embedding=EmbeddingConfig(kind="char_ngram", dimensions=256),
    )
    hybrid_hits = build_retriever(chunks, cfg).retrieve("calendar days refund purchase", top_k=2)
    assert hybrid_hits[0].chunk.doc_id == "refund_doc"


def test_lexical_overlap_reranker_promotes_exact_bigram_and_heading() -> None:
    c_weak = RetrievedChunk(
        chunk=Chunk(
            chunk_id="a",
            doc_id="other",
            heading="General Overview",
            text="Enterprise plans mention security and encryption broadly.",
        ),
        score=0.95,
        rank=1,
    )
    c_strong = RetrievedChunk(
        chunk=Chunk(
            chunk_id="b",
            doc_id="security",
            heading="Encryption Standards",
            text="All data uses AES-256 at rest and TLS 1.3 in transit.",
        ),
        score=0.65,
        rank=2,
    )
    reranker = build_reranker("lexical_overlap")
    assert isinstance(reranker, LexicalOverlapReranker)
    ranked = reranker.rerank("TLS 1.3 encryption standards", [c_weak, c_strong], top_k=2)
    assert ranked[0].chunk.doc_id == "security"
    assert ranked[0].rank == 1


def test_remote_embedders_parse_and_order_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    ollama = OllamaEmbedder(EmbeddingConfig(kind="ollama", model="nomic-embed-text"))
    monkeypatch.setattr(ollama, "_post_json", lambda url, body: {"embeddings": [[1.0, 0.0]]})
    assert ollama.embed(["hello"]) == [[1.0, 0.0]]

    monkeypatch.setenv("TEST_EMB_KEY", "sk-test-dummy")
    openai_emb = OpenAICompatEmbedder(
        EmbeddingConfig(
            kind="openai_compat", model="text-embedding-3-small", api_key_env="TEST_EMB_KEY"
        )
    )
    # Intentionally out-of-order rows to verify index sorting.
    monkeypatch.setattr(
        openai_emb,
        "_post_json",
        lambda url, body: {
            "data": [
                {"index": 1, "embedding": [0.0, 1.0]},
                {"index": 0, "embedding": [1.0, 0.0]},
            ]
        },
    )
    assert openai_emb.embed(["first", "second"]) == [[1.0, 0.0], [0.0, 1.0]]


def test_end_to_end_dense_rerank_config() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "hybrid_dense_rerank.yaml")
    run = run_evaluation(cfg, git_sha="day3t01")
    assert run.summary.total_cases == 16
    assert run.summary.mean_metrics["recall_at_k"] >= 0.9
    assert run.summary.mean_metrics["groundedness"] >= 0.9
