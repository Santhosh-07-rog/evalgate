"""Tests for fixed, recursive, and heading-aware chunkers."""

from __future__ import annotations

import pytest

from evalgate.chunkers import chunk_documents
from evalgate.schemas import ChunkerConfig, Document


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValueError, match="overlap"):
        ChunkerConfig(kind="fixed", chunk_size=30, overlap=30)


def test_fixed_chunker_respects_window_size(sample_documents: list[Document]) -> None:
    chunks = chunk_documents(
        sample_documents, ChunkerConfig(kind="fixed", chunk_size=20, overlap=5)
    )
    assert len(chunks) >= 2
    assert all(c.doc_id in {"refund_doc", "rate_doc"} for c in chunks)
    assert all(c.token_estimate <= 20 for c in chunks)


def test_recursive_chunker_packs_paragraphs(sample_documents: list[Document]) -> None:
    chunks = chunk_documents(
        sample_documents, ChunkerConfig(kind="recursive", chunk_size=60, overlap=10)
    )
    assert len(chunks) == 2
    assert "14 calendar days" in chunks[0].text


def test_heading_chunker_prefixes_breadcrumb(sample_documents: list[Document]) -> None:
    chunks = chunk_documents(
        sample_documents, ChunkerConfig(kind="heading", chunk_size=80, overlap=10)
    )
    assert any("Refund Policy > Standard Plan" in c.heading for c in chunks)
    assert any("Refund Policy > Enterprise Plan" in c.heading for c in chunks)
    assert any("API Rate Limits > Handling HTTP 429" in c.heading for c in chunks)
