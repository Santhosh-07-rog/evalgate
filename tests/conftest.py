"""Shared pytest fixtures for EvalGate tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from evalgate.schemas import Document

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def sample_documents() -> list[Document]:
    return [
        Document(
            doc_id="refund_doc",
            title="Refund Policy",
            text=(
                "# Refund Policy\n\n"
                "## Standard Plan\n"
                "Customers receive a full refund within 14 calendar days of purchase.\n\n"
                "## Enterprise Plan\n"
                "Onboarding fees are non-refundable after kickoff is completed."
            ),
            source_path="refund_doc.md",
        ),
        Document(
            doc_id="rate_doc",
            title="API Rate Limits",
            text=(
                "# API Rate Limits\n\n"
                "## Handling HTTP 429\n"
                "Exceeding 600 requests per minute returns HTTP 429 with ERR_RATE_LIMIT "
                "and a Retry-After header."
            ),
            source_path="rate_doc.md",
        ),
    ]


@pytest.fixture()
def acme_dataset_path() -> Path:
    return REPO_ROOT / "datasets" / "acme_support"


@pytest.fixture()
def dev_docs_dataset_path() -> Path:
    return REPO_ROOT / "datasets" / "dev_docs"
