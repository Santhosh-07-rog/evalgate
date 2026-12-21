"""Tests for retrieval metrics, generation metrics, and bootstrap stats."""

from __future__ import annotations

import pytest

from evalgate.metrics import (
    answer_relevance,
    bootstrap_mean_ci,
    check_assertions,
    citation_accuracy,
    groundedness_score,
    mrr,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
)
from evalgate.schemas import CaseAssertions, Chunk, RetrievedChunk


def _hit(doc_id: str, text: str, rank: int, score: float = 1.0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(chunk_id=f"{doc_id}::{rank}", doc_id=doc_id, text=text),
        score=score,
        rank=rank,
    )


def test_retrieval_metrics_deduplicate_doc_ids() -> None:
    retrieved = [
        _hit("other", "unrelated", 1),
        _hit("target", "refund 14 days", 2),
        _hit("target", "extra refund chunk", 3),
    ]
    assert recall_at_k(["target"], retrieved, k=3) == 1.0
    assert precision_at_k(["target"], retrieved, k=3) == pytest.approx(2 / 3)
    assert mrr(["target"], retrieved) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(["target"], retrieved, k=3) < 1.0


def test_groundedness_and_citation_accuracy() -> None:
    retrieved = [_hit("refund_doc", "Full refunds are issued within 14 calendar days.", 1)]
    good_ans = "Full refunds are issued within 14 calendar days [refund_doc]."
    bad_ans = "We guarantee instant crypto payouts with zero verification [fake_doc]."

    assert groundedness_score(good_ans, retrieved) == 1.0
    assert groundedness_score(bad_ans, retrieved) == 0.0
    assert citation_accuracy(good_ans, retrieved, ["refund_doc"], must_abstain=False) == 1.0
    assert citation_accuracy(bad_ans, retrieved, ["refund_doc"], must_abstain=False) == 0.0


def test_abstention_and_assertions() -> None:
    refusal = "I cannot find enough information in the provided documentation to answer."
    assert check_assertions(refusal, CaseAssertions(must_abstain=True)) == []
    assert check_assertions(refusal, CaseAssertions(must_abstain=False))

    answer = "HTTP 429 returns ERR_RATE_LIMIT with Retry-After."
    failures = check_assertions(
        answer,
        CaseAssertions(
            must_include=["ERR_RATE_LIMIT"],
            must_exclude=["HTTP 500"],
            regex_patterns=[r"HTTP\s+429"],
        ),
    )
    assert failures == []
    assert answer_relevance(answer, "HTTP 429 error ERR_RATE_LIMIT", must_abstain=False) > 0.5


def test_percentile_and_bootstrap_ci_are_deterministic() -> None:
    vals = [0.2, 0.5, 0.8, 1.0]
    assert percentile(vals, 50.0) == pytest.approx(0.65)
    ci1 = bootstrap_mean_ci(vals, seed=7)
    ci2 = bootstrap_mean_ci(vals, seed=7)
    assert ci1 == ci2
    assert ci1.ci_low <= ci1.mean <= ci1.ci_high
