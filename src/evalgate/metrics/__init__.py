"""Metric helpers exported for runner, gate, and tests."""

from evalgate.metrics.generation import (
    answer_relevance,
    check_assertions,
    citation_accuracy,
    detect_abstention,
    extract_citations,
    groundedness_score,
    score_generation,
)
from evalgate.metrics.retrieval import mrr, ndcg_at_k, precision_at_k, recall_at_k, score_retrieval
from evalgate.metrics.stats import bootstrap_mean_ci, estimate_cost_usd, percentile

__all__ = [
    "answer_relevance",
    "bootstrap_mean_ci",
    "check_assertions",
    "citation_accuracy",
    "detect_abstention",
    "estimate_cost_usd",
    "extract_citations",
    "groundedness_score",
    "mrr",
    "ndcg_at_k",
    "percentile",
    "precision_at_k",
    "recall_at_k",
    "score_generation",
    "score_retrieval",
]
