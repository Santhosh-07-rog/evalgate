"""Generation quality metrics: groundedness, citations, relevance, abstention, assertions."""

from __future__ import annotations

import re

from evalgate.retrievers import tokenize
from evalgate.schemas import CaseAssertions, RetrievedChunk

_CITATION_RE = re.compile(r"\[([a-zA-Z0-9_.-]+)\]")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_ABSTENTION_MARKERS = (
    "cannot find",
    "can't find",
    "not contain enough information",
    "not enough information",
    "not provided in the documentation",
    "not mentioned in the provided",
    "unable to answer",
    "no information in the provided",
)


def extract_citations(answer: str) -> list[str]:
    """Extract unique cited doc IDs in order of appearance from `[doc_id]` markers."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _CITATION_RE.findall(answer):
        if match not in seen:
            seen.add(match)
            ordered.append(match)
    return ordered


def detect_abstention(answer: str) -> bool:
    """Detect whether the model explicitly refused due to insufficient context."""
    lowered = answer.lower()
    return any(marker in lowered for marker in _ABSTENTION_MARKERS)


def groundedness_score(answer: str, retrieved: list[RetrievedChunk]) -> float:
    """Fraction of answer claim sentences supported by retrieved context tokens.

    Abstentions are treated as fully grounded (1.0) because refusing avoids hallucination.
    """
    if detect_abstention(answer):
        return 1.0
    if not answer.strip():
        return 0.0
    context_tokens: set[str] = set()
    for item in retrieved:
        context_tokens.update(tokenize(item.chunk.text))
    if not context_tokens:
        return 0.0

    # Strip inline citations before checking lexical support of claims.
    cleaned = _CITATION_RE.sub("", answer)
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(cleaned) if len(s.strip()) >= 8]
    if not sentences:
        ans_terms = set(tokenize(cleaned))
        return len(ans_terms & context_tokens) / max(len(ans_terms), 1)

    supported = 0
    for sentence in sentences:
        s_terms = set(tokenize(sentence))
        if not s_terms:
            supported += 1
            continue
        overlap_ratio = len(s_terms & context_tokens) / len(s_terms)
        if overlap_ratio >= 0.65:
            supported += 1
    return supported / len(sentences)


def citation_accuracy(
    answer: str,
    retrieved: list[RetrievedChunk],
    expected_doc_ids: list[str],
    must_abstain: bool,
) -> float:
    """Verify citations exist, are grounded in retrieved docs, and cover expected sources."""
    if must_abstain:
        return 1.0 if detect_abstention(answer) else 0.0
    cited = extract_citations(answer)
    if not cited:
        return 0.0
    retrieved_ids = {item.chunk.doc_id for item in retrieved}
    valid_ratio = sum(1 for doc_id in cited if doc_id in retrieved_ids) / len(cited)
    if not expected_doc_ids:
        return valid_ratio
    expected_set = set(expected_doc_ids)
    hit_ratio = len(set(cited) & expected_set) / len(expected_set)
    return 0.5 * valid_ratio + 0.5 * hit_ratio


def answer_relevance(
    answer: str,
    reference_answer: str,
    must_abstain: bool,
) -> float:
    """Token F1 overlap between answer and reference answer (or abstention match)."""
    if must_abstain:
        return 1.0 if detect_abstention(answer) else 0.0
    if not reference_answer.strip():
        return 1.0 if answer.strip() else 0.0
    pred_tokens = set(tokenize(_CITATION_RE.sub("", answer)))
    ref_tokens = set(tokenize(reference_answer))
    if not pred_tokens or not ref_tokens:
        return 0.0
    overlap = len(pred_tokens & ref_tokens)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def check_assertions(answer: str, assertions: CaseAssertions) -> list[str]:
    """Run deterministic assertions and return human-readable failure messages."""
    failures: list[str] = []
    lowered = answer.lower()
    abstained = detect_abstention(answer)

    if assertions.must_abstain and not abstained:
        failures.append("Expected abstention, but model answered.")
    if not assertions.must_abstain and abstained:
        failures.append("Model unexpectedly abstained on an answerable question.")

    for phrase in assertions.must_include:
        if phrase.lower() not in lowered:
            failures.append(f"Missing required text: {phrase!r}")

    for phrase in assertions.must_exclude:
        if phrase.lower() in lowered:
            failures.append(f"Contains forbidden text: {phrase!r}")

    for pattern in assertions.regex_patterns:
        if not re.search(pattern, answer, flags=re.IGNORECASE):
            failures.append(f"Did not match regex: {pattern!r}")

    return failures


def score_generation(
    answer: str,
    retrieved: list[RetrievedChunk],
    expected_doc_ids: list[str],
    reference_answer: str,
    assertions: CaseAssertions,
) -> tuple[dict[str, float], list[str], list[str], bool]:
    """Return generation metrics, assertion failures, cited IDs, and abstention flag."""
    cited = extract_citations(answer)
    abstained = detect_abstention(answer)
    failures = check_assertions(answer, assertions)
    abstention_score = 1.0 if (assertions.must_abstain == abstained) else 0.0
    assertion_pass = 1.0 if not failures else 0.0

    metrics = {
        "groundedness": round(groundedness_score(answer, retrieved), 4),
        "citation_accuracy": round(
            citation_accuracy(answer, retrieved, expected_doc_ids, assertions.must_abstain), 4
        ),
        "answer_relevance": round(
            answer_relevance(answer, reference_answer, assertions.must_abstain), 4
        ),
        "abstention_accuracy": round(abstention_score, 4),
        "assertion_pass": round(assertion_pass, 4),
    }
    return metrics, failures, cited, abstained
