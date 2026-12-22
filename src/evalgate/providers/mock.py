"""Deterministic extractive mock provider for zero-cost reproducible CI runs."""

from __future__ import annotations

import re

from evalgate.providers.base import GenerationResponse, approx_token_count, format_context_prompt
from evalgate.retrievers import tokenize
from evalgate.schemas import MockMode, RetrievedChunk

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_ABSTENTION_TEXT = (
    "I cannot find enough information in the provided documentation to answer this question."
)


def _extract_best_sentences(
    question: str,
    retrieved: list[RetrievedChunk],
    limit: int = 3,
) -> list[tuple[str, str]]:
    """Select sentences via greedy marginal-coverage over distinct query terms.

    Unlike pure overlap ranking, marginal-gain selection discounts terms already
    covered by earlier sentences so multi-part questions capture all supporting clauses.
    """
    q_terms = set(tokenize(question))
    pool: list[tuple[int, str, str, set[str], int]] = []
    order = 0

    for item in retrieved:
        if item.score <= 0:
            continue
        raw_lines = [ln.strip() for ln in _SENTENCE_SPLIT.split(item.chunk.text) if ln.strip()]
        for line in raw_lines:
            # Skip synthetic breadcrumb lines (e.g., "Title > Section") and markdown headers.
            if line.startswith("#"):
                continue
            cleaned = line.lstrip("-*> ").strip()
            if (
                len(cleaned) < 12
                or cleaned.startswith("|---")
                or (item.chunk.heading and cleaned == item.chunk.heading)
                or " > " in cleaned
            ):
                continue
            s_terms = set(tokenize(cleaned))
            if not s_terms:
                continue
            overlap_terms = q_terms & s_terms
            if overlap_terms:
                pool.append((item.rank, item.chunk.doc_id, cleaned, overlap_terms, order))
            order += 1

    selected: list[tuple[str, str]] = []
    seen: set[str] = set()
    covered: set[str] = set()

    for _ in range(limit):
        best_idx = -1
        best_key = (-1.0, -1, 0)
        for idx, (rank, _, sent, overlap_terms, pos) in enumerate(pool):
            if sent.lower() in seen:
                continue
            fresh = len(overlap_terms - covered)
            repeated = len(overlap_terms & covered)
            if fresh == 0 and selected:
                continue
            gain = fresh + 0.15 * repeated + (0.25 / rank)
            key = (gain, fresh, -pos)
            if key > best_key:
                best_key = key
                best_idx = idx
        if best_idx < 0:
            break
        _, doc_id, sent, overlap_terms, _ = pool[best_idx]
        seen.add(sent.lower())
        covered.update(overlap_terms)
        selected.append((doc_id, sent))
    return selected


class MockProvider:
    """Offline deterministic generator supporting regression-testing failure modes.

    Modes:
    - `grounded`: Extractive, cited response with abstention when evidence is weak.
    - `naive`: Drops citations and skips abstention checks (simulates weaker prompt).
    - `hallucinating`: Injects unsupported claims and guesses on unanswerable queries.
    """

    def __init__(
        self,
        model: str = "mock-grounded-v1",
        mode: MockMode = "grounded",
        abstention_threshold: float = 0.45,
    ) -> None:
        self._model = model
        self._mode = mode
        self._abstention_threshold = abstention_threshold

    def generate(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        evidence_coverage: float,
    ) -> GenerationResponse:
        prompt = format_context_prompt(question, retrieved)

        if self._mode == "grounded":
            if evidence_coverage < self._abstention_threshold or not retrieved:
                answer = _ABSTENTION_TEXT
            else:
                picked = _extract_best_sentences(question, retrieved, limit=3)
                if not picked:
                    answer = _ABSTENTION_TEXT
                else:
                    parts = [f"{sent} [{doc_id}]" for doc_id, sent in picked]
                    answer = " ".join(parts)
        elif self._mode == "naive":
            picked = _extract_best_sentences(question, retrieved, limit=2)
            if picked:
                answer = " ".join(sent for _, sent in picked)
            else:
                answer = "Based on general policy, please contact support for exact figures."
        elif self._mode == "hallucinating":
            picked = _extract_best_sentences(question, retrieved, limit=1)
            base = f"{picked[0][1]} [{picked[0][0]}] " if picked else ""
            answer = (
                f"{base}Guaranteed 100% instant payout within 24 hours worldwide "
                "with unlimited Enterprise credits and dedicated onsite engineers."
            )
        else:
            raise ValueError(f"Unsupported mock mode: {self._mode}")

        return GenerationResponse(
            text=answer,
            prompt_tokens=approx_token_count(prompt),
            completion_tokens=approx_token_count(answer),
            model=self._model,
        )
