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
    """Rank sentences across retrieved chunks by query overlap and return (doc_id, sentence)."""
    q_terms = set(tokenize(question))
    candidates: list[tuple[float, int, str, str]] = []
    order = 0

    for item in retrieved:
        if item.score <= 0:
            continue
        raw_lines = [ln.strip() for ln in _SENTENCE_SPLIT.split(item.chunk.text) if ln.strip()]
        for line in raw_lines:
            cleaned = line.lstrip("#-*> ").strip()
            if len(cleaned) < 12 or cleaned.startswith("|---"):
                continue
            s_terms = set(tokenize(cleaned))
            if not s_terms:
                continue
            overlap = len(q_terms & s_terms)
            # Favor sentences with higher query match, lightly boosted by chunk rank.
            score = overlap + (0.25 / item.rank)
            if overlap > 0:
                candidates.append((score, -order, item.chunk.doc_id, cleaned))
            order += 1

    candidates.sort(reverse=True)
    selected: list[tuple[str, str]] = []
    seen: set[str] = set()
    for _, _, doc_id, sent in candidates:
        key = sent.lower()
        if key in seen:
            continue
        seen.add(key)
        selected.append((doc_id, sent))
        if len(selected) >= limit:
            break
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
