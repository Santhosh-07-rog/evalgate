"""Provider protocol and shared response type for LLM generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from evalgate.schemas import RetrievedChunk


@dataclass(frozen=True)
class GenerationResponse:
    """Normalized LLM output with token usage telemetry."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    model: str


class LLMProvider(Protocol):
    """Protocol implemented by deterministic mock and live LLM providers."""

    def generate(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        evidence_coverage: float,
    ) -> GenerationResponse: ...


def approx_token_count(text: str) -> int:
    """Lightweight whitespace/punctuation token approximation when API omits usage."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, int(round(len(stripped.split()) * 1.3)))


def format_context_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
    """Render retrieved chunks into a labeled prompt block."""
    blocks = [
        f"[{item.chunk.doc_id}] (rank={item.rank}, section={item.chunk.heading or 'root'})\n"
        f"{item.chunk.text}"
        for item in retrieved
    ]
    context = "\n\n---\n\n".join(blocks) if blocks else "(no context retrieved)"
    return (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above. Cite source doc IDs as [doc_id]."
    )
