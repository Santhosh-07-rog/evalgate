"""Pure-Python retrievers: BM25, sublinear TF-IDF cosine, and Hybrid RRF."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol

from evalgate.embeddings import EmbeddingProvider, build_embedder, cosine_similarity
from evalgate.schemas import Chunk, RetrievedChunk, RetrieverConfig

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "should",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "could",
        "has",
        "have",
        "had",
        "into",
        "must",
    }
)


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    """Lowercase tokenizer preserving codes/versions like `http`, `429`, `99.9`, `x-api-key`."""
    # Strip trailing possessive apostrophe-s before regex scanning to avoid stray `s` tokens.
    normalized = re.sub(r"['’]s\b", "", text.lower())
    raw = _TOKEN_RE.findall(normalized)
    tokens: list[str] = []
    for tok in raw:
        # Emit full identifier AND constituent sub-parts for hyphen/underscore codes.
        parts = [p for p in re.split(r"[_-]", tok) if p] if ("_" in tok or "-" in tok) else [tok]
        candidates = [tok, *parts] if len(parts) > 1 else parts
        for item in candidates:
            if len(item) == 1 and not item.isdigit():
                continue
            if drop_stopwords and item in _STOPWORDS:
                continue
            tokens.append(_light_stem(item))
    return tokens


def _light_stem(token: str) -> str:
    """Minimal conservative suffix stripper (pure stdlib, avoids over-stemming codes)."""
    if len(token) <= 4 or any(ch.isdigit() for ch in token):
        return token
    if token.endswith("ies") and len(token) > 5:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 6:
        return token[:-3]
    if token.endswith("es") and len(token) > 5 and token[-3] in "sxzho":
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    if token.endswith("ed") and len(token) > 5:
        return token[:-2]
    return token


class Retriever(Protocol):
    """Common interface for chunk retrievers."""

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]: ...


class BM25Retriever:
    """Okapi BM25 lexical retriever over a chunk collection."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self._chunks = chunks
        self._k1 = k1
        self._b = b
        self._doc_tokens: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        df: Counter[str] = Counter()

        for chunk in chunks:
            toks = tokenize(chunk.text)
            counts = Counter(toks)
            self._doc_tokens.append(counts)
            self._doc_lengths.append(len(toks))
            for term in counts:
                df[term] += 1

        n_docs = len(chunks)
        self._avgdl = (sum(self._doc_lengths) / n_docs) if n_docs else 1.0
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        q_tokens = tokenize(query)
        scores = [0.0] * len(self._chunks)
        if not q_tokens or not self._chunks:
            return scores

        for idx, counts in enumerate(self._doc_tokens):
            doc_len = self._doc_lengths[idx]
            norm = self._k1 * (1.0 - self._b + self._b * (doc_len / max(self._avgdl, 1e-9)))
            total = 0.0
            for term in q_tokens:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                total += idf * ((tf * (self._k1 + 1.0)) / (tf + norm))
            scores[idx] = total
        return scores

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        scores = self.score_all(query)
        ranked = sorted(range(len(self._chunks)), key=lambda i: (-scores[i], i))[:top_k]
        return [
            RetrievedChunk(chunk=self._chunks[i], score=round(scores[i], 6), rank=rank)
            for rank, i in enumerate(ranked, start=1)
        ]


class TfIdfCosineRetriever:
    """Sublinear TF-IDF vector retriever using cosine similarity."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self._doc_vecs: list[dict[str, float]] = []
        self._doc_norms: list[float] = []
        doc_counts: list[Counter[str]] = []
        df: Counter[str] = Counter()

        for chunk in chunks:
            toks = tokenize(chunk.text)
            counts = Counter(toks)
            doc_counts.append(counts)
            for term in counts:
                df[term] += 1

        n_docs = len(chunks)
        self._idf = {
            term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0 for term, freq in df.items()
        }

        for counts in doc_counts:
            vec = {
                term: (1.0 + math.log(tf)) * self._idf[term]
                for term, tf in counts.items()
                if tf > 0
            }
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._doc_vecs.append(vec)
            self._doc_norms.append(norm)

    def score_all(self, query: str) -> list[float]:
        q_counts = Counter(tokenize(query))
        if not q_counts or not self._chunks:
            return [0.0] * len(self._chunks)

        q_vec = {
            term: (1.0 + math.log(tf)) * self._idf[term]
            for term, tf in q_counts.items()
            if term in self._idf
        }
        if not q_vec:
            return [0.0] * len(self._chunks)
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scores: list[float] = []
        for vec, d_norm in zip(self._doc_vecs, self._doc_norms, strict=True):
            dot = sum(weight * vec.get(term, 0.0) for term, weight in q_vec.items())
            scores.append(dot / (q_norm * d_norm))
        return scores

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        scores = self.score_all(query)
        ranked = sorted(range(len(self._chunks)), key=lambda i: (-scores[i], i))[:top_k]
        return [
            RetrievedChunk(chunk=self._chunks[i], score=round(scores[i], 6), rank=rank)
            for rank, i in enumerate(ranked, start=1)
        ]


class DenseCosineRetriever:
    """Dense vector retriever scoring chunks by cosine similarity over embeddings."""

    def __init__(self, chunks: list[Chunk], embedder: EmbeddingProvider) -> None:
        self._chunks = chunks
        self._embedder = embedder
        self._doc_vecs = embedder.embed([chunk.text for chunk in chunks]) if chunks else []

    def score_all(self, query: str) -> list[float]:
        if not self._chunks or not query.strip():
            return [0.0] * len(self._chunks)
        q_vec = self._embedder.embed([query])[0]
        return [cosine_similarity(q_vec, d_vec) for d_vec in self._doc_vecs]

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        scores = self.score_all(query)
        ranked = sorted(range(len(self._chunks)), key=lambda i: (-scores[i], i))[:top_k]
        return [
            RetrievedChunk(chunk=self._chunks[i], score=round(scores[i], 6), rank=rank)
            for rank, i in enumerate(ranked, start=1)
        ]


class HybridRRFRetriever:
    """Combines BM25, TF-IDF cosine, and optional dense embeddings via weighted RRF.

    When `config.dense_weight > 0`, fuses all three ranking signals (3-way hybrid).
    When `config.mmr_lambda < 1.0`, applies Maximal Marginal Relevance (MMR) reranking
    over the fused candidate pool to reduce near-duplicate chunks across sections.
    """

    def __init__(self, chunks: list[Chunk], config: RetrieverConfig) -> None:
        self._chunks = chunks
        self._bm25 = BM25Retriever(chunks, k1=config.bm25_k1, b=config.bm25_b)
        self._tfidf = TfIdfCosineRetriever(chunks)
        self._dense = (
            DenseCosineRetriever(chunks, build_embedder(config.embedding))
            if config.dense_weight > 0.0
            else None
        )
        self._rrf_k = config.rrf_k
        self._bm25_weight = config.bm25_weight
        self._tfidf_weight = config.tfidf_weight
        self._dense_weight = config.dense_weight
        self._mmr_lambda = config.mmr_lambda
        self._chunk_term_sets = [set(tokenize(chunk.text)) for chunk in chunks]

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if not self._chunks:
            return []
        bm25_scores = self._bm25.score_all(query)
        tfidf_scores = self._tfidf.score_all(query)

        bm25_order = sorted(range(len(self._chunks)), key=lambda i: (-bm25_scores[i], i))
        tfidf_order = sorted(range(len(self._chunks)), key=lambda i: (-tfidf_scores[i], i))

        fused = [0.0] * len(self._chunks)
        for rank, idx in enumerate(bm25_order, start=1):
            if bm25_scores[idx] > 0:
                fused[idx] += self._bm25_weight / (self._rrf_k + rank)
        for rank, idx in enumerate(tfidf_order, start=1):
            if tfidf_scores[idx] > 0:
                fused[idx] += self._tfidf_weight / (self._rrf_k + rank)
        if self._dense is not None:
            dense_scores = self._dense.score_all(query)
            dense_order = sorted(range(len(self._chunks)), key=lambda i: (-dense_scores[i], i))
            for rank, idx in enumerate(dense_order, start=1):
                if dense_scores[idx] > 0:
                    fused[idx] += self._dense_weight / (self._rrf_k + rank)

        pool_order = sorted(range(len(self._chunks)), key=lambda i: (-fused[i], -bm25_scores[i], i))
        if self._mmr_lambda >= 1.0 or top_k <= 1:
            chosen = pool_order[:top_k]
        else:
            chosen = _mmr_select(
                pool=pool_order[: max(top_k * 4, top_k)],
                scores=fused,
                term_sets=self._chunk_term_sets,
                top_k=top_k,
                lam=self._mmr_lambda,
            )
        return [
            RetrievedChunk(chunk=self._chunks[i], score=round(fused[i], 6), rank=rank)
            for rank, i in enumerate(chosen, start=1)
        ]


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _mmr_select(
    pool: list[int],
    scores: list[float],
    term_sets: list[set[str]],
    top_k: int,
    lam: float,
) -> list[int]:
    """Select top-k indices balancing relevance (lambda) against redundancy (1 - lambda)."""
    if not pool:
        return []
    max_score = max((scores[i] for i in pool), default=0.0) or 1.0
    remaining = list(pool)
    selected: list[int] = [remaining.pop(0)]

    while remaining and len(selected) < top_k:
        best_pos = 0
        best_val = float("-inf")
        for pos, idx in enumerate(remaining):
            norm_rel = scores[idx] / max_score
            redundancy = max(_jaccard(term_sets[idx], term_sets[s]) for s in selected)
            mmr = lam * norm_rel - (1.0 - lam) * redundancy
            if mmr > best_val:
                best_val = mmr
                best_pos = pos
        selected.append(remaining.pop(best_pos))
    return selected


def compute_evidence_coverage(query: str, retrieved: list[RetrievedChunk]) -> float:
    """Scale-invariant [0, 1] fraction of distinct query terms covered by retrieved chunks."""
    q_terms = set(tokenize(query))
    if not q_terms or not retrieved:
        return 0.0
    context_terms: set[str] = set()
    for item in retrieved:
        context_terms.update(tokenize(item.chunk.text))
    return len(q_terms & context_terms) / len(q_terms)


def compute_idf_evidence_coverage(
    query: str,
    retrieved: list[RetrievedChunk],
    corpus_chunks: list[Chunk],
) -> float:
    """IDF-weighted [0, 1] query coverage giving rare domain terms higher weight."""
    q_terms = set(tokenize(query))
    if not q_terms or not retrieved:
        return 0.0
    n_chunks = len(corpus_chunks)
    df: Counter[str] = Counter()
    for chunk in corpus_chunks:
        for term in set(tokenize(chunk.text)):
            df[term] += 1

    context_terms: set[str] = set()
    for item in retrieved:
        context_terms.update(tokenize(item.chunk.text))

    total_w = 0.0
    hit_w = 0.0
    for term in q_terms:
        weight = math.log((1.0 + n_chunks) / (1.0 + df.get(term, 0))) + 1.0
        total_w += weight
        if term in context_terms:
            hit_w += weight
    return (hit_w / total_w) if total_w > 0 else 0.0


def build_retriever(chunks: list[Chunk], config: RetrieverConfig) -> Retriever:
    """Instantiate the configured retriever strategy."""
    if config.kind == "bm25":
        return BM25Retriever(chunks, k1=config.bm25_k1, b=config.bm25_b)
    if config.kind == "tfidf":
        return TfIdfCosineRetriever(chunks)
    if config.kind == "dense":
        return DenseCosineRetriever(chunks, build_embedder(config.embedding))
    if config.kind == "hybrid":
        return HybridRRFRetriever(chunks, config)
    raise ValueError(f"Unsupported retriever kind: {config.kind}")
