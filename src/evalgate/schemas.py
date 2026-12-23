"""Typed domain schemas for datasets, evaluation configs, runs, comparisons, and gates."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ChunkerKind = Literal["fixed", "recursive", "heading"]
RetrieverKind = Literal["bm25", "tfidf", "dense", "hybrid"]
EmbeddingKind = Literal["char_ngram", "ollama", "openai_compat"]
RerankerKind = Literal["none", "lexical_overlap"]
ProviderKind = Literal["mock", "ollama", "openai_compat"]
MockMode = Literal["grounded", "naive", "hallucinating"]
CoverageMode = Literal["uniform", "idf"]


class Document(BaseModel):
    """A source document loaded from a dataset corpus directory."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    title: str
    text: str
    source_path: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A retrievable segment extracted from a Document."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    heading: str = ""
    text: str
    start_char: int = 0
    end_char: int = 0
    token_estimate: int = 0


class RetrievedChunk(BaseModel):
    """A chunk returned by a retriever along with its ranking metadata."""

    chunk: Chunk
    score: float
    rank: int


class CaseAssertions(BaseModel):
    """Deterministic checks applied to the generated response."""

    must_include: list[str] = Field(default_factory=list)
    must_exclude: list[str] = Field(default_factory=list)
    regex_patterns: list[str] = Field(default_factory=list)
    must_abstain: bool = False


class EvalCase(BaseModel):
    """Single golden evaluation example."""

    case_id: str
    question: str
    expected_doc_ids: list[str] = Field(default_factory=list)
    reference_answer: str = ""
    category: str = "general"
    tags: list[str] = Field(default_factory=list)
    assertions: CaseAssertions = Field(default_factory=CaseAssertions)


class Dataset(BaseModel):
    """Loaded corpus + golden evaluation cases."""

    name: str
    root_path: str
    documents: list[Document]
    cases: list[EvalCase]


class ChunkerConfig(BaseModel):
    kind: ChunkerKind = "heading"
    chunk_size: int = Field(default=120, ge=20, le=4000)
    overlap: int = Field(default=20, ge=0, le=1000)

    @model_validator(mode="after")
    def validate_overlap(self) -> ChunkerConfig:
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        return self


class EmbeddingConfig(BaseModel):
    kind: EmbeddingKind = "char_ngram"
    model: str = "hash-ngram-256"
    dimensions: int = Field(default=256, ge=16, le=4096)
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    max_retries: int = Field(default=2, ge=0, le=6)


class RetrieverConfig(BaseModel):
    kind: RetrieverKind = "hybrid"
    top_k: int = Field(default=3, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1, le=500)
    bm25_k1: float = Field(default=1.5, gt=0.0, le=5.0)
    bm25_b: float = Field(default=0.75, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    tfidf_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    dense_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    mmr_lambda: float = Field(default=1.0, ge=0.0, le=1.0)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    reranker: RerankerKind = "none"
    rerank_candidates: int = Field(default=10, ge=1, le=50)


class ProviderConfig(BaseModel):
    kind: ProviderKind = "mock"
    model: str = "mock-grounded-v1"
    mock_mode: MockMode = "grounded"
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=320, ge=32, le=4096)
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    max_retries: int = Field(default=2, ge=0, le=6)
    prompt_cost_per_1k: float = Field(default=0.0, ge=0.0)
    completion_cost_per_1k: float = Field(default=0.0, ge=0.0)
    system_prompt: str = (
        "You are a precise assistant. Answer strictly using the provided context chunks. "
        "Cite supporting doc IDs in square brackets like [doc_id]. "
        "If the context does not contain enough information, state clearly that you cannot "
        "find the answer in the provided documentation."
    )


class EvalConfig(BaseModel):
    """Top-level YAML evaluation configuration."""

    name: str
    description: str = ""
    dataset_path: str
    chunker: ChunkerConfig = Field(default_factory=ChunkerConfig)
    retriever: RetrieverConfig = Field(default_factory=RetrieverConfig)
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    abstention_threshold: float = Field(default=0.18, ge=0.0, le=5.0)
    coverage_mode: CoverageMode = "uniform"
    seed: int = 42


class MetricCI(BaseModel):
    """Bootstrap confidence interval around a mean metric value."""

    mean: float
    ci_low: float
    ci_high: float


class CaseResult(BaseModel):
    """Detailed per-case evaluation output and failure trace."""

    case_id: str
    category: str
    question: str
    expected_doc_ids: list[str]
    retrieved: list[RetrievedChunk]
    answer: str
    cited_doc_ids: list[str]
    abstained: bool
    metrics: dict[str, float]
    assertion_failures: list[str] = Field(default_factory=list)
    passed: bool
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


class RunSummary(BaseModel):
    """Aggregated metrics and telemetry across an evaluation run."""

    total_cases: int
    passed_cases: int
    pass_rate: float
    mean_metrics: dict[str, float]
    confidence_intervals: dict[str, MetricCI] = Field(default_factory=dict)
    by_category: dict[str, dict[str, float]] = Field(default_factory=dict)
    latency_p50_ms: float
    latency_p95_ms: float
    latency_mean_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cost_usd: float
    avg_cost_usd: float


class EvalRun(BaseModel):
    """Immutable persisted record of a single evaluation run."""

    schema_version: str = "1.0"
    run_id: str
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    git_sha: str | None = None
    config: EvalConfig
    dataset_name: str
    corpus_doc_count: int
    chunk_count: int
    summary: RunSummary
    cases: list[CaseResult]


class CaseDelta(BaseModel):
    """Per-case change between baseline and candidate runs."""

    case_id: str
    category: str
    baseline_passed: bool
    candidate_passed: bool
    baseline_score: float
    candidate_score: float
    delta: float
    metric_deltas: dict[str, float]
    candidate_failures: list[str] = Field(default_factory=list)


class ComparisonReport(BaseModel):
    """Side-by-side diff comparing a candidate run against a baseline run."""

    baseline_run_id: str
    baseline_name: str
    candidate_run_id: str
    candidate_name: str
    metric_deltas: dict[str, float]
    latency_p95_delta_ms: float
    avg_cost_delta_usd: float
    improved_cases: list[CaseDelta]
    regressed_cases: list[CaseDelta]
    unchanged_count: int


class GateThresholds(BaseModel):
    """Thresholds enforced by the CI regression gate."""

    min_metrics: dict[str, float] = Field(default_factory=dict)
    max_regression: dict[str, float] = Field(default_factory=dict)
    max_latency_p95_ms: float | None = None
    max_avg_cost_usd: float | None = None


class GateViolation(BaseModel):
    rule: str
    metric: str
    expected: str
    actual: str
    message: str


class GateResult(BaseModel):
    passed: bool
    candidate_run_id: str
    baseline_run_id: str | None = None
    violations: list[GateViolation] = Field(default_factory=list)
    checked_rules: int = 0
