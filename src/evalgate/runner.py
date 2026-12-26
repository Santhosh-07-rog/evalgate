"""Evaluation runner orchestrating chunking, retrieval, generation, scoring, and telemetry."""

from __future__ import annotations

import hashlib
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

from evalgate.chunkers import chunk_documents
from evalgate.dataset import load_dataset
from evalgate.metrics.generation import score_generation
from evalgate.metrics.retrieval import score_retrieval
from evalgate.metrics.stats import bootstrap_mean_ci, estimate_cost_usd, percentile
from evalgate.providers import build_provider
from evalgate.rerankers import build_reranker
from evalgate.retrievers import (
    build_retriever,
    compute_evidence_coverage,
    compute_idf_evidence_coverage,
)
from evalgate.schemas import CaseResult, EvalConfig, EvalRun, MetricCI, RunSummary
from evalgate.tracing import SpanRecorder

_CORE_METRICS = (
    "recall_at_k",
    "precision_at_k",
    "mrr",
    "ndcg_at_k",
    "groundedness",
    "citation_accuracy",
    "answer_relevance",
    "abstention_accuracy",
    "assertion_pass",
)


def load_config(config_path: str | Path) -> EvalConfig:
    """Parse and validate a YAML evaluation config file."""
    path = Path(config_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")
    config = EvalConfig.model_validate(raw)
    # Resolve relative dataset paths relative to CWD first, falling back to config directory.
    ds_path = Path(config.dataset_path)
    if not ds_path.is_absolute():
        resolved = ds_path.resolve() if ds_path.exists() else (path.parent / ds_path).resolve()
        config = config.model_copy(update={"dataset_path": str(resolved)})
    return config


def _detect_git_sha() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if completed.returncode == 0:
            sha = completed.stdout.strip()
            return sha or None
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def _build_run_id(config_name: str, dataset_name: str, timestamp: datetime) -> str:
    stamp = timestamp.strftime("%Y%m%dT%H%M%SZ")
    slug = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in config_name.lower())
    digest = hashlib.sha1(f"{stamp}:{slug}:{dataset_name}".encode()).hexdigest()[:6]
    return f"{stamp}_{slug}_{digest}"


def _aggregate_summary(results: list[CaseResult], seed: int) -> RunSummary:
    total = len(results)
    passed = sum(1 for item in results if item.passed)
    mean_metrics: dict[str, float] = {}
    cis: dict[str, MetricCI] = {}

    for idx, metric in enumerate(_CORE_METRICS):
        values = [item.metrics[metric] for item in results if metric in item.metrics]
        if not values:
            continue
        mean_metrics[metric] = round(sum(values) / len(values), 4)
        cis[metric] = bootstrap_mean_ci(values, seed=seed + idx)

    by_category: dict[str, dict[str, float]] = {}
    categories = sorted({item.category for item in results})
    for cat in categories:
        cat_items = [item for item in results if item.category == cat]
        cat_summary: dict[str, float] = {
            "count": float(len(cat_items)),
            "pass_rate": round(sum(1 for i in cat_items if i.passed) / len(cat_items), 4),
        }
        for metric in ("recall_at_k", "groundedness", "citation_accuracy", "assertion_pass"):
            vals = [i.metrics[metric] for i in cat_items if metric in i.metrics]
            if vals:
                cat_summary[metric] = round(sum(vals) / len(vals), 4)
        by_category[cat] = cat_summary

    latencies = [item.latency_ms for item in results]
    total_prompt = sum(item.prompt_tokens for item in results)
    total_completion = sum(item.completion_tokens for item in results)
    total_cost = round(sum(item.cost_usd for item in results), 6)

    return RunSummary(
        total_cases=total,
        passed_cases=passed,
        pass_rate=round(passed / total, 4) if total else 0.0,
        mean_metrics=mean_metrics,
        confidence_intervals=cis,
        by_category=by_category,
        latency_p50_ms=percentile(latencies, 50.0),
        latency_p95_ms=percentile(latencies, 95.0),
        latency_mean_ms=round(sum(latencies) / total, 4) if total else 0.0,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_cost_usd=total_cost,
        avg_cost_usd=round(total_cost / total, 6) if total else 0.0,
    )


def run_evaluation(
    config: EvalConfig,
    git_sha: str | None = None,
    min_groundedness_pass: float = 0.7,
    trace_out: str | Path | None = None,
) -> EvalRun:
    """Execute a complete end-to-end RAG evaluation run from an EvalConfig."""
    now = datetime.now(UTC)
    recorder = SpanRecorder()
    dataset_name, documents, cases = load_dataset(config.dataset_path)
    chunks = chunk_documents(documents, config.chunker)
    retriever = build_retriever(chunks, config.retriever)
    reranker = build_reranker(config.retriever.reranker)
    provider = build_provider(config.provider, config.abstention_threshold)

    results: list[CaseResult] = []
    with recorder.span(
        "evalgate.run",
        attributes={
            "evalgate.config.name": config.name,
            "evalgate.dataset": dataset_name,
            "evalgate.chunker": config.chunker.kind,
            "evalgate.retriever": config.retriever.kind,
            "evalgate.reranker": config.retriever.reranker,
            "evalgate.provider": config.provider.kind,
            "evalgate.model": config.provider.model,
            "evalgate.doc_count": len(documents),
            "evalgate.chunk_count": len(chunks),
        },
    ) as run_attrs:
        for case in cases:
            with recorder.span(
                "evalgate.case",
                attributes={"case.id": case.case_id, "case.category": case.category},
            ) as case_attrs:
                t0 = time.perf_counter()
                with recorder.span(
                    "evalgate.retrieve",
                    attributes={"retriever.kind": config.retriever.kind},
                ) as ret_attrs:
                    if reranker is not None:
                        pool_k = max(config.retriever.top_k, config.retriever.rerank_candidates)
                        candidates = retriever.retrieve(case.question, pool_k)
                        ret_attrs["retriever.hit_count"] = len(candidates)
                    else:
                        retrieved = retriever.retrieve(case.question, config.retriever.top_k)
                        ret_attrs["retriever.hit_count"] = len(retrieved)

                if reranker is not None:
                    with recorder.span(
                        "evalgate.rerank",
                        attributes={
                            "reranker.kind": config.retriever.reranker,
                            "reranker.candidates": len(candidates),
                        },
                    ) as rr_attrs:
                        retrieved = reranker.rerank(
                            case.question, candidates, config.retriever.top_k
                        )
                        rr_attrs["reranker.top_k"] = len(retrieved)

                if config.coverage_mode == "idf":
                    evidence_cov = compute_idf_evidence_coverage(case.question, retrieved, chunks)
                else:
                    evidence_cov = compute_evidence_coverage(case.question, retrieved)

                with recorder.span(
                    "evalgate.generate",
                    attributes={"llm.model": config.provider.model},
                ) as gen_attrs:
                    generation = provider.generate(case.question, retrieved, evidence_cov)
                    gen_attrs["llm.prompt_tokens"] = generation.prompt_tokens
                    gen_attrs["llm.completion_tokens"] = generation.completion_tokens

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

                with recorder.span("evalgate.score") as score_attrs:
                    ret_metrics = score_retrieval(
                        case.expected_doc_ids, retrieved, config.retriever.top_k
                    )
                    gen_metrics, failures, cited, abstained = score_generation(
                        answer=generation.text,
                        retrieved=retrieved,
                        expected_doc_ids=case.expected_doc_ids,
                        reference_answer=case.reference_answer,
                        assertions=case.assertions,
                    )
                    metrics = {**ret_metrics, **gen_metrics}
                    score_attrs["metric.recall_at_k"] = metrics["recall_at_k"]
                    score_attrs["metric.groundedness"] = metrics["groundedness"]
                    score_attrs["metric.assertion_failures"] = len(failures)

                cost_usd = estimate_cost_usd(
                    generation.prompt_tokens,
                    generation.completion_tokens,
                    config.provider.prompt_cost_per_1k,
                    config.provider.completion_cost_per_1k,
                )
                passed = not failures and metrics["groundedness"] >= min_groundedness_pass
                case_attrs["case.passed"] = passed
                case_attrs["case.abstained"] = abstained
                case_attrs["case.cost_usd"] = cost_usd

                results.append(
                    CaseResult(
                        case_id=case.case_id,
                        category=case.category,
                        question=case.question,
                        expected_doc_ids=case.expected_doc_ids,
                        retrieved=retrieved,
                        answer=generation.text,
                        cited_doc_ids=cited,
                        abstained=abstained,
                        metrics=metrics,
                        assertion_failures=failures,
                        passed=passed,
                        latency_ms=elapsed_ms,
                        prompt_tokens=generation.prompt_tokens,
                        completion_tokens=generation.completion_tokens,
                        cost_usd=cost_usd,
                    )
                )

        summary = _aggregate_summary(results, seed=config.seed)
        run_attrs["evalgate.pass_rate"] = summary.pass_rate
        run_attrs["evalgate.total_cases"] = summary.total_cases

    if trace_out is not None:
        recorder.write_jsonl(trace_out)

    return EvalRun(
        run_id=_build_run_id(config.name, dataset_name, now),
        timestamp_utc=now.isoformat(),
        git_sha=git_sha if git_sha is not None else _detect_git_sha(),
        config=config,
        dataset_name=dataset_name,
        corpus_doc_count=len(documents),
        chunk_count=len(chunks),
        summary=summary,
        cases=results,
    )
