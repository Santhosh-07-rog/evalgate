"""End-to-end tests for evaluation runner, store, comparator, and regression gate."""

from __future__ import annotations

from pathlib import Path

from evalgate.compare import compare_runs
from evalgate.gate import evaluate_gate
from evalgate.runner import run_evaluation
from evalgate.schemas import (
    ChunkerConfig,
    EvalConfig,
    GateThresholds,
    ProviderConfig,
    RetrieverConfig,
)
from evalgate.store import list_run_summaries, load_run, save_run


def test_hybrid_eval_runs_high_and_persists(tmp_path: Path, acme_dataset_path: Path) -> None:
    config = EvalConfig(
        name="test-hybrid-acme",
        dataset_path=str(acme_dataset_path),
        chunker=ChunkerConfig(kind="heading", chunk_size=120, overlap=20),
        retriever=RetrieverConfig(kind="hybrid", top_k=3),
        provider=ProviderConfig(kind="mock", model="mock-grounded-v1", mock_mode="grounded"),
        abstention_threshold=0.45,
    )
    run = run_evaluation(config, git_sha="abc1234")
    assert run.summary.total_cases == 16
    assert run.summary.mean_metrics["recall_at_k"] >= 0.9
    assert run.summary.mean_metrics["groundedness"] >= 0.9
    assert run.summary.mean_metrics["abstention_accuracy"] == 1.0

    saved = save_run(run, tmp_path)
    assert saved.is_file()
    reloaded = load_run(run.run_id, tmp_path)
    assert reloaded.run_id == run.run_id
    summaries = list_run_summaries(tmp_path)
    assert len(summaries) == 1
    assert summaries[0]["git_sha"] == "abc1234"


def test_regression_gate_catches_hallucinating_provider(acme_dataset_path: Path) -> None:
    base_cfg = EvalConfig(
        name="baseline-grounded",
        dataset_path=str(acme_dataset_path),
        chunker=ChunkerConfig(kind="heading", chunk_size=120, overlap=20),
        retriever=RetrieverConfig(kind="hybrid", top_k=3),
        provider=ProviderConfig(kind="mock", model="mock-grounded-v1", mock_mode="grounded"),
        abstention_threshold=0.45,
    )
    bad_cfg = base_cfg.model_copy(
        update={
            "name": "bad-hallucinator",
            "provider": ProviderConfig(
                kind="mock", model="mock-hallucinating-v1", mock_mode="hallucinating"
            ),
        }
    )
    baseline = run_evaluation(base_cfg, git_sha="base001")
    candidate = run_evaluation(bad_cfg, git_sha="bad002")

    diff = compare_runs(baseline, candidate)
    assert diff.metric_deltas["groundedness"] < 0
    assert len(diff.regressed_cases) > 0

    policy = GateThresholds(
        min_metrics={"pass_rate": 0.85, "groundedness": 0.9},
        max_regression={"groundedness": 0.05},
        max_latency_p95_ms=500.0,
    )
    result = evaluate_gate(candidate, policy, baseline=baseline)
    assert not result.passed
    assert any(v.metric == "groundedness" for v in result.violations)
