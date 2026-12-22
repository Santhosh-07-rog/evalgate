"""Tests for rule-based judge, LLMJudge JSON parsing, and Cohen's kappa calibration."""

from __future__ import annotations

from pathlib import Path

import pytest

from evalgate.judge import (
    CalibrationLabel,
    LLMJudge,
    RuleBaselineJudge,
    calibrate_judge,
    cohens_kappa,
    interpret_kappa,
    load_calibration_labels,
)
from evalgate.providers.base import GenerationResponse
from evalgate.runner import run_evaluation
from evalgate.schemas import ChunkerConfig, EvalConfig, ProviderConfig, RetrieverConfig


def test_cohens_kappa_bands_and_edge_cases() -> None:
    assert cohens_kappa([True, True, False, False], [True, True, False, False]) == pytest.approx(
        1.0
    )
    assert cohens_kappa([True, False, True, False], [False, True, False, True]) < 0.0
    # Degenerate constant labels with total agreement.
    assert cohens_kappa([True, True, True], [True, True, True]) == 1.0
    assert interpret_kappa(0.85) == "almost_perfect"
    assert interpret_kappa(0.65) == "substantial"
    assert interpret_kappa(-0.1) == "poor"


def test_rule_judge_calibration_detects_hallucinations(acme_dataset_path: Path) -> None:
    cfg = EvalConfig(
        name="hallucination-calib",
        dataset_path=str(acme_dataset_path),
        chunker=ChunkerConfig(kind="heading", chunk_size=120, overlap=20),
        retriever=RetrieverConfig(kind="hybrid", top_k=3),
        provider=ProviderConfig(
            kind="mock", model="mock-hallucinating-v1", mock_mode="hallucinating"
        ),
        abstention_threshold=0.45,
    )
    run = run_evaluation(cfg, git_sha="cal001")
    labels = [
        CalibrationLabel(case_id="acme-01", human_pass=False, notes="Contains fabricated claim"),
        CalibrationLabel(case_id="acme-15", human_pass=False, notes="Failed to abstain"),
        CalibrationLabel(case_id="acme-16", human_pass=False, notes="Failed to abstain"),
    ]
    report = calibrate_judge(run, labels, RuleBaselineJudge())
    assert report.total_labeled == 3
    assert report.agreement_rate == 1.0
    assert report.tn == 3


def test_llm_judge_parses_fenced_json(acme_dataset_path: Path) -> None:
    cfg = EvalConfig(
        name="clean-run",
        dataset_path=str(acme_dataset_path),
        chunker=ChunkerConfig(kind="heading", chunk_size=120, overlap=20),
        retriever=RetrieverConfig(kind="hybrid", top_k=3),
        provider=ProviderConfig(kind="mock", model="mock-grounded-v1", mock_mode="grounded"),
        abstention_threshold=0.45,
    )
    run = run_evaluation(cfg, git_sha="cal002")
    judge = LLMJudge(ProviderConfig(kind="mock", model="mock-judge"))

    class _StubProvider:
        def generate(self, question: str, retrieved: list, evidence_coverage: float):
            del question, retrieved, evidence_coverage
            return GenerationResponse(
                text='```json\n{"score": 5, "passed": true, "rationale": "Exact match."}\n```',
                prompt_tokens=10,
                completion_tokens=12,
                model="stub-judge",
            )

    judge._provider = _StubProvider()  # type: ignore[assignment]
    verdict = judge.evaluate(run.cases[0])
    assert verdict.passed is True
    assert verdict.score == 5
    assert verdict.rationale == "Exact match."


def test_load_calibration_labels_fixture(acme_dataset_path: Path) -> None:
    labels = load_calibration_labels(acme_dataset_path / "judge_calibration.jsonl")
    assert len(labels) == 10
    assert all(isinstance(item.human_pass, bool) for item in labels)
