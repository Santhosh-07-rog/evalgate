"""Tests for FDE suite scaffolding (`evalgate init`) and OTel-shaped trace span export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalgate.cli import main
from evalgate.gate import evaluate_gate, load_gate_thresholds
from evalgate.runner import load_config, run_evaluation
from evalgate.scaffold import normalize_suite_slug, scaffold_suite
from evalgate.tracing import SpanRecorder

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_normalize_suite_slug_sanitizes_input() -> None:
    assert normalize_suite_slug("Acme Health Care v2!") == "acme_health_care_v2"
    with pytest.raises(ValueError, match="alphanumeric"):
        normalize_suite_slug("../../../")


def test_scaffolded_suite_runs_and_passes_gate(tmp_path: Path) -> None:
    created = scaffold_suite("Fintech Ops", output_dir=tmp_path, provider="mock")
    assert all(p.is_file() for p in created.values())

    with pytest.raises(FileExistsError):
        scaffold_suite("Fintech Ops", output_dir=tmp_path, provider="mock", force=False)

    cfg = load_config(created["config"])
    traces_path = tmp_path / "traces.jsonl"
    run = run_evaluation(cfg, git_sha="init001", trace_out=traces_path)
    assert run.summary.total_cases == 3
    assert run.summary.pass_rate == 1.0

    policy = load_gate_thresholds(created["gate"])
    gate = evaluate_gate(run, policy)
    assert gate.passed

    assert traces_path.is_file()
    spans = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines()]
    names = {s["name"] for s in spans}
    assert {
        "evalgate.run",
        "evalgate.case",
        "evalgate.retrieve",
        "evalgate.rerank",
        "evalgate.generate",
        "evalgate.score",
    }.issubset(names)

    run_span = next(s for s in spans if s["name"] == "evalgate.run")
    assert run_span["parent_span_id"] is None
    case_span = next(s for s in spans if s["name"] == "evalgate.case")
    assert case_span["parent_span_id"] == run_span["span_id"]
    ret_span = next(s for s in spans if s["name"] == "evalgate.retrieve")
    assert ret_span["parent_span_id"] in {
        s["span_id"] for s in spans if s["name"] == "evalgate.case"
    }
    assert all(s["end_time_unix_nano"] >= s["start_time_unix_nano"] for s in spans)


def test_span_recorder_marks_errors_and_restores_stack() -> None:
    rec = SpanRecorder(trace_id="a" * 32)
    with pytest.raises(RuntimeError, match="boom"), rec.span("outer"), rec.span("inner"):
        raise RuntimeError("boom")
    by_name = {s.name: s for s in rec.spans}
    assert by_name["inner"].status_code == "ERROR"
    assert by_name["inner"].parent_span_id == by_name["outer"].span_id
    assert by_name["outer"].status_code == "ERROR"
    assert by_name["outer"].attributes["error.type"] == "RuntimeError"


def test_cli_init_and_traces_out(tmp_path: Path) -> None:
    rc = main(["init", "--name", "Support Demo", "--output-dir", str(tmp_path)])
    assert rc == 0
    traces_out = tmp_path / "out" / "spans.jsonl"
    rc_run = main(
        [
            "run",
            "--config",
            str(tmp_path / "configs" / "support_demo.yaml"),
            "--history-dir",
            str(tmp_path / "history"),
            "--traces-out",
            str(traces_out),
        ]
    )
    assert rc_run == 0
    assert traces_out.is_file()
