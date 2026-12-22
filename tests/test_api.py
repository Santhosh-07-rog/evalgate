"""Integration tests for the FastAPI REST service."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from evalgate.api import create_app
from evalgate.runner import run_evaluation
from evalgate.schemas import ChunkerConfig, EvalConfig, ProviderConfig, RetrieverConfig
from evalgate.store import save_run

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_api_endpoints_and_security_guards(tmp_path: Path, acme_dataset_path: Path) -> None:
    history = tmp_path / "history"
    base_cfg = EvalConfig(
        name="api-base",
        dataset_path=str(acme_dataset_path),
        chunker=ChunkerConfig(kind="heading", chunk_size=120, overlap=20),
        retriever=RetrieverConfig(kind="hybrid", top_k=3),
        provider=ProviderConfig(kind="mock", model="mock-grounded-v1", mock_mode="grounded"),
        abstention_threshold=0.45,
    )
    run = run_evaluation(base_cfg, git_sha="api001")
    save_run(run, history)

    client = TestClient(create_app(history_dir=history, configs_dir=REPO_ROOT / "configs"))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["run_count"] == 1

    runs = client.get("/api/runs", params={"dataset": "acme_support"})
    assert runs.status_code == 200
    assert len(runs.json()) == 1

    detail = client.get(f"/api/runs/{run.run_id}")
    assert detail.status_code == 200
    assert detail.json()["run_id"] == run.run_id

    missing = client.get("/api/runs/does-not-exist")
    assert missing.status_code == 404

    traversal = client.get("/api/runs/..%2Fsecret")
    assert traversal.status_code in {400, 404}

    gate = client.post(
        "/api/gate",
        json={
            "candidate_run_id": run.run_id,
            "baseline_run_id": run.run_id,
            "policy_name": "regression_gate.yaml",
        },
    )
    assert gate.status_code == 200
    assert gate.json()["passed"] is True

    configs = client.get("/api/configs")
    assert configs.status_code == 200
    assert any(c["file"] == "hybrid_heading.yaml" for c in configs.json())

    html = client.get("/")
    assert html.status_code == 200
    assert "EvalGate" in html.text
