"""FastAPI REST service exposing EvalGate runs, comparisons, gates, and live leaderboard."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from evalgate import __version__
from evalgate.compare import compare_runs
from evalgate.gate import evaluate_gate, load_gate_thresholds
from evalgate.reporters.html import render_html_leaderboard
from evalgate.runner import load_config
from evalgate.schemas import ComparisonReport, EvalRun, GateResult, GateThresholds
from evalgate.store import DEFAULT_HISTORY_DIR, list_run_summaries, load_all_runs, load_run

_SAFE_RUN_ID_RE = re.compile(r"^[a-zA-Z0-9._-]+$")


class GateRequest(BaseModel):
    """Request payload for running a regression gate check over HTTP."""

    candidate_run_id: str
    baseline_run_id: str | None = None
    policy_name: str | None = None
    thresholds: GateThresholds | None = None


def _validate_safe_id(value: str, label: str) -> str:
    if not _SAFE_RUN_ID_RE.match(value) or ".." in value:
        raise HTTPException(status_code=400, detail=f"Invalid {label}: {value!r}")
    return value


def _load_safe_run(run_id: str, history_dir: Path) -> EvalRun:
    safe_id = _validate_safe_id(run_id, "run_id")
    try:
        return load_run(safe_id, history_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Run not found: {safe_id}") from exc


def create_app(
    history_dir: str | Path = DEFAULT_HISTORY_DIR,
    configs_dir: str | Path = "configs",
) -> FastAPI:
    """Build a configured FastAPI app bound to local history and config directories."""
    h_dir = Path(history_dir).resolve()
    c_dir = Path(configs_dir).resolve()

    app = FastAPI(
        title="EvalGate API",
        version=__version__,
        description=(
            "REST API for inspecting LLM & RAG evaluation runs, side-by-side diffs, "
            "regression gates, and the live interactive leaderboard."
        ),
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        summaries = list_run_summaries(h_dir)
        return {"status": "ok", "version": __version__, "run_count": len(summaries)}

    @app.get("/", response_class=HTMLResponse)
    def leaderboard() -> str:
        runs = load_all_runs(h_dir)
        return render_html_leaderboard(runs, title="EvalGate — Live Leaderboard")

    @app.get("/api/runs")
    def get_runs(
        dataset: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> list[dict[str, Any]]:
        entries = list_run_summaries(h_dir)
        if dataset:
            entries = [e for e in entries if e.get("dataset_name") == dataset]
        return entries[:limit]

    @app.get("/api/runs/{run_id}", response_model=EvalRun)
    def get_run(run_id: str) -> EvalRun:
        return _load_safe_run(run_id, h_dir)

    @app.get("/api/compare", response_model=ComparisonReport)
    def get_comparison(
        baseline: str = Query(..., description="Baseline run ID"),
        candidate: str = Query(..., description="Candidate run ID"),
    ) -> ComparisonReport:
        base_run = _load_safe_run(baseline, h_dir)
        cand_run = _load_safe_run(candidate, h_dir)
        return compare_runs(base_run, cand_run)

    @app.post("/api/gate", response_model=GateResult)
    def post_gate(payload: GateRequest) -> GateResult:
        cand_run = _load_safe_run(payload.candidate_run_id, h_dir)
        base_run = (
            _load_safe_run(payload.baseline_run_id, h_dir) if payload.baseline_run_id else None
        )
        if payload.thresholds is not None:
            thresholds = payload.thresholds
        elif payload.policy_name is not None:
            safe_name = _validate_safe_id(payload.policy_name, "policy_name")
            policy_path = (c_dir / safe_name).resolve()
            if policy_path.parent != c_dir or not policy_path.is_file():
                raise HTTPException(
                    status_code=404, detail=f"Gate policy not found: {safe_name}"
                )
            thresholds = load_gate_thresholds(policy_path)
        else:
            raise HTTPException(
                status_code=400, detail="Provide either 'thresholds' or 'policy_name'."
            )
        return evaluate_gate(cand_run, thresholds, baseline=base_run)

    @app.get("/api/configs")
    def get_configs() -> list[dict[str, Any]]:
        if not c_dir.is_dir():
            return []
        configs: list[dict[str, Any]] = []
        for path in sorted(c_dir.glob("*.yaml")):
            try:
                cfg = load_config(path)
                configs.append(
                    {
                        "file": path.name,
                        "name": cfg.name,
                        "description": cfg.description,
                        "chunker": cfg.chunker.kind,
                        "retriever": cfg.retriever.kind,
                        "provider": cfg.provider.kind,
                        "model": cfg.provider.model,
                    }
                )
            except Exception:
                # Non-eval YAML files (e.g., gate policy thresholds) are skipped cleanly.
                continue
        return configs

    return app
