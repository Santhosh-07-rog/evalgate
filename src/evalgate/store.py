"""Persistent JSON run store with a lightweight history index for leaderboards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evalgate.schemas import EvalRun

DEFAULT_HISTORY_DIR = Path("history")
INDEX_FILENAME = "index.json"


def _summary_entry(run: EvalRun, filename: str) -> dict[str, Any]:
    return {
        "run_id": run.run_id,
        "timestamp_utc": run.timestamp_utc,
        "name": run.config.name,
        "dataset_name": run.dataset_name,
        "chunker": run.config.chunker.kind,
        "retriever": run.config.retriever.kind,
        "provider": run.config.provider.kind,
        "model": run.config.provider.model,
        "git_sha": run.git_sha,
        "pass_rate": run.summary.pass_rate,
        "passed_cases": run.summary.passed_cases,
        "total_cases": run.summary.total_cases,
        "mean_metrics": run.summary.mean_metrics,
        "latency_p95_ms": run.summary.latency_p95_ms,
        "avg_cost_usd": run.summary.avg_cost_usd,
        "file": filename,
    }


def save_run(run: EvalRun, history_dir: str | Path = DEFAULT_HISTORY_DIR) -> Path:
    """Persist an EvalRun JSON file and update `index.json` sorted newest-first."""
    target_dir = Path(history_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{run.run_id}.json"
    run_path = target_dir / filename
    run_path.write_text(run.model_dump_json(indent=2), encoding="utf-8")

    index_path = target_dir / INDEX_FILENAME
    entries: list[dict[str, Any]] = []
    if index_path.is_file():
        loaded = json.loads(index_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            entries = [e for e in loaded if isinstance(e, dict) and e.get("run_id") != run.run_id]

    entries.append(_summary_entry(run, filename))
    entries.sort(key=lambda e: str(e.get("timestamp_utc", "")), reverse=True)
    index_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    return run_path


def load_run(run_ref: str | Path, history_dir: str | Path = DEFAULT_HISTORY_DIR) -> EvalRun:
    """Load an EvalRun either by explicit JSON file path or by run_id inside history_dir."""
    direct = Path(run_ref)
    if direct.is_file():
        return EvalRun.model_validate_json(direct.read_text(encoding="utf-8"))

    target = Path(history_dir) / f"{run_ref}.json"
    if target.is_file():
        return EvalRun.model_validate_json(target.read_text(encoding="utf-8"))

    raise FileNotFoundError(f"Could not find evaluation run: {run_ref}")


def load_all_runs(history_dir: str | Path = DEFAULT_HISTORY_DIR) -> list[EvalRun]:
    """Load all persisted EvalRun records sorted oldest-to-newest for trend plotting."""
    target_dir = Path(history_dir)
    if not target_dir.is_dir():
        return []
    runs: list[EvalRun] = []
    for path in sorted(target_dir.glob("*.json")):
        if path.name == INDEX_FILENAME:
            continue
        runs.append(EvalRun.model_validate_json(path.read_text(encoding="utf-8")))
    runs.sort(key=lambda r: r.timestamp_utc)
    return runs


def list_run_summaries(history_dir: str | Path = DEFAULT_HISTORY_DIR) -> list[dict[str, Any]]:
    """Return index entries newest-first; rebuilds from JSON files if index is missing."""
    target_dir = Path(history_dir)
    index_path = target_dir / INDEX_FILENAME
    if index_path.is_file():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    runs = load_all_runs(target_dir)
    entries = [_summary_entry(r, f"{r.run_id}.json") for r in reversed(runs)]
    return entries
