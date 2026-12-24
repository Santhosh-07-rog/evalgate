"""Tests for Markdown/HTML reporters and CLI end-to-end exit codes."""

from __future__ import annotations

from pathlib import Path

from evalgate.cli import main

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_cli_run_report_and_gate_flow(tmp_path: Path) -> None:
    history = tmp_path / "history"
    base_md = tmp_path / "base.md"
    html_out = tmp_path / "index.html"

    rc = main(
        [
            "run",
            "--config",
            str(REPO_ROOT / "configs" / "hybrid_heading.yaml"),
            "--history-dir",
            str(history),
            "--markdown-out",
            str(base_md),
        ]
    )
    assert rc == 0
    assert base_md.is_file()
    assert "EvalGate Run" in base_md.read_text(encoding="utf-8")

    # Save a regressed run and verify gate exits non-zero.
    rc_bad = main(
        [
            "run",
            "--config",
            str(REPO_ROOT / "configs" / "naive_regression_demo.yaml"),
            "--history-dir",
            str(history),
        ]
    )
    assert rc_bad == 0

    runs = sorted(p.stem for p in history.glob("*.json") if p.name != "index.json")
    assert len(runs) == 2
    good_id = next(r for r in runs if "hybrid-heading" in r)
    bad_id = next(r for r in runs if "naive-regression" in r)

    gate_pass = main(
        [
            "gate",
            "--candidate",
            good_id,
            "--policy",
            str(REPO_ROOT / "configs" / "regression_gate.yaml"),
            "--history-dir",
            str(history),
        ]
    )
    assert gate_pass == 0

    gate_fail = main(
        [
            "gate",
            "--baseline",
            good_id,
            "--candidate",
            bad_id,
            "--policy",
            str(REPO_ROOT / "configs" / "regression_gate.yaml"),
            "--history-dir",
            str(history),
            "--markdown-out",
            str(tmp_path / "diff.md"),
        ]
    )
    assert gate_fail == 1
    assert "FAIL" in (tmp_path / "diff.md").read_text(encoding="utf-8")

    rc_report = main(["report", "--history-dir", str(history), "--out", str(html_out)])
    assert rc_report == 0
    html = html_out.read_text(encoding="utf-8")
    assert '<svg id="trend-chart"' in html
    assert 'id="trend-dataset"' in html
    assert 'id="ab-base"' in html
    assert 'id="ab-cand"' in html
    assert "Side-by-Side A/B Run Comparison" in html
    assert "hybrid-heading-acme" in html
    assert "naive-regression-demo" in html
