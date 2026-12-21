"""PR-ready Markdown reports for single runs, run diffs, and gate results."""

from __future__ import annotations

from evalgate.schemas import ComparisonReport, EvalRun, GateResult


def _fmt_delta(delta: float) -> str:
    if delta > 0:
        return f"+{delta:.4f}"
    return f"{delta:.4f}"


def render_run_markdown(run: EvalRun, max_failures: int = 8) -> str:
    """Render a concise Markdown summary suitable for GitHub Actions job summaries."""
    s = run.summary
    lines = [
        f"## EvalGate Run — `{run.config.name}`",
        "",
        f"- **Run ID:** `{run.run_id}`",
        (
            f"- **Dataset:** `{run.dataset_name}` "
            f"({run.corpus_doc_count} docs, {run.chunk_count} chunks)"
        ),
        (
            f"- **Pipeline:** `{run.config.chunker.kind}` chunker · "
            f"`{run.config.retriever.kind}` retriever (top-{run.config.retriever.top_k}) · "
            f"`{run.config.provider.kind}` (`{run.config.provider.model}`)"
        ),
        f"- **Pass Rate:** **{s.passed_cases}/{s.total_cases} ({s.pass_rate * 100:.1f}%)**",
        f"- **Latency:** p50 `{s.latency_p50_ms:.2f} ms` · p95 `{s.latency_p95_ms:.2f} ms`",
        f"- **Cost:** `${s.total_cost_usd:.6f}` total (`${s.avg_cost_usd:.6f}` avg/case)",
        "",
        "| Metric | Mean | 95% CI |",
        "| --- | ---: | ---: |",
    ]
    for metric, value in s.mean_metrics.items():
        ci = s.confidence_intervals.get(metric)
        ci_str = f"[{ci.ci_low:.4f}, {ci.ci_high:.4f}]" if ci else "—"
        lines.append(f"| `{metric}` | {value:.4f} | {ci_str} |")

    failures = [case for case in run.cases if not case.passed]
    lines.extend(["", f"### Failing Cases ({len(failures)})", ""])
    if not failures:
        lines.append("All evaluation cases passed.")
    else:
        for case in failures[:max_failures]:
            fallback = f"groundedness={case.metrics['groundedness']:.2f}"
            reasons = "; ".join(case.assertion_failures) or fallback
            lines.append(f"- **`{case.case_id}`** (`{case.category}`): {reasons}")
    return "\n".join(lines) + "\n"


def render_comparison_markdown(
    report: ComparisonReport,
    gate: GateResult | None = None,
) -> str:
    """Render a side-by-side baseline vs candidate diff report for pull requests."""
    header = (
        f"## EvalGate Comparison: `{report.baseline_name}` → `{report.candidate_name}`"
    )
    lines = [header, ""]
    if gate is not None:
        badge = "PASS" if gate.passed else "FAIL"
        lines.append(f"**Regression Gate:** **{badge}** ({gate.checked_rules} rules checked)")
        if gate.violations:
            lines.append("")
            for v in gate.violations:
                lines.append(f"- {v.message}")
        lines.append("")

    lines.extend(
        [
            f"- Baseline: `{report.baseline_run_id}`",
            f"- Candidate: `{report.candidate_run_id}`",
            (
                f"- Improved: **{len(report.improved_cases)}** · "
                f"Regressed: **{len(report.regressed_cases)}** · "
                f"Unchanged: **{report.unchanged_count}**"
            ),
            (
                f"- p95 Latency Delta: `{report.latency_p95_delta_ms:+.2f} ms` · "
                f"Avg Cost Delta: `${report.avg_cost_delta_usd:+.6f}`"
            ),
            "",
            "| Metric | Delta |",
            "| --- | ---: |",
        ]
    )
    for metric, delta in report.metric_deltas.items():
        lines.append(f"| `{metric}` | {_fmt_delta(delta)} |")

    if report.regressed_cases:
        lines.extend(["", "### Regressed Cases", ""])
        for item in report.regressed_cases[:10]:
            score_shift = f"score {item.baseline_score:.2f} -> {item.candidate_score:.2f}"
            detail = "; ".join(item.candidate_failures) or score_shift
            lines.append(f"- **`{item.case_id}`** ({item.delta:+.4f}): {detail}")

    if report.improved_cases:
        lines.extend(["", "### Improved Cases", ""])
        for item in report.improved_cases[:10]:
            lines.append(
                f"- **`{item.case_id}`** ({item.delta:+.4f}): "
                f"{item.baseline_score:.2f} → {item.candidate_score:.2f}"
            )
    return "\n".join(lines) + "\n"
