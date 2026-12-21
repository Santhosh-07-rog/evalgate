"""CI regression gate enforcing absolute metric floors, deltas, latency, and cost budgets."""

from __future__ import annotations

from pathlib import Path

import yaml

from evalgate.schemas import EvalRun, GateResult, GateThresholds, GateViolation


def load_gate_thresholds(path: str | Path) -> GateThresholds:
    """Parse and validate a YAML gate threshold policy."""
    cfg_path = Path(path).resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Gate config not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Gate config must contain a YAML mapping: {cfg_path}")
    return GateThresholds.model_validate(raw)


def _metric_value(run: EvalRun, key: str) -> float | None:
    if key == "pass_rate":
        return run.summary.pass_rate
    return run.summary.mean_metrics.get(key)


def evaluate_gate(
    candidate: EvalRun,
    thresholds: GateThresholds,
    baseline: EvalRun | None = None,
) -> GateResult:
    """Evaluate candidate run against configured absolute and relative regression rules."""
    violations: list[GateViolation] = []
    checked = 0

    for metric, minimum in sorted(thresholds.min_metrics.items()):
        checked += 1
        actual = _metric_value(candidate, metric)
        if actual is None:
            violations.append(
                GateViolation(
                    rule="min_metric",
                    metric=metric,
                    expected=f">= {minimum:.4f}",
                    actual="missing",
                    message=f"Metric '{metric}' is missing from candidate run.",
                )
            )
        elif actual + 1e-9 < minimum:
            violations.append(
                GateViolation(
                    rule="min_metric",
                    metric=metric,
                    expected=f">= {minimum:.4f}",
                    actual=f"{actual:.4f}",
                    message=f"Metric '{metric}' ({actual:.4f}) is below floor ({minimum:.4f}).",
                )
            )

    if baseline is not None:
        for metric, max_drop in sorted(thresholds.max_regression.items()):
            checked += 1
            base_val = _metric_value(baseline, metric)
            cand_val = _metric_value(candidate, metric)
            if base_val is None or cand_val is None:
                violations.append(
                    GateViolation(
                        rule="max_regression",
                        metric=metric,
                        expected=f"drop <= {max_drop:.4f}",
                        actual="missing",
                        message=f"Metric '{metric}' missing when comparing against baseline.",
                    )
                )
                continue
            drop = base_val - cand_val
            if drop > max_drop + 1e-9:
                violations.append(
                    GateViolation(
                        rule="max_regression",
                        metric=metric,
                        expected=f"drop <= {max_drop:.4f}",
                        actual=f"{drop:.4f} ({base_val:.4f} -> {cand_val:.4f})",
                        message=(
                            f"Metric '{metric}' regressed by {drop:.4f} "
                            f"(allowed max drop: {max_drop:.4f})."
                        ),
                    )
                )

    if thresholds.max_latency_p95_ms is not None:
        checked += 1
        actual_p95 = candidate.summary.latency_p95_ms
        if actual_p95 > thresholds.max_latency_p95_ms:
            violations.append(
                GateViolation(
                    rule="max_latency_p95_ms",
                    metric="latency_p95_ms",
                    expected=f"<= {thresholds.max_latency_p95_ms:.2f} ms",
                    actual=f"{actual_p95:.2f} ms",
                    message=(
                        f"p95 latency ({actual_p95:.2f} ms) exceeded budget "
                        f"({thresholds.max_latency_p95_ms:.2f} ms)."
                    ),
                )
            )

    if thresholds.max_avg_cost_usd is not None:
        checked += 1
        actual_cost = candidate.summary.avg_cost_usd
        if actual_cost > thresholds.max_avg_cost_usd:
            violations.append(
                GateViolation(
                    rule="max_avg_cost_usd",
                    metric="avg_cost_usd",
                    expected=f"<= ${thresholds.max_avg_cost_usd:.6f}",
                    actual=f"${actual_cost:.6f}",
                    message=(
                        f"Avg cost (${actual_cost:.6f}) exceeded budget "
                        f"(${thresholds.max_avg_cost_usd:.6f})."
                    ),
                )
            )

    return GateResult(
        passed=not violations,
        candidate_run_id=candidate.run_id,
        baseline_run_id=baseline.run_id if baseline else None,
        violations=violations,
        checked_rules=checked,
    )
