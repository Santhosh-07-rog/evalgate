"""Side-by-side comparison engine for detecting regressions and improvements."""

from __future__ import annotations

from evalgate.schemas import CaseDelta, CaseResult, ComparisonReport, EvalRun

_COMPOSITE_KEYS = ("recall_at_k", "groundedness", "citation_accuracy", "assertion_pass")


def _composite_score(case: CaseResult) -> float:
    vals = [case.metrics[k] for k in _COMPOSITE_KEYS if k in case.metrics]
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def compare_runs(baseline: EvalRun, candidate: EvalRun) -> ComparisonReport:
    """Compare a candidate run against a baseline run and bucket changed cases."""
    metric_keys = sorted(
        set(baseline.summary.mean_metrics) | set(candidate.summary.mean_metrics)
    )
    metric_deltas = {
        key: round(
            candidate.summary.mean_metrics.get(key, 0.0)
            - baseline.summary.mean_metrics.get(key, 0.0),
            4,
        )
        for key in metric_keys
    }

    base_cases = {case.case_id: case for case in baseline.cases}
    cand_cases = {case.case_id: case for case in candidate.cases}
    shared_ids = sorted(set(base_cases) & set(cand_cases))

    improved: list[CaseDelta] = []
    regressed: list[CaseDelta] = []
    unchanged = 0

    for case_id in shared_ids:
        b_case = base_cases[case_id]
        c_case = cand_cases[case_id]
        b_score = _composite_score(b_case)
        c_score = _composite_score(c_case)
        delta = round(c_score - b_score, 4)

        m_keys = sorted(set(b_case.metrics) | set(c_case.metrics))
        m_deltas = {
            k: round(c_case.metrics.get(k, 0.0) - b_case.metrics.get(k, 0.0), 4) for k in m_keys
        }
        entry = CaseDelta(
            case_id=case_id,
            category=c_case.category,
            baseline_passed=b_case.passed,
            candidate_passed=c_case.passed,
            baseline_score=b_score,
            candidate_score=c_score,
            delta=delta,
            metric_deltas=m_deltas,
            candidate_failures=c_case.assertion_failures,
        )
        if (not b_case.passed and c_case.passed) or delta > 0.001:
            improved.append(entry)
        elif (b_case.passed and not c_case.passed) or delta < -0.001:
            regressed.append(entry)
        else:
            unchanged += 1

    improved.sort(key=lambda item: item.delta, reverse=True)
    regressed.sort(key=lambda item: item.delta)

    return ComparisonReport(
        baseline_run_id=baseline.run_id,
        baseline_name=baseline.config.name,
        candidate_run_id=candidate.run_id,
        candidate_name=candidate.config.name,
        metric_deltas=metric_deltas,
        latency_p95_delta_ms=round(
            candidate.summary.latency_p95_ms - baseline.summary.latency_p95_ms, 4
        ),
        avg_cost_delta_usd=round(
            candidate.summary.avg_cost_usd - baseline.summary.avg_cost_usd, 6
        ),
        improved_cases=improved,
        regressed_cases=regressed,
        unchanged_count=unchanged,
    )
