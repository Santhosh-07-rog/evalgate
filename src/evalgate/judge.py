"""LLM-as-a-Judge evaluator and Cohen's kappa calibration against human labels."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field

from evalgate.metrics.generation import score_generation
from evalgate.providers import build_provider
from evalgate.schemas import (
    CaseAssertions,
    CaseResult,
    Chunk,
    EvalRun,
    ProviderConfig,
    RetrievedChunk,
)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"(\{.*\})", re.DOTALL)


class CalibrationLabel(BaseModel):
    """Human ground-truth judgment for calibrating an automated judge."""

    case_id: str
    human_pass: bool
    notes: str = ""


class JudgeSuiteEntry(BaseModel):
    """Standalone human-labeled candidate answer for generator-independent judge calibration."""

    case_id: str
    question: str
    context_doc_id: str
    context_text: str
    candidate_answer: str
    expected_doc_ids: list[str] = Field(default_factory=list)
    reference_answer: str = ""
    assertions: CaseAssertions = Field(default_factory=CaseAssertions)
    human_pass: bool
    notes: str = ""


class JudgeVerdict(BaseModel):
    """Structured rubric verdict returned by a rule-based or LLM judge."""

    case_id: str
    judge_name: str
    passed: bool
    score: int = Field(ge=1, le=5)
    rationale: str


class JudgeDisagreement(BaseModel):
    """Trace where human and automated judge disagreed."""

    case_id: str
    human_pass: bool
    judge_pass: bool
    judge_score: int
    rationale: str
    notes: str = ""


class CalibrationReport(BaseModel):
    """Statistical alignment report between automated judge and human labels."""

    judge_name: str
    run_id: str
    total_labeled: int
    agreement_rate: float
    cohens_kappa: float
    kappa_band: str
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    verdicts: list[JudgeVerdict] = Field(default_factory=list)
    disagreements: list[JudgeDisagreement] = Field(default_factory=list)


class Judge(Protocol):
    """Common interface for automated case evaluators."""

    name: str

    def evaluate(self, case: CaseResult) -> JudgeVerdict: ...


class RuleBaselineJudge:
    """Zero-cost deterministic rubric judge for CI calibration baselines."""

    def __init__(self, pass_threshold: int = 4, min_groundedness: float = 0.70) -> None:
        self.name = "rule-rubric-v1"
        self._pass_threshold = pass_threshold
        self._min_groundedness = min_groundedness

    def evaluate(self, case: CaseResult) -> JudgeVerdict:
        grounded = case.metrics.get("groundedness", 0.0)
        cite = case.metrics.get("citation_accuracy", 0.0)
        assertions = case.metrics.get("assertion_pass", 0.0)
        weighted = 0.45 * grounded + 0.25 * cite + 0.30 * assertions
        score = max(1, min(5, int(round(1.0 + 4.0 * weighted))))
        passed = (
            score >= self._pass_threshold
            and grounded >= self._min_groundedness
            and not case.assertion_failures
        )
        rationale = (
            f"grounded={grounded:.2f}, citation={cite:.2f}, assertions={assertions:.2f}"
        )
        if case.assertion_failures:
            rationale += f"; failures={'; '.join(case.assertion_failures)}"
        return JudgeVerdict(
            case_id=case.case_id,
            judge_name=self.name,
            passed=passed,
            score=score,
            rationale=rationale,
        )


def _extract_json_payload(raw_text: str) -> dict:
    """Extract a JSON object from raw LLM output, tolerating fenced markdown blocks."""
    fenced = _JSON_BLOCK_RE.search(raw_text)
    if fenced:
        return json.loads(fenced.group(1))
    braced = _JSON_OBJ_RE.search(raw_text)
    if braced:
        return json.loads(braced.group(1))
    return json.loads(raw_text)


class LLMJudge:
    """Uses any configured Ollama or OpenAI-compatible provider as a rubric judge."""

    def __init__(self, config: ProviderConfig, pass_threshold: int = 4) -> None:
        judge_cfg = config.model_copy(
            update={
                "system_prompt": (
                    "You are a strict RAG evaluation judge. Score the candidate answer from "
                    "1 (wrong or hallucinated) to 5 (accurate, grounded, well-cited). "
                    'Respond ONLY with JSON: '
                    '{"score": <1-5>, "passed": <bool>, "rationale": "<str>"}.'
                )
            }
        )
        self._provider = build_provider(judge_cfg, abstention_threshold=0.0)
        self._pass_threshold = pass_threshold
        self.name = f"llm-judge:{config.kind}/{config.model}"

    def evaluate(self, case: CaseResult) -> JudgeVerdict:
        expected = ", ".join(case.expected_doc_ids) if case.expected_doc_ids else "(must abstain)"
        prompt = (
            f"Question: {case.question}\n"
            f"Expected source docs: {expected}\n"
            f"Candidate answer: {case.answer}\n"
            f"Deterministic failures: {case.assertion_failures or 'none'}\n\n"
            "Evaluate faithfulness to context, citation validity, and completeness."
        )
        retrieved: list[RetrievedChunk] = case.retrieved
        response = self._provider.generate(prompt, retrieved, evidence_coverage=1.0)
        try:
            payload = _extract_json_payload(response.text)
            raw_score = int(payload.get("score", 1))
            score = max(1, min(5, raw_score))
            passed = bool(payload.get("passed", score >= self._pass_threshold))
            rationale = str(payload.get("rationale", "")).strip() or "No rationale returned."
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            score = 1
            passed = False
            rationale = f"Failed to parse judge JSON ({exc}); raw={response.text[:140]!r}"
        return JudgeVerdict(
            case_id=case.case_id,
            judge_name=self.name,
            passed=passed,
            score=score,
            rationale=rationale,
        )


def load_calibration_labels(path: str | Path) -> list[CalibrationLabel]:
    """Load human calibration labels from a JSONL file."""
    file_path = Path(path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Calibration labels file not found: {file_path}")
    labels: list[CalibrationLabel] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            item = CalibrationLabel.model_validate_json(stripped)
        except Exception as exc:
            raise ValueError(f"Invalid label on line {line_no} of {file_path}: {exc}") from exc
        if item.case_id in seen:
            raise ValueError(f"Duplicate case_id '{item.case_id}' in {file_path}")
        seen.add(item.case_id)
        labels.append(item)
    if not labels:
        raise ValueError(f"No calibration labels found in {file_path}")
    return labels


def load_judge_suite(path: str | Path) -> list[JudgeSuiteEntry]:
    """Load standalone balanced human-labeled judge benchmark cases from JSONL."""
    file_path = Path(path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Judge suite file not found: {file_path}")
    entries: list[JudgeSuiteEntry] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            item = JudgeSuiteEntry.model_validate_json(stripped)
        except Exception as exc:
            raise ValueError(
                f"Invalid suite entry on line {line_no} of {file_path}: {exc}"
            ) from exc
        if item.case_id in seen:
            raise ValueError(f"Duplicate case_id '{item.case_id}' in {file_path}")
        seen.add(item.case_id)
        entries.append(item)
    if not entries:
        raise ValueError(f"No judge suite entries found in {file_path}")
    return entries


def _entry_to_case_result(entry: JudgeSuiteEntry) -> CaseResult:
    retrieved = [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id=f"{entry.context_doc_id}::suite::000",
                doc_id=entry.context_doc_id,
                heading=entry.context_doc_id,
                text=entry.context_text,
            ),
            score=1.0,
            rank=1,
        )
    ]
    gen_metrics, failures, cited, abstained = score_generation(
        answer=entry.candidate_answer,
        retrieved=retrieved,
        expected_doc_ids=entry.expected_doc_ids,
        reference_answer=entry.reference_answer,
        assertions=entry.assertions,
    )
    return CaseResult(
        case_id=entry.case_id,
        category="judge_suite",
        question=entry.question,
        expected_doc_ids=entry.expected_doc_ids,
        retrieved=retrieved,
        answer=entry.candidate_answer,
        cited_doc_ids=cited,
        abstained=abstained,
        metrics=gen_metrics,
        assertion_failures=failures,
        passed=not failures and gen_metrics["groundedness"] >= 0.70,
        latency_ms=0.0,
        prompt_tokens=0,
        completion_tokens=0,
        cost_usd=0.0,
    )


def calibrate_judge_suite(
    entries: list[JudgeSuiteEntry],
    judge: Judge,
    suite_id: str = "standalone-suite",
) -> CalibrationReport:
    """Calibrate a judge on a balanced standalone JSONL benchmark of PASS/FAIL examples."""
    human_seq: list[bool] = []
    pred_seq: list[bool] = []
    verdicts: list[JudgeVerdict] = []
    disagreements: list[JudgeDisagreement] = []
    tp = fp = tn = fn = 0

    for entry in entries:
        case = _entry_to_case_result(entry)
        verdict = judge.evaluate(case)
        verdicts.append(verdict)
        human_seq.append(entry.human_pass)
        pred_seq.append(verdict.passed)

        if entry.human_pass and verdict.passed:
            tp += 1
        elif not entry.human_pass and verdict.passed:
            fp += 1
        elif not entry.human_pass and not verdict.passed:
            tn += 1
        else:
            fn += 1

        if entry.human_pass != verdict.passed:
            disagreements.append(
                JudgeDisagreement(
                    case_id=entry.case_id,
                    human_pass=entry.human_pass,
                    judge_pass=verdict.passed,
                    judge_score=verdict.score,
                    rationale=verdict.rationale,
                    notes=entry.notes,
                )
            )

    total = len(human_seq)
    agreement = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    kappa = cohens_kappa(human_seq, pred_seq)

    return CalibrationReport(
        judge_name=judge.name,
        run_id=suite_id,
        total_labeled=total,
        agreement_rate=round(agreement, 4),
        cohens_kappa=round(kappa, 4),
        kappa_band=interpret_kappa(kappa),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        verdicts=verdicts,
        disagreements=disagreements,
    )


def cohens_kappa(human: list[bool], predicted: list[bool]) -> float:
    """Compute chance-corrected inter-rater agreement (Cohen's kappa)."""
    if len(human) != len(predicted):
        raise ValueError("human and predicted label sequences must have equal length")
    n = len(human)
    if n == 0:
        return 0.0
    p_o = sum(1 for h, p in zip(human, predicted, strict=True) if h == p) / n
    h_pos = sum(1 for h in human if h) / n
    p_pos = sum(1 for p in predicted if p) / n
    p_e = h_pos * p_pos + (1.0 - h_pos) * (1.0 - p_pos)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def interpret_kappa(kappa: float) -> str:
    """Landis & Koch qualitative interpretation band for Cohen's kappa."""
    if kappa < 0.0:
        return "poor"
    if kappa <= 0.20:
        return "slight"
    if kappa <= 0.40:
        return "fair"
    if kappa <= 0.60:
        return "moderate"
    if kappa <= 0.80:
        return "substantial"
    return "almost_perfect"


def calibrate_judge(
    run: EvalRun,
    labels: list[CalibrationLabel],
    judge: Judge,
) -> CalibrationReport:
    """Evaluate a judge against human labels and compute agreement + error metrics."""
    cases_by_id = {case.case_id: case for case in run.cases}
    human_seq: list[bool] = []
    pred_seq: list[bool] = []
    verdicts: list[JudgeVerdict] = []
    disagreements: list[JudgeDisagreement] = []
    tp = fp = tn = fn = 0

    for label in labels:
        case = cases_by_id.get(label.case_id)
        if case is None:
            raise KeyError(f"Labeled case_id '{label.case_id}' not found in run '{run.run_id}'")
        verdict = judge.evaluate(case)
        verdicts.append(verdict)
        human_seq.append(label.human_pass)
        pred_seq.append(verdict.passed)

        if label.human_pass and verdict.passed:
            tp += 1
        elif not label.human_pass and verdict.passed:
            fp += 1
        elif not label.human_pass and not verdict.passed:
            tn += 1
        else:
            fn += 1

        if label.human_pass != verdict.passed:
            disagreements.append(
                JudgeDisagreement(
                    case_id=label.case_id,
                    human_pass=label.human_pass,
                    judge_pass=verdict.passed,
                    judge_score=verdict.score,
                    rationale=verdict.rationale,
                    notes=label.notes,
                )
            )

    total = len(human_seq)
    agreement = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    kappa = cohens_kappa(human_seq, pred_seq)

    return CalibrationReport(
        judge_name=judge.name,
        run_id=run.run_id,
        total_labeled=total,
        agreement_rate=round(agreement, 4),
        cohens_kappa=round(kappa, 4),
        kappa_band=interpret_kappa(kappa),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        verdicts=verdicts,
        disagreements=disagreements,
    )


def render_calibration_markdown(report: CalibrationReport) -> str:
    """Render a concise Markdown summary of judge-vs-human alignment."""
    lines = [
        f"## Judge Calibration — `{report.judge_name}`",
        "",
        f"- **Run ID:** `{report.run_id}`",
        f"- **Labeled Cases:** {report.total_labeled}",
        f"- **Agreement Rate:** **{report.agreement_rate * 100:.1f}%**",
        f"- **Cohen's Kappa (κ):** **{report.cohens_kappa:.4f}** (`{report.kappa_band}`)",
        (
            f"- **Precision / Recall / F1:** "
            f"`{report.precision:.4f}` / `{report.recall:.4f}` / `{report.f1:.4f}`"
        ),
        "",
        "| | Judge PASS | Judge FAIL |",
        "| --- | ---: | ---: |",
        f"| **Human PASS** | {report.tp} | {report.fn} |",
        f"| **Human FAIL** | {report.fp} | {report.tn} |",
    ]
    lines.extend(["", f"### Disagreements ({len(report.disagreements)})", ""])
    if not report.disagreements:
        lines.append("Perfect agreement across all labeled cases.")
    else:
        for item in report.disagreements:
            lines.append(
                f"- **`{item.case_id}`**: human=`{item.human_pass}` vs "
                f"judge=`{item.judge_pass}` (score={item.judge_score}) — {item.rationale}"
            )
    return "\n".join(lines) + "\n"
