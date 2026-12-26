"""Command-line interface for EvalGate."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from evalgate import __version__
from evalgate.compare import compare_runs
from evalgate.gate import evaluate_gate, load_gate_thresholds
from evalgate.judge import (
    LLMJudge,
    RuleBaselineJudge,
    calibrate_judge,
    calibrate_judge_suite,
    load_calibration_labels,
    load_judge_suite,
    render_calibration_markdown,
)
from evalgate.reporters import (
    render_comparison_markdown,
    render_html_leaderboard,
    render_run_markdown,
)
from evalgate.runner import load_config, run_evaluation
from evalgate.scaffold import scaffold_suite
from evalgate.schemas import ProviderConfig
from evalgate.store import (
    DEFAULT_HISTORY_DIR,
    list_run_summaries,
    load_all_runs,
    load_run,
    save_run,
)


def _cmd_run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    run = run_evaluation(config, trace_out=args.traces_out)
    saved_path = save_run(run, args.history_dir)

    if args.markdown_out:
        out = Path(args.markdown_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_run_markdown(run), encoding="utf-8")

    s = run.summary
    print(f"Run saved: {saved_path}")
    if args.traces_out:
        print(f"Traces:    {args.traces_out}")
    print(f"Run ID:    {run.run_id}")
    print(f"Dataset:   {run.dataset_name} ({run.corpus_doc_count} docs, {run.chunk_count} chunks)")
    print(f"Pass rate: {s.passed_cases}/{s.total_cases} ({s.pass_rate * 100:.1f}%)")
    for metric, value in s.mean_metrics.items():
        print(f"  {metric:20s} {value:.4f}")
    print(f"Latency:   p50={s.latency_p50_ms:.2f}ms  p95={s.latency_p95_ms:.2f}ms")
    print(f"Cost:      total=${s.total_cost_usd:.6f}  avg=${s.avg_cost_usd:.6f}/case")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    baseline = load_run(args.baseline, args.history_dir)
    candidate = load_run(args.candidate, args.history_dir)
    report = compare_runs(baseline, candidate)
    md = render_comparison_markdown(report)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        print(f"Comparison report written to: {out}")
    else:
        print(md)
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    candidate = load_run(args.candidate, args.history_dir)
    baseline = load_run(args.baseline, args.history_dir) if args.baseline else None
    thresholds = load_gate_thresholds(args.policy)
    result = evaluate_gate(candidate, thresholds, baseline=baseline)

    if args.markdown_out and baseline is not None:
        report = compare_runs(baseline, candidate)
        out = Path(args.markdown_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_comparison_markdown(report, gate=result), encoding="utf-8")

    status = "PASS" if result.passed else "FAIL"
    print(f"Gate status: {status} ({result.checked_rules} rules checked)")
    for violation in result.violations:
        print(f"  [FAIL] {violation.message}")
    return 0 if result.passed else 1


def _cmd_report(args: argparse.Namespace) -> int:
    runs = load_all_runs(args.history_dir)
    if not runs:
        print(f"No runs found in {args.history_dir}. Run `evalgate run` first.", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    html = render_html_leaderboard(runs, title=args.title)
    out.write_text(html, encoding="utf-8")
    print(f"HTML leaderboard written to: {out} ({len(runs)} run(s))")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    if args.judge == "rule":
        judge = RuleBaselineJudge(pass_threshold=args.pass_threshold)
    else:
        p_cfg = ProviderConfig(
            kind=args.judge,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
        )
        judge = LLMJudge(p_cfg, pass_threshold=args.pass_threshold)

    if args.suite:
        entries = load_judge_suite(args.suite)
        report = calibrate_judge_suite(entries, judge, suite_id=Path(args.suite).stem)
    elif args.run and args.labels:
        run = load_run(args.run, args.history_dir)
        labels = load_calibration_labels(args.labels)
        report = calibrate_judge(run, labels, judge)
    else:
        print(
            "Provide either --suite <suite.jsonl> or both --run and --labels.",
            file=sys.stderr,
        )
        return 1

    md = render_calibration_markdown(report)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        print(f"Calibration report written to: {out}")
    else:
        print(md)
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    created = scaffold_suite(
        name=args.name,
        output_dir=args.output_dir,
        provider=args.provider,
        force=args.force,
    )
    print(f"Scaffolded EvalGate suite '{args.name}':")
    for label, path in created.items():
        print(f"  {label:7s} {path}")
    print(f"\nNext: evalgate run --config {created['config']}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from evalgate.api import create_app
    except ImportError:
        print(
            "FastAPI extras not installed. Run: pip install -e '.[api]'",
            file=sys.stderr,
        )
        return 1
    app = create_app(history_dir=args.history_dir, configs_dir=args.configs_dir)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_list_runs(args: argparse.Namespace) -> int:
    entries = list_run_summaries(args.history_dir)
    if args.json:
        print(json.dumps(entries, indent=2))
        return 0
    if not entries:
        print("No runs recorded yet.")
        return 0
    header = (
        f"{'RUN ID':34s} {'DATASET':14s} {'PIPELINE':18s} "
        f"{'PASS':7s} {'RECALL':7s} {'GROUND':7s}"
    )
    print(header)
    for e in entries:
        metrics = e.get("mean_metrics") or {}
        pipeline = f"{e.get('chunker')}/{e.get('retriever')}"
        print(
            f"{str(e.get('run_id'))[:34]:34s} "
            f"{str(e.get('dataset_name'))[:14]:14s} "
            f"{pipeline[:18]:18s} "
            f"{float(e.get('pass_rate', 0.0)) * 100:5.1f}%  "
            f"{float(metrics.get('recall_at_k', 0.0)):6.3f}  "
            f"{float(metrics.get('groundedness', 0.0)):6.3f}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalgate",
        description="LLM & RAG evaluation harness with CI regression gates and leaderboard.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Execute an evaluation config and persist run results.")
    run_p.add_argument("--config", required=True, help="Path to evaluation YAML config.")
    run_p.add_argument("--history-dir", default=str(DEFAULT_HISTORY_DIR))
    run_p.add_argument(
        "--markdown-out", default=None, help="Optional Markdown summary output path."
    )
    run_p.add_argument(
        "--traces-out",
        default=None,
        help="Optional OTel-compatible JSONL trace spans output path.",
    )
    run_p.set_defaults(func=_cmd_run)

    cmp_p = sub.add_parser("compare", help="Compare candidate run against a baseline run.")
    cmp_p.add_argument("--baseline", required=True, help="Baseline run ID or JSON path.")
    cmp_p.add_argument("--candidate", required=True, help="Candidate run ID or JSON path.")
    cmp_p.add_argument("--history-dir", default=str(DEFAULT_HISTORY_DIR))
    cmp_p.add_argument("--out", default=None, help="Optional Markdown diff output path.")
    cmp_p.set_defaults(func=_cmd_compare)

    gate_p = sub.add_parser("gate", help="Enforce CI regression thresholds on a run.")
    gate_p.add_argument("--candidate", required=True, help="Candidate run ID or JSON path.")
    gate_p.add_argument("--baseline", default=None, help="Optional baseline run ID or JSON path.")
    gate_p.add_argument("--policy", required=True, help="Path to gate policy YAML.")
    gate_p.add_argument("--history-dir", default=str(DEFAULT_HISTORY_DIR))
    gate_p.add_argument("--markdown-out", default=None, help="Optional Markdown diff output path.")
    gate_p.set_defaults(func=_cmd_gate)

    rep_p = sub.add_parser("report", help="Generate standalone interactive HTML leaderboard.")
    rep_p.add_argument("--history-dir", default=str(DEFAULT_HISTORY_DIR))
    rep_p.add_argument("--out", default="docs/index.html")
    rep_p.add_argument("--title", default="EvalGate Leaderboard")
    rep_p.set_defaults(func=_cmd_report)

    cal_p = sub.add_parser("calibrate", help="Calibrate an automated judge against human labels.")
    cal_p.add_argument("--run", default=None, help="Run ID or JSON path to evaluate.")
    cal_p.add_argument("--labels", default=None, help="Human-labeled calibration JSONL file.")
    cal_p.add_argument(
        "--suite",
        default=None,
        help="Standalone balanced judge benchmark JSONL (overrides --run/--labels).",
    )
    cal_p.add_argument(
        "--judge", choices=["rule", "ollama", "openai_compat"], default="rule"
    )
    cal_p.add_argument("--model", default="llama3.2:3b", help="Model name for LLM judge mode.")
    cal_p.add_argument("--base-url", default=None, help="Optional endpoint URL for LLM judge.")
    cal_p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    cal_p.add_argument("--pass-threshold", type=int, default=4)
    cal_p.add_argument("--history-dir", default=str(DEFAULT_HISTORY_DIR))
    cal_p.add_argument("--out", default=None, help="Optional Markdown report output path.")
    cal_p.set_defaults(func=_cmd_calibrate)

    init_p = sub.add_parser("init", help="Scaffold a new domain dataset, YAML config, and gate.")
    init_p.add_argument("--name", required=True, help="Client or domain suite name.")
    init_p.add_argument("--output-dir", default=".", help="Target root directory.")
    init_p.add_argument(
        "--provider", choices=["mock", "ollama", "openai_compat"], default="mock"
    )
    init_p.add_argument("--force", action="store_true", help="Overwrite existing scaffold files.")
    init_p.set_defaults(func=_cmd_init)

    srv_p = sub.add_parser("serve", help="Start the FastAPI dashboard & REST API server.")
    srv_p.add_argument("--host", default="127.0.0.1")
    srv_p.add_argument("--port", type=int, default=8000)
    srv_p.add_argument("--history-dir", default=str(DEFAULT_HISTORY_DIR))
    srv_p.add_argument("--configs-dir", default="configs")
    srv_p.set_defaults(func=_cmd_serve)

    ls_p = sub.add_parser("list-runs", help="List persisted evaluation runs.")
    ls_p.add_argument("--history-dir", default=str(DEFAULT_HISTORY_DIR))
    ls_p.add_argument("--json", action="store_true")
    ls_p.set_defaults(func=_cmd_list_runs)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
