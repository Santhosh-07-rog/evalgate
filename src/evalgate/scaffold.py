"""FDE project scaffolding: generate a ready-to-run domain dataset, config, and gate policy."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
StarterProvider = Literal["mock", "ollama", "openai_compat"]


def normalize_suite_slug(name: str) -> str:
    """Convert an arbitrary suite name into a safe filesystem slug."""
    slug = _SLUG_CLEAN_RE.sub("_", name.strip().lower()).strip("_")
    if not slug:
        raise ValueError(f"Suite name {name!r} must contain alphanumeric characters.")
    return slug


def _starter_markdown(title: str) -> str:
    return (
        f"# {title} Knowledge Base\n\n"
        "## Core Service Policy\n"
        f"{title} supports standard onboarding within 5 business days with email support "
        "included on all paid tiers. Dedicated technical account managers are available on "
        "Enterprise annual contracts.\n\n"
        "## Security and Access\n"
        "All API requests must use TLS 1.3 and scoped bearer tokens rotated every 90 days. "
        "Audit logs are retained for 365 days on Pro plans.\n"
    )


def _starter_cases(slug: str, title: str) -> list[dict]:
    return [
        {
            "case_id": f"{slug}-01",
            "question": f"How many business days does standard onboarding take for {title}?",
            "expected_doc_ids": ["overview"],
            "reference_answer": "Standard onboarding takes 5 business days.",
            "category": "factual",
            "assertions": {"must_include": ["5 business days"]},
        },
        {
            "case_id": f"{slug}-02",
            "question": (
                "How long are audit logs retained on Pro plans and which TLS version applies?"
            ),
            "expected_doc_ids": ["overview"],
            "reference_answer": (
                "TLS 1.3 is required and audit logs are retained for 365 days on Pro."
            ),
            "category": "security",
            "assertions": {"must_include": ["TLS 1.3", "365 days"]},
        },
        {
            "case_id": f"{slug}-03",
            "question": f"Does {title} offer on-premise mainframe Cobol migration services?",
            "expected_doc_ids": [],
            "reference_answer": "",
            "category": "abstention",
            "assertions": {"must_abstain": True},
        },
    ]


def _provider_block(provider: StarterProvider) -> str:
    if provider == "ollama":
        return (
            "provider:\n"
            "  kind: ollama\n"
            "  model: llama3.2:3b\n"
            "  base_url: http://localhost:11434\n"
            "  temperature: 0.0\n"
            "  max_tokens: 320\n"
        )
    if provider == "openai_compat":
        return (
            "provider:\n"
            "  kind: openai_compat\n"
            "  model: gpt-4o-mini\n"
            "  base_url: https://api.openai.com/v1\n"
            "  api_key_env: OPENAI_API_KEY\n"
            "  temperature: 0.0\n"
            "  max_tokens: 320\n"
        )
    return (
        "provider:\n"
        "  kind: mock\n"
        "  model: mock-grounded-v1\n"
        "  mock_mode: grounded\n"
    )


def scaffold_suite(
    name: str,
    output_dir: str | Path = ".",
    provider: StarterProvider = "mock",
    force: bool = False,
) -> dict[str, Path]:
    """Create a complete runnable EvalGate suite under `output_dir`."""
    slug = normalize_suite_slug(name)
    title = slug.replace("_", " ").title()
    root = Path(output_dir).resolve()

    dataset_dir = root / "datasets" / slug
    corpus_file = dataset_dir / "corpus" / "overview.md"
    cases_file = dataset_dir / "cases.jsonl"
    config_file = root / "configs" / f"{slug}.yaml"
    gate_file = root / "configs" / f"{slug}_gate.yaml"

    targets = {
        "corpus": corpus_file,
        "cases": cases_file,
        "config": config_file,
        "gate": gate_file,
    }
    if not force:
        existing = [p for p in targets.values() if p.exists()]
        if existing:
            joined = ", ".join(str(p) for p in existing)
            raise FileExistsError(f"Refusing to overwrite existing file(s): {joined}")

    corpus_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.parent.mkdir(parents=True, exist_ok=True)

    corpus_file.write_text(_starter_markdown(title), encoding="utf-8")
    cases_lines = [json.dumps(case) for case in _starter_cases(slug, title)]
    cases_file.write_text("\n".join(cases_lines) + "\n", encoding="utf-8")

    config_yaml = (
        f"name: {slug.replace('_', '-')}\n"
        f"description: Starter RAG evaluation suite for {title}.\n"
        f"dataset_path: ../datasets/{slug}\n"
        "chunker:\n"
        "  kind: heading\n"
        "  chunk_size: 120\n"
        "  overlap: 20\n"
        "retriever:\n"
        "  kind: hybrid\n"
        "  top_k: 3\n"
        "  rrf_k: 60\n"
        "  bm25_weight: 0.45\n"
        "  tfidf_weight: 0.25\n"
        "  dense_weight: 0.30\n"
        "  embedding:\n"
        "    kind: char_ngram\n"
        "    model: hash-ngram-256\n"
        "    dimensions: 256\n"
        "  reranker: lexical_overlap\n"
        "  rerank_candidates: 10\n"
        f"{_provider_block(provider)}"
        "abstention_threshold: 0.45\n"
        "coverage_mode: idf\n"
        "seed: 42\n"
    )
    config_file.write_text(config_yaml, encoding="utf-8")

    gate_yaml = (
        f"# CI regression gate policy for {title}\n"
        "min_metrics:\n"
        "  pass_rate: 0.85\n"
        "  recall_at_k: 0.90\n"
        "  groundedness: 0.90\n"
        "  citation_accuracy: 0.85\n"
        "max_regression:\n"
        "  pass_rate: 0.05\n"
        "  recall_at_k: 0.05\n"
        "  groundedness: 0.05\n"
        "max_latency_p95_ms: 500.0\n"
        "max_avg_cost_usd: 0.05\n"
    )
    gate_file.write_text(gate_yaml, encoding="utf-8")
    return targets
