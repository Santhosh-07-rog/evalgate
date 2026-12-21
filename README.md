# EvalGate

> **Config-driven LLM & RAG evaluation harness with retrieval metrics, groundedness checks, CI regression gates, and a zero-dependency interactive leaderboard.**

[![CI](https://github.com/Santhosh-07-rog/evalgate/actions/workflows/ci.yml/badge.svg)](https://github.com/Santhosh-07-rog/evalgate/actions/workflows/ci.yml)
[![Nightly Eval](https://github.com/Santhosh-07-rog/evalgate/actions/workflows/nightly-eval.yml/badge.svg)](https://github.com/Santhosh-07-rog/evalgate/actions/workflows/nightly-eval.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Everyone builds a demo RAG chatbot. **EvalGate** solves the harder engineering problem that actually determines whether an LLM system can ship to production: **measuring retrieval quality, groundedness, citation integrity, abstention behavior, latency, and cost on every commit — and automatically blocking regressions in CI.**

---

## Architecture

```mermaid
flowchart LR
    D["Golden Dataset (corpus/ + cases.jsonl)"] --> C["Chunkers (fixed / recursive / heading)"]
    C --> R["Retrievers (BM25 / TF-IDF / Hybrid RRF)"]
    R --> P["LLM Provider (Mock / Ollama / OpenAI-compat)"]
    P --> M["Metrics (Recall@k, MRR, NDCG, Groundedness, Citations, Assertions)"]
    M --> S["Run Store (history/*.json + index.json)"]
    S --> G["CI Regression Gate (floors + max deltas + latency/cost)"]
    S --> H["Standalone HTML Leaderboard (SVG trends + case explorer)"]
    S --> MD["PR Markdown Diff Report"]
```

## Key Features

- **Reproducible by default (\$0 CI):** Runs deterministically offline with zero paid API keys required using a transparent extractive mock provider — plus built-in **regression modes** (`grounded`, `naive`, `hallucinating`) to prove your gate catches drops.
- **Plug-and-play real LLM providers:** Built-in stdlib HTTP clients (timeouts, retries, exponential backoff, zero SDK bloat) for **Ollama** and any **OpenAI-compatible API** (OpenAI, Gemini, Groq, OpenRouter, vLLM).
- **Real RAG metrics & uncertainty:**
  - *Retrieval (doc-level deduped ranks):* `Recall@k`, `Precision@k`, `MRR`, `NDCG@k`
  - *Generation:* `groundedness` (sentence-level lexical support), `citation_accuracy` (valid retrieved doc + expected source coverage), `answer_relevance` (token F1), `abstention_accuracy`, deterministic assertions (`must_include`, `must_exclude`, regex, `must_abstain`)
  - *Statistics & Telemetry:* deterministic bootstrap 95% confidence intervals, `p50`/`p95` latency, token counts, and USD cost tracking
- **FDE-ready vertical suites:** Two drop-in domain datasets included out of the box:
  - `datasets/acme_support/` — Enterprise SaaS policy/support RAG (16 cases including security, SLA, billing, SCIM, retention, and unanswerable abstention checks)
  - `datasets/dev_docs/` — Developer API & SDK docs RAG (14 cases including OAuth, `HTTP 429` / `ERR_RATE_LIMIT`, HMAC webhook verification, pagination, and abstention checks)
- **CI Regression Gate:** Enforces absolute metric floors, maximum allowed drop vs. a baseline run, `p95` latency budget, and average per-case cost budget — exits non-zero to fail PRs automatically.
- **Standalone Interactive Leaderboard:** Generates a single offline/GitHub-Pages-ready HTML report (`docs/index.html`) with metric trend charts, clickable run leaderboard, and a searchable/filterable failure trace explorer.

---

## Quickstart

```bash
git clone https://github.com/Santhosh-07-rog/evalgate.git
cd evalgate
python -m pip install -e ".[dev]"

# 1. Run tests & linter
ruff check src tests
pytest

# 2. Run baseline (fixed chunking + BM25) and candidate (heading chunking + Hybrid RRF)
evalgate run --config configs/baseline_fixed_bm25.yaml
evalgate run --config configs/hybrid_heading.yaml
evalgate run --config configs/dev_docs_hybrid.yaml

# 3. List runs and inspect run IDs
evalgate list-runs

# 4. Compare & gate a candidate against baseline
evalgate compare --baseline <BASE_RUN_ID> --candidate <CAND_RUN_ID>
evalgate gate --baseline <BASE_RUN_ID> --candidate <CAND_RUN_ID> --policy configs/regression_gate.yaml

# 5. Build interactive HTML leaderboard (open docs/index.html in any browser)
evalgate report --history-dir history --out docs/index.html
```

---

## Configuration Schema

Every evaluation is a plain YAML file (validated with Pydantic v2):

```yaml
name: hybrid-heading-acme
dataset_path: datasets/acme_support
chunker:
  kind: heading        # fixed | recursive | heading
  chunk_size: 120
  overlap: 20
retriever:
  kind: hybrid         # bm25 | tfidf | hybrid
  top_k: 3
  rrf_k: 60
  bm25_weight: 0.55
  tfidf_weight: 0.45
provider:
  kind: mock           # mock | ollama | openai_compat
  model: mock-grounded-v1
  mock_mode: grounded  # grounded | naive | hallucinating
abstention_threshold: 0.45
```

To run against a live API (OpenAI, Gemini, Groq, or vLLM), copy [`configs/openai_compat_example.yaml`](configs/openai_compat_example.yaml), export the API key referenced by `api_key_env`, and run `evalgate run --config ...`.

---

## Design Trade-offs

| Decision | Why |
| --- | --- |
| Only 2 runtime deps (`pydantic`, `PyYAML`) | Fast CI installs, predictable packaging, no heavy ML runtime required to verify regressions. |
| Pure-Python BM25 + TF-IDF cosine + RRF | Zero-cost deterministic retrieval baseline; easy to swap in dense vector embeddings behind the `Retriever` protocol. |
| Scale-invariant `evidence_coverage` for abstention | Raw RRF scores (~0.016) and BM25 scores (~4.0) live on different scales; normalized query coverage keeps abstention thresholds portable across retrievers. |
| Immutable JSON run snapshots + `index.json` | Git-friendly, auditable benchmark history that powers PR diffs and a zero-backend GitHub Pages leaderboard. |

---

## Roadmap

- [x] Core chunking, BM25 / TF-IDF / Hybrid RRF retrieval, and provider protocols (`mock`, `ollama`, `openai_compat`)
- [x] Doc-level retrieval metrics, groundedness, citation verification, abstention, bootstrap CIs, and cost/latency telemetry
- [x] CLI (`run`, `compare`, `gate`, `report`, `list-runs`), PR Markdown diffs, and standalone HTML leaderboard
- [x] GitHub Actions CI gate + scheduled nightly benchmark workflow
- [ ] Dense embedding retriever adapter + cross-encoder reranker hook
- [ ] LLM-as-a-Judge evaluator with human-label calibration (Cohen's kappa)
- [ ] FastAPI server & interactive prompt A/B diff view
- [ ] OpenTelemetry trace export & Docker Compose stack

## License

MIT — see [LICENSE](LICENSE).
