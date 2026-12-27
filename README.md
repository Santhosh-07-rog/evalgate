# EvalGate

> **Config-driven LLM & RAG evaluation harness with retrieval metrics, groundedness checks, CI regression gates, and a zero-dependency interactive leaderboard.**

[![Release](https://img.shields.io/github/v/release/Santhosh-07-rog/evalgate?color=34d399)](https://github.com/Santhosh-07-rog/evalgate/releases/tag/v1.0.0)
[![CI](https://github.com/Santhosh-07-rog/evalgate/actions/workflows/ci.yml/badge.svg)](https://github.com/Santhosh-07-rog/evalgate/actions/workflows/ci.yml)
[![Nightly Eval](https://github.com/Santhosh-07-rog/evalgate/actions/workflows/nightly-eval.yml/badge.svg)](https://github.com/Santhosh-07-rog/evalgate/actions/workflows/nightly-eval.yml)
[![Live Leaderboard](https://img.shields.io/badge/leaderboard-GitHub%20Pages-0ea5e9.svg)](https://santhosh-07-rog.github.io/evalgate/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **Live Leaderboard:** https://santhosh-07-rog.github.io/evalgate/ (updated daily via GitHub Actions)

Everyone builds a demo RAG chatbot. **EvalGate** solves the harder engineering problem that actually determines whether an LLM system can ship to production: **measuring retrieval quality, groundedness, citation integrity, abstention behavior, latency, and cost on every commit — and automatically blocking regressions in CI.**

---

## Architecture

```mermaid
flowchart LR
    D["Golden Dataset (corpus/ + cases.jsonl)"] --> C["Chunkers (fixed / recursive / heading)"]
    C --> R["3-Way Hybrid Retrieval (BM25 + TF-IDF + Dense Embeddings, RRF + MMR)"]
    R --> RR["Optional Reranker (lexical_overlap / custom hook)"]
    RR --> P["LLM Provider (Mock / Ollama / OpenAI-compat)"]
    P --> M["Metrics (Recall@k, MRR, NDCG, Groundedness, Citations, Assertions)"]
    M --> S["Run Store (history/*.json + index.json)"]
    S --> G["CI Regression Gate (floors + max deltas + latency/cost)"]
    S --> J["Judge Calibration (Rule / LLM-as-a-Judge + Cohen's κ)"]
    S --> API["FastAPI REST Service + Docker"]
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
- **FDE Client Scaffolding (`evalgate init`):** Bootstraps a complete runnable domain dataset (`corpus/overview.md` + `cases.jsonl`), validated 3-way hybrid YAML config, and CI gate policy in one command — zero Python edits needed.
- **OTel-Compatible Trace Export (`--traces-out`):** Records hierarchical nanosecond-precision JSONL spans (`evalgate.run` → `evalgate.case` → `retrieve` / `rerank` / `generate` / `score`) with zero SDK bloat.
- **PR Regression Bot:** GitHub Actions updates a single `<!-- evalgate-pr-comment -->` comment on same-repo pull requests with the baseline-vs-candidate diff table and gate status (fork-safe guard).
- **CI Regression Gate:** Enforces absolute metric floors, maximum allowed drop vs. a baseline run, `p95` latency budget, and average per-case cost budget — exits non-zero to fail PRs automatically.
- **Pluggable Dense Embeddings & Reranker Hook:** Supports deterministic `$0` signed feature-hash word+char n-gram embeddings (`char_ngram`) for CI, plus stdlib HTTP clients for **Ollama** (`/api/embed`) and **OpenAI-compatible** (`/embeddings`) models — fused via **3-way RRF** (`BM25 + TF-IDF + Dense`) and an optional second-stage **reranker** (`lexical_overlap` or custom `Reranker` protocol).
- **LLM-as-a-Judge Calibration:** Built-in `evalgate calibrate` evaluates rule-based or live LLM judges (`ollama` / `openai_compat`) against human-labeled JSONL fixtures, reporting **Cohen's kappa ($\kappa$)**, confusion matrix, precision/recall/F1, and disagreement traces.
- **FastAPI Service & Docker Stack:** Optional `.[api]` extra exposes `/health`, `/api/runs`, `/api/runs/{run_id}`, `/api/compare`, `/api/gate`, `/api/configs`, and `/` live leaderboard with path-traversal guards and a multi-stage non-root `Dockerfile` + `docker-compose.yml`.
- **Standalone Interactive Leaderboard:** Generates a single offline/GitHub-Pages-ready HTML report (`docs/index.html`) with dataset-filtered metric trend charts, clickable run leaderboard, **side-by-side A/B run diff viewer** (delta ribbon + 2-column case comparison), and a searchable/filterable failure trace explorer.

---

## Quickstart

```bash
git clone https://github.com/Santhosh-07-rog/evalgate.git
cd evalgate
python -m pip install -e ".[dev]"

# 0. (Optional) Scaffold a brand-new client domain suite in one command
evalgate init --name acme_healthcare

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

# Export OTel-shaped JSONL latency spans for any run
evalgate run --config configs/hybrid_dense_rerank.yaml --traces-out tmp/traces.jsonl

# 5. Calibrate automated judge against a balanced 12-case suite (6 PASS / 6 FAIL)
evalgate calibrate --suite datasets/acme_support/judge_suite.jsonl --judge rule
# Or against a saved run + human labels:
evalgate calibrate --run <CAND_RUN_ID> --labels datasets/acme_support/judge_calibration.jsonl --judge rule

# 6. Build interactive HTML leaderboard (open docs/index.html in any browser)
evalgate report --history-dir history --out docs/index.html

# 7. Run the FastAPI REST API + live leaderboard (optional extra or Docker)
python -m pip install -e ".[api]"
evalgate serve --host 127.0.0.1 --port 8000
# or: docker compose up --build
```

---

## Measured Iteration Results

Switching extractive generation from naive overlap ranking (which allowed heading breadcrumbs to crowd out body prose) to **breadcrumb-filtered greedy marginal-coverage selection**:

| Config (`acme_support` & `dev_docs`) | Before | After | Answer Relevance |
| --- | :---: | :---: | :---: |
| `baseline-fixed-bm25` (`acme_support`) | 15/16 (93.8%) | 15/16 (93.8%) | `0.6501` → **`0.6640`** |
| `hybrid-heading-acme` (`acme_support`) | 15/16 (93.8%) | **16/16 (100.0%)** | `0.6080` → **`0.6773`** |
| `hybrid-heading-devdocs` (`dev_docs`) | 12/14 (85.7%) | 12/14 (85.7%) | `0.5651` → **`0.6218`** |

Remaining failures in `dev_docs` (`dev-06` paraphrase gap, `dev-12` low lexical overlap) reflect genuine lexical-baseline limits and motivate graduating to dense embeddings + live LLM generation.

Adding **3-way Hybrid RRF** (`BM25 + TF-IDF + char_ngram dense`), `mmr_lambda=0.85`, `coverage_mode: idf`, and the `lexical_overlap` second-stage reranker ([configs/hybrid_dense_rerank.yaml](configs/hybrid_dense_rerank.yaml), [configs/dev_docs_dense_rerank.yaml](configs/dev_docs_dense_rerank.yaml)):

| Dataset | 2-Way Hybrid `precision@k` | 3-Way Dense + Reranker `precision@k` | Pass Rate | p95 Latency |
| --- | :---: | :---: | :---: | :---: |
| `dev_docs` | `0.8333` | **`0.9048` (+0.0715)** | 12/14 (85.7%) | `2.50 ms` |
| `acme_support` | `0.7083` | `0.6875` (-0.0208, MMR diversity trade-off) | **16/16 (100.0%)** | `2.55 ms` |

To plug in neural embeddings (OpenAI, Gemini, Voyage, or vLLM), see [configs/openai_embeddings_example.yaml](configs/openai_embeddings_example.yaml). Ready-to-run cloud LLM templates are included at [configs/gemini_compat_example.yaml](configs/gemini_compat_example.yaml) and [configs/groq_compat_example.yaml](configs/groq_compat_example.yaml).

### Balanced Judge Calibration (`datasets/acme_support/judge_suite.jsonl`)

Running `evalgate calibrate --suite datasets/acme_support/judge_suite.jsonl --judge rule` against 12 balanced human-labeled examples (6 PASS / 6 FAIL covering hallucinations, wrong numbers, missing citations, fake doc IDs, missed abstentions, and false refusals):

- **Agreement:** `83.3%` (`10/12`) · **Cohen's Kappa (κ):** **`0.6667` (`substantial`)**
- **Confusion Matrix:** `TP = 6, FN = 0, FP = 2, TN = 4` · **Precision / Recall / F1:** `0.7500` / `1.0000` / `0.8571`
- **Actionable Insight:** Both false positives (`j-08-missing-cite-fail` and `j-12-fake-doc-cite-fail`) scored `grounded=1.00, citation=0.00, assertions=1.00` — motivating a citation-floor policy when strict provenance is required.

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

- [x] Core chunking, BM25 / TF-IDF / Hybrid RRF retrieval, MMR diversity, and provider protocols (`mock`, `ollama`, `openai_compat`)
- [x] Doc-level retrieval metrics, groundedness, citation verification, abstention, bootstrap CIs, and cost/latency telemetry
- [x] CLI (`run`, `compare`, `gate`, `calibrate`, `report`, `serve`, `list-runs`), PR Markdown diffs, and standalone HTML leaderboard
- [x] GitHub Actions CI gate + scheduled nightly benchmark workflow + GitHub Pages live leaderboard
- [x] LLM-as-a-Judge evaluator with human-label calibration (Cohen's kappa)
- [x] FastAPI REST service & multi-stage Docker Compose stack
- [x] Dense embedding adapters (`char_ngram`, `ollama`, `openai_compat`), 3-way Hybrid RRF, and second-stage reranker hook
- [x] Balanced 12-case judge calibration suite (`--suite`) & interactive side-by-side A/B diff view in leaderboard
- [x] `evalgate init` client-scaffolding CLI, OTel-compatible JSONL trace export (`--traces-out`), and PR auto-comment bot
- [x] Release `v1.0.0` — see [CHANGELOG.md](CHANGELOG.md)
- [ ] `v1.1.0`: Live neural LLM/embedding benchmark runs (`gemini` / `groq` / `ollama`) & citation-floor judge option

## License

MIT — see [LICENSE](LICENSE).
