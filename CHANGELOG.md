# Changelog

All notable changes to **EvalGate** are documented here. Commit history follows Conventional Commits.

## [1.0.0] - 2026-12-27

First stable release of **EvalGate**, a zero-cost-default LLM & RAG evaluation harness with CI regression gates, judge calibration, FastAPI service, OTel-compatible tracing, and a live GitHub Pages leaderboard.

### Added
- **Core Evaluation Engine:** Pydantic v2 schemas, deterministic corpus/JSONL loader, 3 chunking strategies (`fixed`, `recursive`, `heading` with breadcrumbs), and pure-Python retrievers (`bm25`, `tfidf`, `dense`, `hybrid` RRF with `mmr_lambda` diversity reranking).
- **Pluggable Providers & Embeddings (stdlib HTTP, zero SDK bloat):**
  - LLM providers: deterministic `mock` (`grounded`, `naive`, `hallucinating`), `ollama`, and `openai_compat` (OpenAI, Gemini, Groq, vLLM) with timeouts and exponential backoff retries.
  - Embedding providers: offline signed feature-hash word + char 3–5-gram embedder (`char_ngram`), `ollama` (`/api/embed`), and `openai_compat` (`/embeddings`).
  - Second-stage reranker protocol + `lexical_overlap` cross-scorer (`Reranker`).
- **Metrics & Statistics:** Doc-level deduplicated `Recall@k`, `Precision@k`, `MRR`, `NDCG@k`; generation `groundedness`, `citation_accuracy`, `answer_relevance`, `abstention_accuracy`, deterministic assertions (`must_include`, `must_exclude`, regex, `must_abstain`); bootstrap 95% CIs; `p50`/`p95` latency and token USD cost tracking.
- **LLM-as-a-Judge & Calibration (`evalgate calibrate`):** `RuleBaselineJudge` (enforcing `min_groundedness=0.70`), fenced-JSON-tolerant `LLMJudge`, Cohen's kappa ($\kappa$) with Landis & Koch bands, confusion matrix, precision/recall/F1, and a balanced 12-case standalone benchmark (`datasets/acme_support/judge_suite.jsonl`).
- **CLI Suite:** `evalgate run`, `compare`, `gate`, `calibrate`, `report`, `init`, `serve`, and `list-runs`.
- **FDE Scaffolding & Observability:** `evalgate init --name <suite>` generating a portable starter dataset, YAML config, and gate policy; hierarchical OTel-compatible JSONL trace span export (`--traces-out`).
- **REST API & Container Packaging:** Optional `.[api]` FastAPI service (`/health`, `/`, `/api/runs`, `/api/runs/{run_id}`, `/api/compare`, `/api/gate`, `/api/configs`) with path-traversal guards, multi-stage non-root `Dockerfile`, and `docker-compose.yml`.
- **Interactive Leaderboard & CI/CD:** Standalone HTML/SVG leaderboard (`docs/index.html`) with dataset-filtered trends, side-by-side A/B run diff viewer, and searchable case explorer; GitHub Actions `ci.yml` (lint, pytest, gate, trace artifacts, fork-safe PR regression comment bot) and `nightly-eval.yml` scheduled cloud cron (6 consecutive green daily runs prior to `v1.0.0`).
- **Golden Datasets & Config Templates:** `datasets/acme_support` (16 cases + 10-case label fixture + 12-case balanced judge suite), `datasets/dev_docs` (14 cases), and YAML templates for OpenAI, OpenAI embeddings, Gemini, Groq, and Ollama.

### Fixed & Measured Improvements
- Fixed possessive `'s` / lone-alpha tokenizer noise and prevented heading breadcrumb lines from stealing extractive prose slots; paired with greedy marginal-coverage sentence selection, `hybrid-heading-acme` rose from **`15/16 (93.8%)` → `16/16 (100.0%)`** (`answer_relevance 0.6080 → 0.6773`).
- Adding 3-way Hybrid RRF (`BM25 + TF-IDF + char_ngram dense`), `mmr_lambda=0.85`, `coverage_mode: idf`, and `lexical_overlap` reranking boosted `dev_docs` `precision@k` from **`0.8333` → `0.9048`** (`+0.0715`) while trading `-0.0208` same-doc precision on `acme_support` for cross-section diversity (`16/16` maintained).
- Tightened `RuleBaselineJudge` with `min_groundedness=0.70` after tests caught a `grounded=0.50` hallucination passing as `4/5`.
- Fixed `evalgate init` scaffolded configs to emit portable `../datasets/<slug>` paths so runs work from any working directory.
- Measured balanced 12-case calibration for `RuleBaselineJudge`: **`83.3%` agreement, `κ = 0.6667` (`substantial`), `TP=6, FN=0, FP=2, TN=4`** (surfacing `j-08` and `j-12` citation-less false positives).
