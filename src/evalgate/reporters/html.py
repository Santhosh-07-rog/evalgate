"""Zero-dependency standalone interactive HTML leaderboard generator."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from evalgate.schemas import EvalRun


def _safe_json_for_script(payload: object) -> str:
    """Serialize JSON safely for embedding inside an inline `<script>` block."""
    raw = json.dumps(payload, separators=(",", ":"))
    return raw.replace("</", "<\\/")


def render_html_leaderboard(runs: list[EvalRun], title: str = "EvalGate Leaderboard") -> str:
    """Build a self-contained static HTML leaderboard with SVG trend chart & case explorer."""
    ordered = sorted(runs, key=lambda r: r.timestamp_utc)
    payload = [
        {
            "run_id": r.run_id,
            "timestamp_utc": r.timestamp_utc,
            "name": r.config.name,
            "description": r.config.description,
            "dataset": r.dataset_name,
            "chunker": r.config.chunker.kind,
            "retriever": r.config.retriever.kind,
            "top_k": r.config.retriever.top_k,
            "provider": r.config.provider.kind,
            "model": r.config.provider.model,
            "git_sha": r.git_sha or "local",
            "doc_count": r.corpus_doc_count,
            "chunk_count": r.chunk_count,
            "summary": r.summary.model_dump(),
            "cases": [c.model_dump() for c in r.cases],
        }
        for r in ordered
    ]
    data_json = _safe_json_for_script(payload)
    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    safe_title = (
        title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{safe_title}</title>
<style>
  :root {{
    --bg: #0b0f17;
    --panel: #111827;
    --panel-alt: #161f33;
    --border: #24304a;
    --text: #e6edf7;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-soft: rgba(56, 189, 248, 0.14);
    --green: #34d399;
    --green-soft: rgba(52, 211, 153, 0.14);
    --red: #f87171;
    --red-soft: rgba(248, 113, 113, 0.14);
    --amber: #fbbf24;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at top right, #13223b 0%, var(--bg) 42%);
    color: var(--text);
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 28px 20px 64px; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 16px; padding-bottom: 20px; border-bottom: 1px solid var(--border);
  }}
  h1 {{ margin: 0; font-size: 1.75rem; letter-spacing: -0.02em; }}
  .subtitle {{ margin: 6px 0 0; color: var(--muted); font-size: 0.95rem; }}
  .badge {{
    display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px;
    border-radius: 999px; font-size: 0.78rem; font-weight: 600;
    background: var(--accent-soft); color: var(--accent); border: 1px solid rgba(56,189,248,.3);
  }}
  .badge.ok {{ background: var(--green-soft); color: var(--green); border-color: rgba(52,211,153,.35); }}
  .badge.bad {{ background: var(--red-soft); color: var(--red); border-color: rgba(248,113,113,.35); }}
  .kpis {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px; margin: 22px 0;
  }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
  }}
  .kpi-label {{ color: var(--muted); font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi-value {{ font-size: 1.45rem; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }}
  .kpi-sub {{ color: var(--muted); font-size: 0.78rem; margin-top: 2px; }}
  .section {{ margin-top: 26px; }}
  .section-head {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 12px;
  }}
  h2 {{ margin: 0; font-size: 1.12rem; }}
  select, input[type="search"], button {{
    background: var(--panel-alt); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 11px; font-size: 0.85rem;
  }}
  button {{ cursor: pointer; }}
  button.active {{ background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }}
  .chart-box {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
  }}
  svg.trend {{ width: 100%; height: 220px; display: block; }}
  .table-wrap {{
    overflow-x: auto; background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  tbody tr {{ cursor: pointer; transition: background 0.12s; }}
  tbody tr:hover {{ background: var(--panel-alt); }}
  tbody tr.selected {{ background: rgba(56, 189, 248, 0.1); }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.8rem; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  .case-list {{ display: grid; gap: 10px; }}
  details.case {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px;
  }}
  details.case[open] {{ border-color: #36507d; }}
  summary.case-head {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px; cursor: pointer; list-style: none;
  }}
  summary.case-head::-webkit-details-marker {{ display: none; }}
  .case-q {{ flex: 1 1 260px; font-weight: 500; }}
  .case-body {{
    margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border); font-size: 0.86rem;
    display: grid; gap: 10px;
  }}
  .meta-row {{ display: flex; flex-wrap: wrap; gap: 8px; color: var(--muted); font-size: 0.8rem; }}
  .pill {{
    background: var(--panel-alt); border: 1px solid var(--border); border-radius: 6px;
    padding: 2px 8px; font-size: 0.75rem; font-family: ui-monospace, monospace;
  }}
  .answer-box {{
    background: #0d1424; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
    white-space: pre-wrap;
  }}
  .fail-list {{ color: var(--red); margin: 0; padding-left: 18px; }}
  .empty {{ color: var(--muted); padding: 24px; text-align: center; }}
  footer {{ margin-top: 36px; color: var(--muted); font-size: 0.78rem; text-align: center; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>{safe_title}</h1>
      <p class="subtitle">Reproducible RAG &amp; LLM evaluation history · Retrieval, groundedness, citations, latency &amp; cost</p>
    </div>
    <div id="header-meta"></div>
  </header>

  <section class="kpis" id="kpi-grid"></section>

  <section class="section">
    <div class="section-head">
      <h2>Metric Trend Across Runs</h2>
      <div class="controls">
        <label for="metric-select" style="color:var(--muted);font-size:0.82rem;">Metric:</label>
        <select id="metric-select">
          <option value="pass_rate">Pass Rate</option>
          <option value="recall_at_k">Recall@k</option>
          <option value="mrr">MRR</option>
          <option value="ndcg_at_k">NDCG@k</option>
          <option value="groundedness">Groundedness</option>
          <option value="citation_accuracy">Citation Accuracy</option>
          <option value="answer_relevance">Answer Relevance</option>
          <option value="abstention_accuracy">Abstention Accuracy</option>
        </select>
      </div>
    </div>
    <div class="chart-box">
      <svg id="trend-chart" class="trend" viewBox="0 0 900 220" preserveAspectRatio="xMidYMid meet"></svg>
    </div>
  </section>

  <section class="section">
    <div class="section-head">
      <h2>Run Leaderboard <span style="color:var(--muted);font-weight:400;font-size:0.85rem;">(click any row to inspect cases)</span></h2>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Run</th><th>Dataset</th><th>Chunker / Retriever</th><th>Model</th>
            <th>Pass Rate</th><th>Recall@k</th><th>MRR</th><th>Grounded</th>
            <th>Citations</th><th>p95 (ms)</th><th>Avg Cost</th><th>SHA</th>
          </tr>
        </thead>
        <tbody id="runs-tbody"></tbody>
      </table>
    </div>
  </section>

  <section class="section">
    <div class="section-head">
      <h2 id="case-heading">Case Explorer</h2>
      <div class="controls">
        <button data-filter="all" class="active">All</button>
        <button data-filter="failed">Failed</button>
        <button data-filter="passed">Passed</button>
        <select id="cat-filter"><option value="all">All categories</option></select>
        <input type="search" id="search-box" placeholder="Search questions or IDs..." />
      </div>
    </div>
    <div id="case-list" class="case-list"></div>
  </section>

  <footer>Generated by EvalGate · {generated_at} · Zero external dependencies</footer>
</div>
<script>
const RUNS = {data_json};
let selectedIdx = RUNS.length - 1;
let statusFilter = "all";

function el(tag, attrs, children) {{
  const node = document.createElement(tag);
  if (attrs) {{
    for (const [k, v] of Object.entries(attrs)) {{
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = v;
      else node.setAttribute(k, v);
    }}
  }}
  if (children) {{
    for (const child of children) {{
      if (typeof child === "string") node.appendChild(document.createTextNode(child));
      else if (child) node.appendChild(child);
    }}
  }}
  return node;
}}

function fmtPct(v) {{ return (v * 100).toFixed(1) + "%"; }}
function fmtNum(v) {{ return typeof v === "number" ? v.toFixed(3) : "—"; }}

function metricOf(run, key) {{
  if (key === "pass_rate") return run.summary.pass_rate;
  return (run.summary.mean_metrics && run.summary.mean_metrics[key]) ?? 0;
}}

function renderHeaderAndKpis() {{
  const headerMeta = document.getElementById("header-meta");
  const grid = document.getElementById("kpi-grid");
  headerMeta.innerHTML = "";
  grid.innerHTML = "";
  if (!RUNS.length) {{
    grid.appendChild(el("div", {{ class: "card empty", text: "No evaluation runs found yet." }}));
    return;
  }}
  const run = RUNS[selectedIdx];
  const m = run.summary.mean_metrics || {{}};
  headerMeta.appendChild(el("span", {{ class: "badge", text: RUNS.length + " run(s) indexed" }}));

  const cards = [
    ["Pass Rate", fmtPct(run.summary.pass_rate), run.summary.passed_cases + "/" + run.summary.total_cases + " cases"],
    ["Recall@k", fmtNum(m.recall_at_k), "top-" + run.top_k + " unique docs"],
    ["MRR", fmtNum(m.mrr), "first relevant rank"],
    ["Groundedness", fmtNum(m.groundedness), "claim support ratio"],
    ["Citations", fmtNum(m.citation_accuracy), "valid & expected"],
    ["p95 Latency", run.summary.latency_p95_ms.toFixed(2) + " ms", "avg " + run.summary.latency_mean_ms.toFixed(2) + " ms"],
    ["Avg Cost", "$" + run.summary.avg_cost_usd.toFixed(5), "total $" + run.summary.total_cost_usd.toFixed(5)]
  ];
  for (const [label, val, sub] of cards) {{
    grid.appendChild(el("div", {{ class: "card" }}, [
      el("div", {{ class: "kpi-label", text: label }}),
      el("div", {{ class: "kpi-value", text: val }}),
      el("div", {{ class: "kpi-sub", text: sub }}),
    ]));
  }}
}}

function renderTrend() {{
  const svg = document.getElementById("trend-chart");
  svg.innerHTML = "";
  const ns = "http://www.w3.org/2000/svg";
  const add = (tag, attrs, text) => {{
    const n = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs || {{}})) n.setAttribute(k, String(v));
    if (text !== undefined) n.textContent = text;
    svg.appendChild(n);
    return n;
  }};
  if (!RUNS.length) return;
  const key = document.getElementById("metric-select").value;
  const padL = 48, padR = 26, padT = 20, padB = 34;
  const w = 900 - padL - padR, h = 220 - padT - padB;
  for (let i = 0; i <= 4; i++) {{
    const y = padT + (h * i) / 4;
    add("line", {{ x1: padL, y1: y, x2: padL + w, y2: y, stroke: "#24304a", "stroke-dasharray": "4 4" }});
    add("text", {{ x: padL - 8, y: y + 4, fill: "#94a3b8", "font-size": 11, "text-anchor": "end" }}, (1 - i * 0.25).toFixed(2));
  }}
  const pts = RUNS.map((r, i) => {{
    const x = RUNS.length === 1 ? padL + w / 2 : padL + (w * i) / (RUNS.length - 1);
    const val = Math.max(0, Math.min(1, metricOf(r, key)));
    const y = padT + h * (1 - val);
    return {{ x, y, val, run: r, idx: i }};
  }});
  if (pts.length > 1) {{
    add("polyline", {{
      fill: "none", stroke: "#38bdf8", "stroke-width": 2.5,
      points: pts.map(p => p.x.toFixed(1) + "," + p.y.toFixed(1)).join(" ")
    }});
  }}
  pts.forEach(p => {{
    const c = add("circle", {{
      cx: p.x, cy: p.y, r: p.idx === selectedIdx ? 6.5 : 4.5,
      fill: p.idx === selectedIdx ? "#34d399" : "#38bdf8", stroke: "#0b0f17", "stroke-width": 2,
      style: "cursor:pointer"
    }});
    c.addEventListener("click", () => selectRun(p.idx));
    const lbl = p.run.name.length > 16 ? p.run.name.slice(0, 15) + "…" : p.run.name;
    add("text", {{ x: p.x, y: padT + h + 20, fill: "#94a3b8", "font-size": 10.5, "text-anchor": "middle" }}, lbl);
    add("text", {{ x: p.x, y: p.y - 10, fill: "#e6edf7", "font-size": 10.5, "text-anchor": "middle" }}, p.val.toFixed(3));
  }});
}}

function renderTable() {{
  const tbody = document.getElementById("runs-tbody");
  tbody.innerHTML = "";
  for (let i = RUNS.length - 1; i >= 0; i--) {{
    const r = RUNS[i];
    const m = r.summary.mean_metrics || {{}};
    const tr = el("tr", {{ class: i === selectedIdx ? "selected" : "" }}, [
      el("td", {{ text: r.name }}),
      el("td", {{ class: "mono", text: r.dataset }}),
      el("td", {{ class: "mono", text: r.chunker + " / " + r.retriever }}),
      el("td", {{ class: "mono", text: r.model }}),
      el("td", {{ text: fmtPct(r.summary.pass_rate) }}),
      el("td", {{ text: fmtNum(m.recall_at_k) }}),
      el("td", {{ text: fmtNum(m.mrr) }}),
      el("td", {{ text: fmtNum(m.groundedness) }}),
      el("td", {{ text: fmtNum(m.citation_accuracy) }}),
      el("td", {{ text: r.summary.latency_p95_ms.toFixed(2) }}),
      el("td", {{ text: "$" + r.summary.avg_cost_usd.toFixed(5) }}),
      el("td", {{ class: "mono", text: r.git_sha }}),
    ]);
    tr.addEventListener("click", () => selectRun(i));
    tbody.appendChild(tr);
  }}
}}

function populateCategories() {{
  const sel = document.getElementById("cat-filter");
  const prev = sel.value;
  sel.innerHTML = "";
  sel.appendChild(el("option", {{ value: "all", text: "All categories" }}));
  if (!RUNS.length) return;
  const cats = [...new Set(RUNS[selectedIdx].cases.map(c => c.category))].sort();
  for (const c of cats) sel.appendChild(el("option", {{ value: c, text: c }}));
  if (cats.includes(prev)) sel.value = prev;
}}

function renderCases() {{
  const container = document.getElementById("case-list");
  const heading = document.getElementById("case-heading");
  container.innerHTML = "";
  if (!RUNS.length) return;
  const run = RUNS[selectedIdx];
  heading.textContent = "Case Explorer — " + run.name + " (" + run.dataset + ")";
  const cat = document.getElementById("cat-filter").value;
  const q = document.getElementById("search-box").value.trim().toLowerCase();
  const filtered = run.cases.filter(c => {{
    if (statusFilter === "failed" && c.passed) return false;
    if (statusFilter === "passed" && !c.passed) return false;
    if (cat !== "all" && c.category !== cat) return false;
    if (q && !(c.case_id.toLowerCase().includes(q) || c.question.toLowerCase().includes(q) || c.answer.toLowerCase().includes(q))) return false;
    return true;
  }});
  if (!filtered.length) {{
    container.appendChild(el("div", {{ class: "card empty", text: "No cases match the current filters." }}));
    return;
  }}
  for (const c of filtered) {{
    const retrievedIds = c.retrieved.map(r => r.chunk.doc_id + " (" + r.score.toFixed(2) + ")").join(", ") || "none";
    const bodyChildren = [
      el("div", {{ class: "meta-row" }}, [
        el("span", {{ class: "pill", text: "expected: " + (c.expected_doc_ids.join(", ") || "abstain") }}),
        el("span", {{ class: "pill", text: "retrieved: " + retrievedIds }}),
        el("span", {{ class: "pill", text: "cited: " + (c.cited_doc_ids.join(", ") || "none") }}),
        el("span", {{ class: "pill", text: "recall: " + fmtNum(c.metrics.recall_at_k) }}),
        el("span", {{ class: "pill", text: "grounded: " + fmtNum(c.metrics.groundedness) }}),
        el("span", {{ class: "pill", text: "citations: " + fmtNum(c.metrics.citation_accuracy) }}),
        el("span", {{ class: "pill", text: c.latency_ms.toFixed(2) + " ms" }}),
      ]),
      el("div", {{ class: "answer-box", text: c.answer }}),
    ];
    if (c.assertion_failures && c.assertion_failures.length) {{
      const ul = el("ul", {{ class: "fail-list" }});
      for (const f of c.assertion_failures) ul.appendChild(el("li", {{ text: f }}));
      bodyChildren.push(ul);
    }}
    const details = el("details", {{ class: "case" }}, [
      el("summary", {{ class: "case-head" }}, [
        el("span", {{ class: "badge " + (c.passed ? "ok" : "bad"), text: c.passed ? "PASS" : "FAIL" }}),
        el("span", {{ class: "mono", style: "color:var(--muted)", text: c.case_id }}),
        el("span", {{ class: "pill", text: c.category }}),
        el("span", {{ class: "case-q", text: c.question }}),
      ]),
      el("div", {{ class: "case-body" }}, bodyChildren),
    ]);
    container.appendChild(details);
  }}
}}

function selectRun(idx) {{
  selectedIdx = idx;
  renderHeaderAndKpis();
  renderTrend();
  renderTable();
  populateCategories();
  renderCases();
}}

document.getElementById("metric-select").addEventListener("change", renderTrend);
document.getElementById("cat-filter").addEventListener("change", renderCases);
document.getElementById("search-box").addEventListener("input", renderCases);
document.querySelectorAll("button[data-filter]").forEach(btn => {{
  btn.addEventListener("click", () => {{
    statusFilter = btn.getAttribute("data-filter");
    document.querySelectorAll("button[data-filter]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderCases();
  }});
}});

if (RUNS.length) selectRun(selectedIdx);
else renderHeaderAndKpis();
</script>
</body>
</html>
"""
