"""Generate a standalone, dependency-free HTML dashboard (review.html) from real outputs."""

from __future__ import annotations

import json
import os
from typing import Dict, List


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>VizExperts Visual Inspection — Review Dashboard</title>
<style>
  :root {
    --bg: #0f172a;
    --surface: #1e293b;
    --surface-2: #273449;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --green: #22c55e;
    --green-bg: rgba(34, 197, 94, 0.14);
    --red: #ef4444;
    --red-bg: rgba(239, 68, 68, 0.15);
    --gray: #94a3b8;
    --gray-bg: rgba(148, 163, 184, 0.14);
    --amber: #f59e0b;
    --amber-bg: rgba(245, 158, 11, 0.16);
    --blue: #38bdf8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  header {
    padding: 20px 28px;
    border-bottom: 1px solid var(--border);
    background: #0b1220;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
  }
  header h1 { margin: 0; font-size: 1.35rem; font-weight: 650; }
  header p { margin: 4px 0 0; color: var(--muted); font-size: 0.9rem; }
  .pill-row { display: flex; flex-wrap: wrap; gap: 8px; }
  .pill {
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--surface);
  }
  .pill.present { color: var(--green); background: var(--green-bg); border-color: rgba(34,197,94,0.35); }
  .pill.absent { color: var(--red); background: var(--red-bg); border-color: rgba(239,68,68,0.35); }
  .pill.unver { color: var(--gray); background: var(--gray-bg); border-color: rgba(148,163,184,0.35); }
  .pill.uncert { color: var(--amber); background: var(--amber-bg); border-color: rgba(245,158,11,0.45); }

  nav.tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    padding: 14px 28px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 20;
  }
  .tab-btn {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 8px 14px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 0.86rem;
    font-weight: 600;
    transition: border-color 0.15s, background 0.15s;
  }
  .tab-btn:hover { border-color: var(--blue); }
  .tab-btn.active { background: var(--blue); color: #082f49; border-color: var(--blue); }

  main { padding: 24px 28px 60px; max-width: 1700px; margin: 0 auto; }
  .case-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-bottom: 28px;
    overflow: hidden;
  }
  .case-head {
    padding: 16px 20px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    background: var(--surface-2);
  }
  .case-title { font-size: 1.1rem; font-weight: 650; }
  .case-meta { font-size: 0.82rem; color: var(--muted); margin-top: 3px; }
  .image-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    padding: 16px 20px;
    border-bottom: 1px solid var(--border);
  }
  @media (max-width: 1200px) {
    .image-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  @media (max-width: 640px) {
    .image-grid { grid-template-columns: 1fr; }
  }
  .img-panel {
    background: #0b1220;
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  .img-panel figcaption {
    padding: 7px 10px;
    font-size: 0.79rem;
    font-weight: 600;
    color: var(--muted);
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
  }
  .img-panel img {
    width: 100%;
    height: 260px;
    object-fit: contain;
    background: #050811;
    cursor: zoom-in;
    display: block;
  }
  .toolbar {
    padding: 12px 20px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    border-bottom: 1px solid var(--border);
  }
  .filter-group { display: flex; flex-wrap: wrap; gap: 6px; }
  .f-btn {
    background: var(--bg);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 0.78rem;
    font-weight: 600;
    cursor: pointer;
  }
  .f-btn.active { color: var(--text); border-color: var(--blue); background: rgba(56,189,248,0.14); }
  .search-input {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 0.82rem;
    min-width: 220px;
  }

  .table-wrap { overflow-x: auto; max-height: 480px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
  th, td { padding: 9px 12px; text-align: left; border-bottom: 1px solid var(--border); vertical-align: top; }
  th {
    background: #162033;
    color: var(--muted);
    font-weight: 600;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    position: sticky;
    top: 0;
    z-index: 5;
  }
  tr.row-absent { background: rgba(239, 68, 68, 0.06); }
  tr.row-uncertain { background: rgba(245, 158, 11, 0.07); }
  .badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 5px;
    font-size: 0.75rem;
    font-weight: 700;
  }
  .badge.PRESENT { color: var(--green); background: var(--green-bg); }
  .badge.ABSENT { color: var(--red); background: var(--red-bg); }
  .badge.UNVERIFIABLE { color: var(--gray); background: var(--gray-bg); }
  .badge.UNCERTAIN { color: var(--amber); background: var(--amber-bg); margin-left: 6px; border: 1px solid rgba(245,158,11,0.4); }
  .score-wrap { display: flex; align-items: center; gap: 8px; min-width: 120px; }
  .score-bar { flex: 1; height: 7px; background: #0b1220; border-radius: 99px; overflow: hidden; border: 1px solid var(--border); }
  .score-fill { height: 100%; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 0.78rem; color: var(--muted); }

  #lightbox {
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(2, 6, 23, 0.92);
    z-index: 100;
    padding: 24px;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 10px;
  }
  #lightbox.open { display: flex; }
  #lightbox img { max-width: 96vw; max-height: 86vh; object-fit: contain; border: 1px solid var(--border); border-radius: 8px; }
  #lightbox-caption { color: var(--text); font-size: 0.92rem; font-weight: 600; }
  #lightbox-close {
    position: absolute; top: 16px; right: 24px;
    background: var(--surface); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 12px; cursor: pointer; font-weight: 700;
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>CAD-to-Real Visual Component Inspection — Review Dashboard</h1>
    <p>Side-by-side verification of original CAD, real photographs, annotated overlays, and per-component confidence scores. Click any image to zoom.</p>
  </div>
  <div class="pill-row" id="global-summary"></div>
</header>

<nav class="tabs" id="case-tabs"></nav>
<main id="dashboard-root"></main>

<div id="lightbox" onclick="if (event.target === this) closeLightbox()">
  <button id="lightbox-close" onclick="closeLightbox()">Close (Esc)</button>
  <img id="lightbox-img" src="" alt="">
  <div id="lightbox-caption"></div>
</div>

<script>
const CASES = __CASES_JSON__;

function classifyUncertain(comp, mode) {
  if (comp.status === "UNVERIFIABLE" && comp.visible_pixels > 0) {
    return "Grazing silhouette on cluttered background";
  }
  if (comp.status === "UNVERIFIABLE") return "";
  if (mode === "cad_to_real") {
    if (comp.score >= 0.46 && comp.score <= 0.66) {
      return "Near CAD threshold (0.56)";
    }
  } else if (mode === "reference_based") {
    const m = comp.metrics || {};
    if (m.rot_deg && m.rot_deg !== 0) {
      return `Displaced / rotated (${m.rot_deg} deg)`;
    }
    if (comp.score >= 0.60 && comp.score <= 0.85) {
      return "Borderline similarity";
    }
  }
  return "";
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function openLightbox(src, caption) {
  document.getElementById("lightbox-img").src = src;
  document.getElementById("lightbox-caption").textContent = caption;
  document.getElementById("lightbox").classList.add("open");
}

function closeLightbox() {
  document.getElementById("lightbox").classList.remove("open");
}

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeLightbox();
});

let activeTab = "ALL";
const caseState = CASES.map(() => ({ filter: "VERIFIABLE_OR_UNCERTAIN", query: "" }));

function renderGlobalSummary() {
  let p = 0, a = 0, u = 0, unc = 0;
  CASES.forEach((c) => {
    p += c.summary.present;
    a += c.summary.absent;
    u += c.summary.unverifiable;
    c.components.forEach((comp) => {
      if (classifyUncertain(comp, c.inspection_mode)) unc += 1;
    });
  });
  document.getElementById("global-summary").innerHTML = `
    <span class="pill">Cases: ${CASES.length}</span>
    <span class="pill present">Total Present: ${p}</span>
    <span class="pill absent">Total Absent: ${a}</span>
    <span class="pill unver">Total Unverifiable: ${u}</span>
    <span class="pill uncert">Uncertain / Review: ${unc}</span>
  `;
}

function renderTabs() {
  const nav = document.getElementById("case-tabs");
  const btns = [
    `<button class="tab-btn ${activeTab === "ALL" ? "active" : ""}" onclick="setTab('ALL')">All Cases (${CASES.length})</button>`
  ];
  CASES.forEach((c, idx) => {
    const absTag = c.summary.absent > 0 ? ` · ${c.summary.absent} Absent` : "";
    btns.push(
      `<button class="tab-btn ${activeTab === idx ? "active" : ""}" onclick="setTab(${idx})">${escapeHtml(c.label)}${absTag}</button>`
    );
  });
  nav.innerHTML = btns.join("");
}

function setTab(val) {
  activeTab = val;
  renderTabs();
  renderCases();
}

function setFilter(idx, filterName) {
  caseState[idx].filter = filterName;
  renderCases();
}

function setQuery(idx, q) {
  caseState[idx].query = q.toLowerCase();
  renderTableRows(idx);
}

function formatMetrics(comp) {
  const m = comp.metrics || {};
  return Object.entries(m)
    .map(([k, v]) => `${k}=${v}`)
    .join(", ");
}

function getFilteredComponents(c, state) {
  return c.components.filter((comp) => {
    const unc = classifyUncertain(comp, c.inspection_mode);
    if (state.filter === "ABSENT" && comp.status !== "ABSENT") return false;
    if (state.filter === "PRESENT" && comp.status !== "PRESENT") return false;
    if (state.filter === "UNVERIFIABLE" && comp.status !== "UNVERIFIABLE") return false;
    if (state.filter === "UNCERTAIN" && !unc) return false;
    if (state.filter === "VERIFIABLE_OR_UNCERTAIN" && comp.status === "UNVERIFIABLE" && !unc) return false;
    if (state.query && !comp.name.toLowerCase().includes(state.query) && !String(comp.stencil_value).includes(state.query)) {
      return false;
    }
    return true;
  });
}

function renderTableRows(idx) {
  const c = CASES[idx];
  const state = caseState[idx];
  const tbody = document.getElementById(`tbody-${idx}`);
  if (!tbody) return;
  const rows = getFilteredComponents(c, state);
  if (rows.length === 0) {
    tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--muted);padding:20px;">No components match the current filter.</td></tr>`;
    return;
  }
  tbody.innerHTML = rows.map((comp) => {
    const uncNote = classifyUncertain(comp, c.inspection_mode);
    const rowCls = comp.status === "ABSENT" ? "row-absent" : (uncNote ? "row-uncertain" : "");
    const barColor = comp.status === "PRESENT" ? "var(--green)" : (comp.status === "ABSENT" ? "var(--red)" : "var(--gray)");
    const pct = Math.max(0, Math.min(100, Math.round(comp.score * 100)));
    return `
      <tr class="${rowCls}">
        <td class="mono">${comp.stencil_value}</td>
        <td><strong>${escapeHtml(comp.name)}</strong></td>
        <td>
          <span class="badge ${comp.status}">${comp.status}</span>
          ${uncNote ? `<span class="badge UNCERTAIN" title="${escapeHtml(uncNote)}">REVIEW: ${escapeHtml(uncNote)}</span>` : ""}
        </td>
        <td>
          <div class="score-wrap">
            <span class="mono" style="color:var(--text);min-width:46px;">${comp.score.toFixed(4)}</span>
            <div class="score-bar"><div class="score-fill" style="width:${pct}%;background:${barColor};"></div></div>
          </div>
        </td>
        <td class="mono">${comp.visible_pixels.toLocaleString()}</td>
        <td class="mono">${escapeHtml(formatMetrics(comp))}</td>
        <td style="font-size:0.8rem;color:var(--muted);">${escapeHtml(comp.decision_reason)}</td>
      </tr>
    `;
  }).join("");
}

function renderCases() {
  const root = document.getElementById("dashboard-root");
  const indices = activeTab === "ALL" ? CASES.map((_, i) => i) : [activeTab];
  root.innerHTML = indices.map((idx) => {
    const c = CASES[idx];
    const st = caseState[idx];
    const uncCount = c.components.filter((comp) => classifyUncertain(comp, c.inspection_mode)).length;
    const reg = c.registration || {};
    const regStr = reg.mode
      ? `${reg.mode} (tx=${reg.tx_px ?? 0}, ty=${reg.ty_px ?? 0}${reg.median_edge_dist_after_px !== undefined ? `, med_edge_dist=${reg.median_edge_dist_after_px}px` : ""})`
      : "N/A";
    const filterBtn = (key, label) =>
      `<button class="f-btn ${st.filter === key ? "active" : ""}" onclick="setFilter(${idx}, '${key}')">${label}</button>`;

    return `
      <section class="case-card">
        <div class="case-head">
          <div>
            <div class="case-title">${escapeHtml(c.label)}</div>
            <div class="case-meta">Mode: <strong>${escapeHtml(c.inspection_mode)}</strong> &nbsp;|&nbsp; Registration: ${escapeHtml(regStr)}</div>
          </div>
          <div class="pill-row">
            <span class="pill present">Present: ${c.summary.present}</span>
            <span class="pill absent">Absent: ${c.summary.absent}</span>
            <span class="pill unver">Unverifiable: ${c.summary.unverifiable}</span>
            <span class="pill uncert">Uncertain / Review: ${uncCount}</span>
          </div>
        </div>

        <div class="image-grid">
          <figure class="img-panel">
            <figcaption><span>1. Original CAD</span><span>${escapeHtml(c.images.orig_cad)}</span></figcaption>
            <img src="${escapeHtml(c.images.orig_cad)}" alt="Original CAD" onclick="openLightbox('${escapeHtml(c.images.orig_cad)}', '${escapeHtml(c.label)} — Original CAD')">
          </figure>
          <figure class="img-panel">
            <figcaption><span>2. Original Real Photo</span><span>${escapeHtml(c.images.orig_real)}</span></figcaption>
            <img src="${escapeHtml(c.images.orig_real)}" alt="Original Real" onclick="openLightbox('${escapeHtml(c.images.orig_real)}', '${escapeHtml(c.label)} — Original Real Photo')">
          </figure>
          <figure class="img-panel">
            <figcaption><span>3. Annotated CAD</span><span>Green=P / Red=A / Gray=U</span></figcaption>
            <img src="${escapeHtml(c.images.ann_cad)}" alt="Annotated CAD" onclick="openLightbox('${escapeHtml(c.images.ann_cad)}', '${escapeHtml(c.label)} — Annotated CAD')">
          </figure>
          <figure class="img-panel">
            <figcaption><span>4. Annotated Real Photo</span><span>Overlay + Scores</span></figcaption>
            <img src="${escapeHtml(c.images.ann_real)}" alt="Annotated Real" onclick="openLightbox('${escapeHtml(c.images.ann_real)}', '${escapeHtml(c.label)} — Annotated Real Photo')">
          </figure>
        </div>

        <div class="toolbar">
          <div class="filter-group">
            ${filterBtn("VERIFIABLE_OR_UNCERTAIN", "Inspected + Review")}
            ${filterBtn("ALL", `All (${c.components.length})`)}
            ${filterBtn("ABSENT", `Absent (${c.summary.absent})`)}
            ${filterBtn("UNCERTAIN", `Uncertain / Review (${uncCount})`)}
            ${filterBtn("PRESENT", `Present (${c.summary.present})`)}
            ${filterBtn("UNVERIFIABLE", `Unverifiable (${c.summary.unverifiable})`)}
          </div>
          <input class="search-input" type="search" placeholder="Filter by component name or ID..." value="${escapeHtml(st.query)}" oninput="setQuery(${idx}, this.value)">
        </div>

        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Component Name</th>
                <th>Status / Review</th>
                <th>Confidence</th>
                <th>Visible Px</th>
                <th>Metrics</th>
                <th>Decision Reason</th>
              </tr>
            </thead>
            <tbody id="tbody-${idx}"></tbody>
          </table>
        </div>
      </section>
    `;
  }).join("");

  indices.forEach((idx) => renderTableRows(idx));
}

renderGlobalSummary();
renderTabs();
renderCases();
</script>
</body>
</html>
"""


def build_review_dashboard(
    dataset_root: str = "AI_sample_CAD",
    output_dir: str = "outputs",
    out_html: str = "review.html",
) -> str:
    """Populate review.html with actual generated results from outputs/summary.json."""
    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "r", encoding="utf-8") as f:
        summary_rows = json.load(f)

    cases: List[Dict] = []
    for row in summary_rows:
        cfg_label = row["configuration"]
        img_name = row["image"]
        img_stem = f"{cfg_label}_{os.path.splitext(img_name)[0]}"
        res_json_path = os.path.join(output_dir, cfg_label, f"{img_stem}_results.json")
        with open(res_json_path, "r", encoding="utf-8") as f:
            res_payload = json.load(f)

        cfg_sub = "" if cfg_label == "config1" else cfg_label
        orig_cad = os.path.join(dataset_root, cfg_sub, "FG_00.png") if cfg_sub else os.path.join(dataset_root, "FG_00.png")
        orig_real = os.path.join(dataset_root, cfg_sub, img_name) if cfg_sub else os.path.join(dataset_root, img_name)
        ann_cad = os.path.join(output_dir, cfg_label, f"{img_stem}_annotated_cad.png")
        ann_real = os.path.join(output_dir, cfg_label, f"{img_stem}_annotated_real.png")

        res_payload["label"] = f"{cfg_label} / {img_name}"
        res_payload["images"] = {
            "orig_cad": orig_cad.replace("\\", "/"),
            "orig_real": orig_real.replace("\\", "/"),
            "ann_cad": ann_cad.replace("\\", "/"),
            "ann_real": ann_real.replace("\\", "/"),
        }
        cases.append(res_payload)

    html = _HTML_TEMPLATE.replace("__CASES_JSON__", json.dumps(cases))
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    return out_html
