"""
Reporter — generates the self-contained HTML report and per-file CSV exports.
All chart images are embedded as base64 data URIs.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .utils import human_bytes, elapsed_str, slugify


# ── CSS ───────────────────────────────────────────────────────────────────────

_CSS = """
:root {
  --bg:       #f5f5f4;
  --surface:  #ffffff;
  --border:   #e7e5e4;
  --border2:  #d6d3d1;
  --text:     #1c1917;
  --text2:    #44403c;
  --muted:    #78716c;
  --accent:   #1d4ed8;
  --accent-bg:#eff6ff;
  --green:    #15803d;
  --green-bg: #f0fdf4;
  --amber:    #b45309;
  --amber-bg: #fffbeb;
  --red:      #b91c1c;
  --red-bg:   #fef2f2;
  --radius:   4px;
  --radius-lg:8px;
  --mono: 'JetBrains Mono','Fira Code','Menlo','Consolas',monospace;
}

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

body {
  font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif;
  background: var(--bg);
  color: var(--text);
  font-size: 14px;
  line-height: 1.6;
  -webkit-font-smoothing: antialiased;
}

a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }

/* ── Layout ── */
.layout { display: flex; min-height: 100vh; }

.sidebar {
  width: 248px;
  min-width: 248px;
  background: var(--surface);
  border-right: 1px solid var(--border);
  position: sticky;
  top: 0;
  height: 100vh;
  overflow-y: auto;
  flex-shrink: 0;
}

.content-col {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
}

.main {
  flex: 1;
  padding: 40px 52px;
  max-width: 1320px;
  width: 100%;
}

/* ── Sidebar ── */
.sidebar-header {
  padding: 20px 18px 18px;
  border-bottom: 1px solid var(--border);
}

.sidebar-header .brand {
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--text);
}

.sidebar-header .sub {
  font-size: 11.5px;
  color: var(--muted);
  margin-top: 2px;
}

.nav-group-label {
  padding: 16px 18px 6px;
  font-size: 10.5px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
}

.nav-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 7px 18px;
  font-size: 13px;
  color: var(--text2);
  border-left: 2px solid transparent;
  transition: background 0.12s, color 0.12s;
  cursor: pointer;
  text-decoration: none;
}

.nav-item:hover {
  background: var(--bg);
  color: var(--text);
  text-decoration: none;
}

.nav-item.active {
  border-left-color: var(--accent);
  background: var(--accent-bg);
  color: var(--accent);
  font-weight: 500;
}

.nav-count {
  font-size: 11px;
  color: var(--muted);
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1px 7px;
  font-variant-numeric: tabular-nums;
}

/* ── Page header ── */
.page-header {
  margin-bottom: 36px;
  padding-bottom: 28px;
  border-bottom: 1px solid var(--border);
}

.page-header h1 {
  font-size: 22px;
  font-weight: 600;
  color: var(--text);
  margin-bottom: 6px;
  letter-spacing: -0.02em;
}

.page-meta {
  font-size: 12.5px;
  color: var(--muted);
  display: flex;
  gap: 16px;
  flex-wrap: wrap;
}

.page-meta span::before {
  content: '';
}

.page-meta .sep { color: var(--border2); }

/* ── Section ── */
.section {
  margin-bottom: 52px;
  scroll-margin-top: 24px;
}

.section-header {
  display: flex;
  align-items: baseline;
  gap: 10px;
  margin-bottom: 20px;
}

.section-title {
  font-size: 16px;
  font-weight: 600;
  color: var(--text);
  letter-spacing: -0.01em;
}

.section-tag {
  font-size: 10.5px;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 3px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.tag-tabular { background: #e0e7ff; color: #3730a3; }
.tag-video   { background: #fce7f3; color: #9d174d; }
.tag-audio   { background: #dcfce7; color: #166534; }
.tag-image   { background: #fef9c3; color: #854d0e; }

.divider {
  border: none;
  border-top: 1px solid var(--border);
  margin: 44px 0;
}

/* ── Stat cards ── */
.cards {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
  gap: 12px;
  margin-bottom: 24px;
}

.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 18px 20px;
}

.card-val {
  font-size: 24px;
  font-weight: 600;
  color: var(--text);
  line-height: 1.2;
  letter-spacing: -0.02em;
  font-variant-numeric: tabular-nums;
}

.card-val.ok     { color: var(--green); }
.card-val.warn   { color: var(--amber); }
.card-val.danger { color: var(--red);   }

.card-label {
  font-size: 11.5px;
  color: var(--muted);
  margin-top: 6px;
  font-weight: 500;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

/* ── Charts ── */
.charts-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(480px, 1fr));
  gap: 16px;
}

.chart-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 20px;
  overflow: hidden;
}

.chart-card img {
  width: 100%;
  height: auto;
  display: block;
}

.chart-label {
  font-size: 11px;
  font-weight: 600;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.06em;
  margin-bottom: 12px;
}

.chart-full { grid-column: 1 / -1; }

/* ── Tables ── */
.table-wrap {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  overflow: hidden;
}

.table-scroll { overflow-x: auto; }

table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}

thead th {
  background: var(--bg);
  color: var(--muted);
  text-align: left;
  padding: 9px 14px;
  font-weight: 600;
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}

tbody td {
  padding: 9px 14px;
  border-bottom: 1px solid var(--border);
  vertical-align: middle;
  color: var(--text2);
}

tbody tr:last-child td { border-bottom: none; }
tbody tr:hover td { background: var(--bg); }

.mono {
  font-family: var(--mono);
  font-size: 11.5px;
  color: var(--text2);
}

/* ── Inline badges ── */
.badge {
  display: inline-block;
  font-size: 11px;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 3px;
  letter-spacing: 0.02em;
}

.badge-num  { background: #e0e7ff; color: #3730a3; }
.badge-cat  { background: #fce7f3; color: #9d174d; }
.badge-dt   { background: #dcfce7; color: #166534; }
.badge-bool { background: #fef9c3; color: #854d0e; }

/* ── Inline status colors ── */
.val-ok     { color: var(--green); font-weight: 600; }
.val-warn   { color: var(--amber); font-weight: 600; }
.val-danger { color: var(--red);   font-weight: 600; }

/* ── Alert strips ── */
.alert {
  border-radius: var(--radius);
  padding: 10px 14px;
  margin: 12px 0;
  font-size: 13px;
  border-left: 3px solid;
  display: flex;
  align-items: flex-start;
  gap: 8px;
}

.alert-icon {
  font-size: 12px;
  font-weight: 700;
  padding-top: 1px;
  flex-shrink: 0;
}

.alert-warn  {
  background: var(--amber-bg);
  border-left-color: var(--amber);
  color: #451a03;
}

.alert-ok    {
  background: var(--green-bg);
  border-left-color: var(--green);
  color: #052e16;
}

.alert-info  {
  background: var(--accent-bg);
  border-left-color: var(--accent);
  color: #1e3a8a;
}

/* ── Collapsible blocks ── */
details { margin-bottom: 14px; }

summary {
  display: flex;
  align-items: center;
  gap: 6px;
  cursor: pointer;
  font-size: 13px;
  font-weight: 500;
  color: var(--text2);
  padding: 8px 0;
  user-select: none;
  list-style: none;
}

summary::before {
  content: '';
  width: 14px;
  height: 14px;
  background: var(--muted);
  -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath d='M9 18l6-6-6-6'/%3E%3C/svg%3E") no-repeat center / contain;
  mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.5'%3E%3Cpath d='M9 18l6-6-6-6'/%3E%3C/svg%3E") no-repeat center / contain;
  transition: transform 0.15s;
  flex-shrink: 0;
}

details[open] > summary::before { transform: rotate(90deg); }
summary:hover { color: var(--text); }
summary::-webkit-details-marker { display: none; }

details > *:not(summary) { margin-top: 10px; }

/* ── Footer ── */
footer {
  border-top: 1px solid var(--border);
  padding: 16px 52px;
  font-size: 11.5px;
  color: var(--muted);
  display: flex;
  justify-content: space-between;
  align-items: center;
  background: var(--surface);
}

/* ── Responsive ── */
@media (max-width: 900px) {
  .sidebar { display: none; }
  .main { padding: 24px 20px; }
  .charts-grid { grid-template-columns: 1fr; }
}
"""

# ── JS ────────────────────────────────────────────────────────────────────────

_JS = """
(function () {
  // Smooth scroll
  document.querySelectorAll('.nav-item[href^="#"]').forEach(a => {
    a.addEventListener('click', e => {
      const t = document.querySelector(a.getAttribute('href'));
      if (t) { e.preventDefault(); t.scrollIntoView({ behavior: 'smooth' }); }
    });
  });

  // Active section tracking
  const sections = Array.from(document.querySelectorAll('.section[id]'));
  const navItems = document.querySelectorAll('.nav-item[href^="#"]');
  if (!sections.length) return;

  const io = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        const id = entry.target.id;
        navItems.forEach(a => {
          a.classList.toggle('active', a.getAttribute('href') === '#' + id);
        });
      }
    });
  }, { rootMargin: '-15% 0px -80% 0px' });

  sections.forEach(s => io.observe(s));
})();
"""


# ── Builders ──────────────────────────────────────────────────────────────────

def _img(b64: Optional[str], label: str = "", full: bool = False) -> str:
    if not b64:
        return ""
    cls = "chart-card" + (" chart-full" if full else "")
    lbl = f'<div class="chart-label">{label}</div>' if label else ""
    return f'<div class="{cls}">{lbl}<img src="data:image/png;base64,{b64}" loading="lazy" alt="{label}"></div>'


def _card(val: str, label: str, state: str = "") -> str:
    cls = f"card-val {state}" if state else "card-val"
    return (
        f'<div class="card">'
        f'<div class="{cls}">{val}</div>'
        f'<div class="card-label">{label}</div>'
        f'</div>'
    )


def _badge(text: str, kind: str = "num") -> str:
    return f'<span class="badge badge-{kind}">{text}</span>'


def _alert(text: str, kind: str = "warn") -> str:
    icon = {"warn": "!", "ok": "✓", "info": "i"}.get(kind, "!")
    return (
        f'<div class="alert alert-{kind}">'
        f'<span class="alert-icon">{icon}</span>'
        f'<span>{text}</span>'
        f'</div>'
    )


# ── CSV exports ───────────────────────────────────────────────────────────────

def export_csvs(result: Dict[str, Any], file_dir: Path) -> None:
    a = result["analysis"]
    df: Optional[pd.DataFrame] = a.get("_df")
    if df is None:
        return

    if a.get("numeric_stats"):
        pd.DataFrame(a["numeric_stats"]).round(4).to_csv(file_dir / "summary_stats.csv")

    if a.get("missing"):
        rows = [{"column": k, "missing_count": v["count"], "missing_pct": v["pct"]}
                for k, v in a["missing"].items()]
        pd.DataFrame(rows).to_csv(file_dir / "missing_values.csv", index=False)

    if a.get("correlation"):
        pd.DataFrame(a["correlation"]).round(4).to_csv(file_dir / "correlation_matrix.csv")

    if a.get("categorical_stats"):
        vc_dir = file_dir / "value_counts"
        vc_dir.mkdir(exist_ok=True)
        for col, stats in a["categorical_stats"].items():
            rows = [{"value": k, "count": v}
                    for k, v in stats.get("top_values", {}).items()]
            if rows:
                pd.DataFrame(rows).to_csv(vc_dir / f"{slugify(col)}.csv", index=False)

    if a.get("media_category"):
        df.drop(columns=["_df"], errors="ignore").to_csv(file_dir / "metadata.csv", index=False)


def export_master_csv(results: List[Dict], media_results: List[Dict], output_dir: Path) -> None:
    rows = []
    for r in results:
        a = r["analysis"]
        rows.append({
            "type": "tabular",
            "filename": r["rel_name"],
            "rows": a.get("n_rows", ""),
            "cols": a.get("n_cols", ""),
            "size_mb": round(a.get("memory_bytes", 0) / 1024 ** 2, 3),
            "missing_pct": a.get("missing_overall_pct", ""),
            "duplicates_pct": a.get("duplicate_pct", ""),
            "numeric_cols": len(a.get("numeric_cols", [])),
            "categorical_cols": len(a.get("categorical_cols", [])),
        })
    for mr in media_results:
        a = mr["analysis"]
        agg = a.get("aggregate", {})
        rows.append({
            "type": a.get("media_category", "media"),
            "filename": f"[{len(mr['paths'])} files]",
            "rows": a.get("file_count", ""),
            "cols": "",
            "size_mb": agg.get("total_size_mb", ""),
            "missing_pct": "", "duplicates_pct": "",
            "numeric_cols": "", "categorical_cols": "",
        })
    pd.DataFrame(rows).to_csv(output_dir / "summary.csv", index=False)


# ── Section: Overview ─────────────────────────────────────────────────────────

def _section_overview(results: List[Dict], media_results: List[Dict],
                      folder: Path, elapsed: float) -> str:
    total = (len(results)
             + sum(r["analysis"].get("file_count", 0) for r in media_results))

    parts = [
        '<div class="section" id="overview">',
        '<div class="section-header"><span class="section-title">Overview</span></div>',
        '<div class="cards">',
        _card(str(total), "Files Analysed"),
        _card(str(len(results)), "Tabular Datasets"),
    ]

    for mr in media_results:
        cat = mr["analysis"].get("media_category", "media")
        parts.append(_card(str(mr["analysis"].get("file_count", 0)),
                           f"{cat.title()} Files"))

    parts.append(_card(elapsed_str(elapsed), "Run Time"))
    parts.append('</div>')   # .cards

    if results:
        parts.append('<div class="table-wrap"><div class="table-scroll"><table>')
        parts.append(
            '<thead><tr>'
            '<th>File</th><th>Rows</th><th>Columns</th>'
            '<th>Missing</th><th>Duplicates</th>'
            '<th>Numeric</th><th>Categorical</th>'
            '</tr></thead><tbody>'
        )
        for r in results:
            a = r["analysis"]
            mp = a.get("missing_overall_pct", 0)
            dp = a.get("duplicate_pct", 0)
            miss_cls = "val-danger" if mp > 20 else "val-warn" if mp > 5 else ""
            dup_cls  = "val-warn"   if dp > 5  else ""
            miss_td = f'<span class="{miss_cls}">{mp:.1f}%</span>' if miss_cls else f'{mp:.1f}%'
            dup_td  = f'<span class="{dup_cls}">{dp:.1f}%</span>'  if dup_cls  else f'{dp:.1f}%'
            parts.append(
                f'<tr>'
                f'<td><a href="#{slugify(r["stem"])}" class="mono">{r["rel_name"]}</a></td>'
                f'<td class="mono">{a.get("n_rows", 0):,}</td>'
                f'<td class="mono">{a.get("n_cols", 0):,}</td>'
                f'<td>{miss_td}</td>'
                f'<td>{dup_td}</td>'
                f'<td>{_badge(str(len(a.get("numeric_cols", []))))}</td>'
                f'<td>{_badge(str(len(a.get("categorical_cols", []))), "cat")}</td>'
                f'</tr>'
            )
        parts.append('</tbody></table></div></div>')

    parts.append('</div>')
    return "\n".join(parts)


# ── Section: Tabular ──────────────────────────────────────────────────────────

def _section_tabular(result: Dict) -> str:
    a   = result["analysis"]
    ch  = result["charts"]
    slug = slugify(result["stem"])
    rel  = result["rel_name"]

    num_cols  = a.get("numeric_cols", [])
    cat_cols  = a.get("categorical_cols", [])
    dt_cols   = a.get("datetime_cols", [])
    bool_cols = a.get("bool_cols", [])
    mp = a.get("missing_overall_pct", 0)
    dp = a.get("duplicate_pct", 0)

    parts = [
        f'<div class="section" id="{slug}">',
        f'<div class="section-header">'
        f'<span class="section-title">{rel}</span>'
        f'<span class="section-tag tag-tabular">Tabular</span>'
        f'</div>',
    ]

    # Alerts
    if a.get("was_sampled"):
        parts.append(_alert("File was sampled to 50,000 rows. Full data available in the original file.", "info"))
    if mp > 20:
        parts.append(_alert(f"High missing data rate: {mp:.1f}% of all cells are null.", "warn"))
    if dp > 5:
        parts.append(_alert(f"{dp:.1f}% of rows are exact duplicates ({a['duplicate_rows']:,} rows).", "warn"))
    if not a.get("missing") and not a.get("duplicate_rows"):
        parts.append(_alert("No missing values detected. No duplicate rows.", "ok"))

    # Stat cards
    parts.append('<div class="cards">')
    parts.append(_card(f'{a.get("n_rows", 0):,}',  "Rows"))
    parts.append(_card(f'{a.get("n_cols", 0):,}',  "Columns"))
    parts.append(_card(f'{mp:.1f}%', "Missing",
                       "warn" if mp > 5 else "ok"))
    parts.append(_card(f'{dp:.1f}%', "Duplicates",
                       "warn" if dp > 5 else "ok"))
    parts.append(_card(human_bytes(a.get("memory_bytes", 0)), "Memory"))
    parts.append(_card(f'{a.get("complete_rows", 0):,}', "Complete Rows"))
    parts.append('</div>')

    # Column type summary
    badge_row = []
    if num_cols:  badge_row.append(_badge(f"{len(num_cols)} numeric"))
    if cat_cols:  badge_row.append(_badge(f"{len(cat_cols)} categorical", "cat"))
    if dt_cols:   badge_row.append(_badge(f"{len(dt_cols)} datetime", "dt"))
    if bool_cols: badge_row.append(_badge(f"{len(bool_cols)} boolean", "bool"))
    if badge_row:
        parts.append(f'<div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:20px">{"".join(badge_row)}</div>')

    # Correlations
    top_corr = a.get("top_correlations", [])
    if top_corr:
        parts.append('<details open><summary>Top Feature Correlations</summary>')
        parts.append('<div class="table-wrap"><div class="table-scroll"><table>')
        parts.append('<thead><tr><th>Column A</th><th>Column B</th><th>|r|</th><th>Strength</th></tr></thead><tbody>')
        for c in top_corr:
            if c["abs_corr"] >= 0.7:
                strength = '<span class="val-danger">High</span>'
            elif c["abs_corr"] >= 0.4:
                strength = '<span class="val-warn">Moderate</span>'
            else:
                strength = '<span style="color:var(--muted)">Weak</span>'
            parts.append(
                f'<tr><td class="mono">{c["col_a"]}</td>'
                f'<td class="mono">{c["col_b"]}</td>'
                f'<td class="mono"><b>{c["abs_corr"]}</b></td>'
                f'<td>{strength}</td></tr>'
            )
        parts.append('</tbody></table></div></div></details>')

    # Outliers
    outliers = {k: v for k, v in a.get("outliers", {}).items() if v.get("count", 0) > 0}
    if outliers:
        parts.append('<details><summary>Outlier Summary  —  IQR method</summary>')
        parts.append('<div class="table-wrap"><div class="table-scroll"><table>')
        parts.append('<thead><tr><th>Column</th><th>Count</th><th>%</th><th>Lower Fence</th><th>Upper Fence</th></tr></thead><tbody>')
        for col, info in sorted(outliers.items(), key=lambda x: -x[1]["pct"]):
            cls = "val-danger" if info["pct"] > 10 else "val-warn"
            parts.append(
                f'<tr><td class="mono">{col}</td>'
                f'<td class="mono">{info["count"]:,}</td>'
                f'<td><span class="{cls}">{info["pct"]:.1f}%</span></td>'
                f'<td class="mono">{info["lower_fence"]}</td>'
                f'<td class="mono">{info["upper_fence"]}</td></tr>'
            )
        parts.append('</tbody></table></div></div></details>')

    # Descriptive stats
    if a.get("numeric_stats") and num_cols:
        parts.append('<details><summary>Descriptive Statistics</summary>')
        parts.append('<div class="table-wrap"><div class="table-scroll"><table>')
        stat_keys = ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
        parts.append(
            '<thead><tr><th>Stat</th>'
            + ''.join(f'<th>{c}</th>' for c in num_cols)
            + '</tr></thead><tbody>'
        )
        ns = a["numeric_stats"]
        for sk in stat_keys:
            cells = []
            for c in num_cols:
                val = ns.get(c, {}).get(sk, "")
                v_str = f'{val:.4g}' if isinstance(val, float) else str(val)
                cells.append(f'<td class="mono">{v_str}</td>')
            parts.append(f'<tr><td style="font-weight:600;color:var(--text2)">{sk}</td>{"".join(cells)}</tr>')
        parts.append('</tbody></table></div></div></details>')

    # Charts
    parts.append('<div class="charts-grid">')
    parts.append(_img(ch.get("dtype_overview"),    "Column types"))
    parts.append(_img(ch.get("missing_bar"),        "Missing values"))
    parts.append(_img(ch.get("correlation"),        "Correlation matrix", full=True))
    parts.append(_img(ch.get("top_correlations"),   "Top correlations"))
    for col, b64 in ch.get("distributions", {}).items():
        parts.append(_img(b64, f"Distribution — {col}"))
    for col, b64 in ch.get("boxplots", {}).items():
        parts.append(_img(b64, f"Box plot — {col}"))
    for col, b64 in ch.get("categoricals", {}).items():
        parts.append(_img(b64, f"Value counts — {col}"))
    parts.append('</div>')
    parts.append('</div>')
    return "\n".join(parts)


# ── Section: Media ────────────────────────────────────────────────────────────

def _section_media(mr: Dict) -> str:
    a        = mr["analysis"]
    ch       = mr["charts"]
    media_ch = mr.get("media_charts", {})
    cat      = a.get("media_category", "media")
    agg      = a.get("aggregate", {})
    slug     = f"media-{cat}"
    tag_cls  = f"tag-{cat}" if cat in ("video", "audio", "image") else "tag-tabular"

    parts = [
        f'<div class="section" id="{slug}">',
        f'<div class="section-header">'
        f'<span class="section-title">{cat.title()} Files</span>'
        f'<span class="section-tag {tag_cls}">{cat.title()}</span>'
        f'</div>',
        '<div class="cards">',
        _card(str(agg.get("total_files", "")), "Files"),
        _card(f'{agg.get("total_size_mb", 0):.1f} MB', "Total Size"),
    ]

    if cat == "video":
        if agg.get("avg_duration_s"):
            parts.append(_card(f'{float(agg["avg_duration_s"]):.1f}s', "Avg Duration"))
        if agg.get("avg_fps"):
            parts.append(_card(f'{float(agg["avg_fps"]):.2f}', "Avg FPS"))
        if agg.get("most_common_resolution"):
            parts.append(_card(agg["most_common_resolution"], "Common Resolution"))
        if agg.get("avg_bitrate_kbps"):
            parts.append(_card(f'{float(agg["avg_bitrate_kbps"]):.0f} kbps', "Avg Bitrate"))

    elif cat == "audio":
        if agg.get("avg_duration_s"):
            parts.append(_card(f'{float(agg["avg_duration_s"]):.1f}s', "Avg Duration"))
        if agg.get("most_common_sample_rate"):
            parts.append(_card(f'{int(agg["most_common_sample_rate"]):,} Hz', "Sample Rate"))
        if agg.get("most_common_channel_layout"):
            parts.append(_card(agg["most_common_channel_layout"], "Channel Layout"))
        if agg.get("avg_bitrate_kbps"):
            parts.append(_card(f'{float(agg["avg_bitrate_kbps"]):.0f} kbps', "Avg Bitrate"))

    elif cat == "image":
        if agg.get("avg_megapixels"):
            parts.append(_card(f'{float(agg["avg_megapixels"]):.1f} MP', "Avg Megapixels"))
        if agg.get("most_common_resolution"):
            parts.append(_card(agg["most_common_resolution"], "Common Resolution"))
        if agg.get("most_common_mode"):
            parts.append(_card(agg["most_common_mode"], "Color Mode"))

    parts.append('</div>')
    
    cs = a.get("class_stats")
    if cs:
        if cs["is_imbalanced"]:
            parts.append(_alert(
                f"Class imbalance detected: {cs['majority_class']} has {cs['imbalance_ratio']:.1f}× "
                f"more files than {cs['minority_class']} "
                f"({cs['majority_count']:,} vs {cs['minority_count']:,}).",
                "warn"
            ))
        else:
            parts.append(_alert(
                f"{cs['n_classes']} classes, {cs['total_files']:,} total files. "
                f"Distribution is balanced (imbalance ratio: {cs['imbalance_ratio']:.1f}×).",
                "ok"
            ))

    # Metadata table
    df: Optional[pd.DataFrame] = a.get("_df")
    if df is not None and not df.empty:
        disp = df.drop(columns=["_df"], errors="ignore").head(20)
        more = len(df) - 20
        parts.append('<details open><summary>File Metadata</summary>')
        parts.append('<div class="table-wrap"><div class="table-scroll"><table>')
        parts.append('<thead><tr>' + ''.join(f'<th>{c}</th>' for c in disp.columns) + '</tr></thead><tbody>')
        for _, row in disp.iterrows():
            cells = [f'<td class="mono">{v:.3f}</td>' if isinstance(v, float)
                     else f'<td class="mono">{v}</td>' for v in row]
            parts.append('<tr>' + ''.join(cells) + '</tr>')
        if more > 0:
            parts.append(f'<tr><td colspan="{len(disp.columns)}" '
                         f'style="text-align:center;color:var(--muted);padding:12px">'
                         f'{more} more rows — see metadata.csv</td></tr>')
        parts.append('</tbody></table></div></div></details>')

    # Charts
    chart_labels = {
        "class_distribution": "Class label distribution",
        "duration": "Duration distribution",
        "fps": "Frame rate (FPS)",
        "resolution_scatter": "Resolution map",
        "aspect_ratio": "Aspect ratios",
        "bitrate": "Bitrate distribution",
        "codec": "Codec breakdown",
        "file_size": "File size distribution",
        "sample_rate": "Sample rate (Hz)",
        "channel_layout": "Channel layout",
        "megapixels": "Megapixel distribution",
        "color_mode": "Color mode",
        "missing_bar": "Missing metadata",
    }

    _SKIP = {"dtype_overview", "correlation", "top_correlations",
            "distributions", "boxplots", "categoricals"}
    combined = {**media_ch,
                **{k: v for k, v in ch.items() if k not in _SKIP}}

    visible = {k: v for k, v in combined.items() if v}
    dist_charts = ch.get("distributions", {})
    cat_charts  = ch.get("categoricals", {})

    if visible or dist_charts or cat_charts:
        parts.append('<div class="charts-grid">')
        for k, b64 in visible.items():
            parts.append(_img(b64, chart_labels.get(k, k.replace("_", " ").title())))
        for col, b64 in ch.get("distributions", {}).items():
            parts.append(_img(b64, f"Distribution — {col}"))
        for col, b64 in ch.get("boxplots", {}).items():
            parts.append(_img(b64, f"Box plot — {col}"))
        for col, b64 in ch.get("categoricals", {}).items():
            parts.append(_img(b64, f"Value counts — {col}"))
        parts.append('</div>')

    parts.append('</div>')
    return "\n".join(parts)


# ── Full report assembly ──────────────────────────────────────────────────────

def generate_report(
    results: List[Dict],
    media_results: List[Dict],
    output_dir: Path,
    folder: Path,
    start_time: float,
) -> Path:
    elapsed = time.time() - start_time
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Export CSVs
    for r in results:
        d = output_dir / slugify(r["stem"])
        d.mkdir(exist_ok=True)
        export_csvs(r, d)

    for mr in media_results:
        cat = mr["analysis"].get("media_category", "media")
        d = output_dir / f"media_{cat}"
        d.mkdir(exist_ok=True)
        df: Optional[pd.DataFrame] = mr["analysis"].get("_df")
        if df is not None:
            df.drop(columns=["_df"], errors="ignore").to_csv(d / "metadata.csv", index=False)

    export_master_csv(results, media_results, output_dir)

    # Sidebar
    nav = ['<a class="nav-item active" href="#overview">Overview</a>']

    if results:
        nav.append('<div class="nav-group-label">Tabular</div>')
        for r in results:
            label = r["stem"][:24] + ("…" if len(r["stem"]) > 24 else "")
            count = f'{r["analysis"].get("n_rows", "?"):,}'
            nav.append(
                f'<a class="nav-item" href="#{slugify(r["stem"])}">'
                f'{label}'
                f'<span class="nav-count">{count}</span>'
                f'</a>'
            )

    for mr in media_results:
        cat = mr["analysis"].get("media_category", "media")
        nav.append(f'<div class="nav-group-label">{cat.title()}</div>')
        nav.append(
            f'<a class="nav-item" href="#media-{cat}">'
            f'{cat.title()} Files'
            f'<span class="nav-count">{mr["analysis"].get("file_count", "?")}</span>'
            f'</a>'
        )

    # Body
    sections = [_section_overview(results, media_results, folder, elapsed)]
    for r in results:
        sections.append(_section_tabular(r))
    for mr in media_results:
        sections.append(_section_media(mr))

    body = "\n<hr class='divider'>\n".join(sections)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>EDA Wizard — {folder.name}</title>
  <style>{_CSS}</style>
</head>
<body>
<div class="layout">
  <nav class="sidebar">
    <div class="sidebar-header">
      <div class="brand">⬡ EDA-Wizard</div>
      <div class="sub">Exploratory Data Analysis</div>
    </div>
    {"".join(nav)}
  </nav>
  <div class="content-col">
    <main class="main">
      <div class="page-header">
        <h1>EDA Report</h1>
        <div class="page-meta">
          <span>{folder}</span>
          <span class="sep">·</span>
          <span>{now}</span>
          <span class="sep">·</span>
          <span>{elapsed_str(elapsed)}</span>
        </div>
      </div>
      {body}
    </main>
    <footer>
      <span>EDA Wizard v0.1.0</span>
      <span>Generated {now}</span>
    </footer>
  </div>
</div>
<script>{_JS}</script>
</body>
</html>"""

    path = output_dir / "report.html"
    path.write_text(html, encoding="utf-8")
    return path