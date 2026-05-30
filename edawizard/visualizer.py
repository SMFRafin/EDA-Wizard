"""
Visualizer — generates all EDA charts and returns them as base64-encoded PNG
strings so the HTML report is fully self-contained (no external file dependencies).
Also optionally saves PNG files to disk.
"""

from __future__ import annotations

import base64
import warnings
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")          
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Palette & style ───────────────────────────────────────────────────────────

PALETTE = [
    "#4f46e5", "#06b6d4", "#10b981", "#f59e0b",
    "#ef4444", "#8b5cf6", "#ec4899", "#14b8a6",
    "#f97316", "#6366f1",
]

sns.set_theme(style="whitegrid", palette=PALETTE)
plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#f9fafb",
    "axes.grid": True,
    "grid.alpha": 0.4,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_b64(fig: plt.Figure, save_dir: Optional[Path] = None, 
            filename: Optional[str] = None) -> str:
    """
    Convert matplotlib figure to base64 PNG and optionally save to disk.
    
    Args:
        fig: matplotlib Figure object
        save_dir: optional directory to save PNG file
        filename: optional filename (without extension) for saving
        
    Returns:
        base64-encoded PNG string
    """
    # Save to disk if directory provided
    exts =["png","pdf"]
    for ext in exts: 
        if save_dir and filename:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            filepath = save_dir / f"{filename}.{ext}"
            fig.savefig(filepath, format=ext, dpi=300, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
        
    # Always encode to base64 for HTML embedding
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return encoded


def _safe_series(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col].dropna()


# ── Individual chart generators ───────────────────────────────────────────────

def chart_missing_bar(analysis: Dict[str, Any], 
                      save_dir: Optional[Path] = None) -> Optional[str]:
    """Horizontal bar chart of missing-value percentages."""
    missing = analysis.get("missing", {})
    if not missing:
        return None

    cols = list(missing.keys())
    pcts = [missing[c]["pct"] for c in cols]
    counts = [missing[c]["count"] for c in cols]

    # Sort descending
    order = sorted(range(len(pcts)), key=lambda i: pcts[i], reverse=True)
    cols = [cols[i] for i in order]
    pcts = [pcts[i] for i in order]
    counts = [counts[i] for i in order]

    height = max(3.5, len(cols) * 0.4)
    fig, ax = plt.subplots(figsize=(8, height))

    bars = ax.barh(cols, pcts, color=PALETTE[3], alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Missing (%)")
    ax.set_title("Missing Values by Column")
    ax.set_xlim(0, max(pcts) * 1.25)

    for bar, pct, cnt in zip(bars, pcts, counts):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{pct:.1f}% ({cnt:,})", va="center", fontsize=8.5, color="#374151")

    fig.tight_layout()
    return _to_b64(fig, save_dir, "01_missing_bar")


def chart_correlation_heatmap(analysis: Dict[str, Any],
                              save_dir: Optional[Path] = None) -> Optional[str]:
    """Annotated correlation heatmap."""
    corr_dict = analysis.get("correlation")
    num_cols = analysis.get("numeric_cols", [])
    if not corr_dict or len(num_cols) < 2:
        return None

    corr_df = pd.DataFrame(corr_dict)

    # Cap at 20 cols for readability
    if len(corr_df) > 20:
        corr_df = corr_df.iloc[:20, :20]

    n = len(corr_df)
    size = max(5, min(12, n * 0.7))
    fig, ax = plt.subplots(figsize=(size, size * 0.85))

    mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)
    sns.heatmap(
        corr_df,
        mask=mask,
        annot=n <= 15,
        fmt=".2f",
        cmap="RdYlGn",
        center=0,
        vmin=-1, vmax=1,
        linewidths=0.5,
        square=True,
        ax=ax,
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
        annot_kws={"size": 8},
    )
    ax.set_title("Correlation Matrix")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    return _to_b64(fig, save_dir, "02_correlation_heatmap")


def chart_distributions(analysis: Dict[str, Any],
                       save_dir: Optional[Path] = None) -> Dict[str, str]:
    """Histogram + KDE per numeric column. Returns {col: base64}."""
    df: pd.DataFrame = analysis.get("_df")
    num_cols: List[str] = analysis.get("numeric_cols", [])
    if df is None or not num_cols:
        return {}

    charts: Dict[str, str] = {}
    for idx, col in enumerate(num_cols[:20]):          # cap at 20
        s = _safe_series(df, col)
        if len(s) < 2:
            continue
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        try:
            ax.hist(s, bins=min(40, max(10, int(len(s) ** 0.5))),
                    color=PALETTE[0], alpha=0.7, edgecolor="white", linewidth=0.4,
                    density=True, label="Histogram")
            s.plot.kde(ax=ax, color=PALETTE[1], linewidth=2, label="KDE")
            ax.set_xlabel(col)
            ax.set_ylabel("Density")
            ax.set_title(f"Distribution: {col}")

            # Overlay mean & median lines
            ax.axvline(s.mean(), color=PALETTE[3], linestyle="--", linewidth=1.2,
                       label=f"Mean {s.mean():.2f}")
            ax.axvline(s.median(), color=PALETTE[2], linestyle=":", linewidth=1.2,
                       label=f"Median {s.median():.2f}")
            ax.legend(fontsize=7.5, framealpha=0.7)
        except Exception:
            ax.set_title(f"Distribution: {col}\n(could not render KDE)")
        fig.tight_layout()
        safe_col = col.replace("/", "_").replace(" ", "_")[:20]
        charts[col] = _to_b64(fig, save_dir, f"03_dist_{idx:02d}_{safe_col}")
    return charts


def chart_boxplots(analysis: Dict[str, Any],
                  save_dir: Optional[Path] = None) -> Dict[str, str]:
    """Box plot per numeric column (highlights outliers). Returns {col: base64}."""
    df: pd.DataFrame = analysis.get("_df")
    num_cols: List[str] = analysis.get("numeric_cols", [])
    if df is None or not num_cols:
        return {}

    charts: Dict[str, str] = {}
    for idx, col in enumerate(num_cols[:20]):
        s = _safe_series(df, col)
        if len(s) < 2:
            continue
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.boxplot(s, vert=False, patch_artist=True,  # noqa: deprecated in mpl3.10+
                   boxprops=dict(facecolor=PALETTE[0], alpha=0.6),
                   medianprops=dict(color=PALETTE[2], linewidth=2),
                   flierprops=dict(marker=".", color=PALETTE[3], alpha=0.4, markersize=4),
                   whiskerprops=dict(color="#64748b"),
                   capprops=dict(color="#64748b"))
        ax.set_xlabel(col)
        ax.set_title(f"Box Plot: {col}")
        ax.set_yticks([])
        fig.tight_layout()
        safe_col = col.replace("/", "_").replace(" ", "_")[:20]
        charts[col] = _to_b64(fig, save_dir, f"04_box_{idx:02d}_{safe_col}")
    return charts


def chart_categorical_bars(analysis: Dict[str, Any],
                           save_dir: Optional[Path] = None) -> Dict[str, str]:
    """Top-value horizontal bar chart per categorical column. Returns {col: base64}."""
    df: pd.DataFrame = analysis.get("_df")
    cat_stats: Dict = analysis.get("categorical_stats", {})
    if df is None or not cat_stats:
        return {}

    charts: Dict[str, str] = {}
    for idx, (col, stats) in enumerate(list(cat_stats.items())[:15]):    # cap at 15 cols
        top = stats.get("top_values", {})
        if not top:
            continue

        # Skip very-high-cardinality columns (not useful to plot)
        if stats.get("is_high_cardinality") and stats["unique_count"] > 100:
            continue

        labels = [str(k) for k in top.keys()]
        values = list(top.values())
        # Truncate long labels
        labels = [lb[:30] + "…" if len(lb) > 30 else lb for lb in labels]

        height = max(3.5, len(labels) * 0.38)
        fig, ax = plt.subplots(figsize=(7, height))
        colors = [PALETTE[i % len(PALETTE)] for i in range(len(labels))]
        bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1],
                       alpha=0.85, edgecolor="white", linewidth=0.5)
        total = sum(values)
        for bar, val in zip(bars, values[::-1]):
            pct = val / total * 100 if total else 0
            ax.text(bar.get_width() + max(values) * 0.01,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:,} ({pct:.1f}%)", va="center", fontsize=8, color="#374151")
        ax.set_xlabel("Count")
        ax.set_title(f"Top Values: {col}")
        ax.set_xlim(0, max(values) * 1.3)
        fig.tight_layout()
        safe_col = col.replace("/", "_").replace(" ", "_")[:20]
        charts[col] = _to_b64(fig, save_dir, f"05_cat_{idx:02d}_{safe_col}")
    return charts


def chart_dtype_overview(analysis: Dict[str, Any],
                        save_dir: Optional[Path] = None) -> Optional[str]:
    """Donut chart showing column type breakdown."""
    counts = {
        "Numeric": len(analysis.get("numeric_cols", [])),
        "Categorical": len(analysis.get("categorical_cols", [])),
        "Datetime": len(analysis.get("datetime_cols", [])),
        "Boolean": len(analysis.get("bool_cols", [])),
    }
    counts = {k: v for k, v in counts.items() if v > 0}
    if not counts:
        return None

    fig, ax = plt.subplots(figsize=(5, 4))
    wedge_colors = [PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[3]][:len(counts)]
    wedges, texts, autotexts = ax.pie(
        list(counts.values()),
        labels=list(counts.keys()),
        autopct="%1.0f%%",
        colors=wedge_colors,
        startangle=140,
        wedgeprops=dict(width=0.55, edgecolor="white"),
        textprops={"fontsize": 10},
    )
    for at in autotexts:
        at.set_fontsize(9)
        at.set_color("white")
    ax.set_title("Column Type Breakdown")
    fig.tight_layout()
    return _to_b64(fig, save_dir, "00_dtype_overview")


def chart_top_correlations(analysis: Dict[str, Any],
                          save_dir: Optional[Path] = None) -> Optional[str]:
    """Horizontal bar chart for the top absolute correlations."""
    top_corr = analysis.get("top_correlations", [])
    if not top_corr:
        return None
    top_corr = top_corr[:10]

    labels = [f"{d['col_a']} ↔ {d['col_b']}" for d in top_corr]
    values = [d["abs_corr"] for d in top_corr]
    colors = [PALETTE[0] if v >= 0.7 else PALETTE[1] if v >= 0.4 else PALETTE[5] for v in values]

    fig, ax = plt.subplots(figsize=(8, max(3.5, len(labels) * 0.4)))
    bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1],
                   alpha=0.85, edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8.5, color="#374151")
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("|Pearson r|")
    ax.set_title("Top Feature Correlations (absolute)")
    ax.axvline(0.7, color=PALETTE[3], linestyle="--", linewidth=1, alpha=0.6, label="High (0.7)")
    ax.axvline(0.4, color=PALETTE[5], linestyle=":", linewidth=1, alpha=0.6, label="Moderate (0.4)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return _to_b64(fig, save_dir, "06_top_correlations")


# ── Main entry-point ──────────────────────────────────────────────────────────

def generate_charts(analysis: Dict[str, Any], 
                   save_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Run all chart generators for one analyzed file.
    
    Args:
        analysis: analysis data dictionary
        save_dir: optional directory to save PNG files (also returned as base64)

    Returns a dict:
    {
        'dtype_overview':    base64 or None,
        'missing_bar':       base64 or None,
        'correlation':       base64 or None,
        'top_correlations':  base64 or None,
        'distributions':     {col: base64, ...},
        'boxplots':          {col: base64, ...},
        'categoricals':      {col: base64, ...},
    }
    """
    return {
        "dtype_overview": chart_dtype_overview(analysis, save_dir),
        "missing_bar": chart_missing_bar(analysis, save_dir),
        "correlation": chart_correlation_heatmap(analysis, save_dir),
        "top_correlations": chart_top_correlations(analysis, save_dir),
        "distributions": chart_distributions(analysis, save_dir),
        "boxplots": chart_boxplots(analysis, save_dir),
        "categoricals": chart_categorical_bars(analysis, save_dir),
    }