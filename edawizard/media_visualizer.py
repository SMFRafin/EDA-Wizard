"""
Media Visualizer — charts specific to video, audio, and image datasets.
These complement the generic charts in visualizer.py.
All outputs are base64-encoded PNGs for embedding in the HTML report.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

from .visualizer import _to_b64, PALETTE

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#f9fafb",
    "axes.grid": True,
    "grid.alpha": 0.4,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12,
    "axes.labelsize": 10,
})


# ── Video charts ──────────────────────────────────────────────────────────────

def chart_fps_distribution(analysis: Dict[str, Any]) -> Optional[str]:
    """Bar/histogram of FPS values — usually discrete (24, 25, 30, 60)."""
    df: pd.DataFrame = analysis.get("_df")
    if df is None or "fps" not in df.columns:
        return None
    s = df["fps"].dropna()
    if s.empty:
        return None

    fig, ax = plt.subplots(figsize=(7, 4))
    unique_fps = sorted(s.unique())

    # If ≤ 12 distinct values: treat as discrete categories
    if len(unique_fps) <= 12:
        counts = s.value_counts().sort_index()
        bars = ax.bar([str(v) for v in counts.index], counts.values,
                      color=PALETTE[0], alpha=0.85, edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    str(val), ha="center", va="bottom", fontsize=9)
        ax.set_xlabel("FPS")
        ax.set_ylabel("File Count")
    else:
        ax.hist(s, bins=20, color=PALETTE[0], alpha=0.85, edgecolor="white")
        ax.set_xlabel("FPS")
        ax.set_ylabel("File Count")

    ax.set_title(f"Frame Rate (FPS) Distribution  |  avg={s.mean():.2f}  min={s.min():.1f}  max={s.max():.1f}")
    fig.tight_layout()
    return _to_b64(fig)


def chart_resolution_scatter(analysis: Dict[str, Any], category: str = "Media") -> Optional[str]:
    """Scatter plot of width vs height, coloured by file count."""
    df: pd.DataFrame = analysis.get("_df")
    if df is None or "width" not in df.columns or "height" not in df.columns:
        return None
    sub = df[["width", "height"]].dropna()
    if sub.empty:
        return None

    # Aggregate: same (w,h) → size of dot
    agg = sub.groupby(["width", "height"]).size().reset_index(name="count")

    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(
        agg["width"], agg["height"],
        s=agg["count"] * 80 + 40,
        c=agg["count"], cmap="YlOrRd", alpha=0.8, edgecolors="#374151", linewidth=0.5,
    )
    plt.colorbar(scatter, ax=ax, label="File Count")

    # Annotate common resolutions
    for _, row in agg.iterrows():
        ax.annotate(
            f"{int(row.width)}×{int(row.height)}\n({int(row['count'])} files)",
            (row.width, row.height),
            textcoords="offset points", xytext=(6, 4),
            fontsize=7.5, color="#1e293b",
        )

    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    ax.set_title(f"{category.title()} Resolutions")
    fig.tight_layout()
    return _to_b64(fig)


def chart_duration_histogram(analysis: Dict[str, Any], col: str = "duration_s",
                              label: str = "Duration (seconds)") -> Optional[str]:
    """Generic duration histogram with cumulative line."""
    df: pd.DataFrame = analysis.get("_df")
    if df is None or col not in df.columns:
        return None
    s = df[col].dropna()
    if s.empty or len(s) < 2:
        return None

    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax2 = ax1.twinx()

    n, bins, patches = ax1.hist(s, bins=min(30, max(5, int(len(s) ** 0.5))),
                                 color=PALETTE[0], alpha=0.75, edgecolor="white", linewidth=0.4)

    # Cumulative %
    cum_y = np.cumsum(n) / n.sum() * 100
    cum_x = (bins[:-1] + bins[1:]) / 2
    ax2.plot(cum_x, cum_y, color=PALETTE[2], linewidth=2, label="Cumulative %")
    ax2.set_ylabel("Cumulative %", color=PALETTE[2])
    ax2.set_ylim(0, 110)
    ax2.tick_params(axis="y", labelcolor=PALETTE[2])

    ax1.set_xlabel(label)
    ax1.set_ylabel("File Count")

    total_h = s.sum() / 3600
    ax1.set_title(
        f"{label} Distribution  |  "
        f"total={total_h:.1f}h  avg={s.mean():.1f}s  median={s.median():.1f}s"
    )
    ax2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return _to_b64(fig)


def chart_file_size_histogram(analysis: Dict[str, Any]) -> Optional[str]:
    """File size histogram."""
    df: pd.DataFrame = analysis.get("_df")
    if df is None or "file_size_mb" not in df.columns:
        return None
    s = df["file_size_mb"].dropna()
    if s.empty:
        return None

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(s, bins=min(25, max(5, int(len(s) ** 0.5))),
            color=PALETTE[4], alpha=0.8, edgecolor="white", linewidth=0.4)
    ax.axvline(s.mean(), color=PALETTE[3], linestyle="--", linewidth=1.5,
               label=f"Mean {s.mean():.1f} MB")
    ax.axvline(s.median(), color=PALETTE[2], linestyle=":", linewidth=1.5,
               label=f"Median {s.median():.1f} MB")
    ax.set_xlabel("File Size (MB)")
    ax.set_ylabel("File Count")
    ax.set_title(f"File Size Distribution  |  total={s.sum():.1f} MB")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _to_b64(fig)


def chart_bitrate_histogram(analysis: Dict[str, Any]) -> Optional[str]:
    """Bitrate histogram for video or audio."""
    df: pd.DataFrame = analysis.get("_df")
    if df is None:
        return None

    col = next((c for c in ["video_bitrate_kbps", "bitrate_kbps"] if c in df.columns), None)
    if col is None:
        return None
    s = df[col].dropna()
    if s.empty:
        return None

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(s, bins=min(25, max(5, int(len(s) ** 0.5))),
            color=PALETTE[5], alpha=0.8, edgecolor="white", linewidth=0.4)
    ax.axvline(s.mean(), color=PALETTE[3], linestyle="--", linewidth=1.5,
               label=f"Mean {s.mean():.0f} kbps")
    ax.set_xlabel("Bitrate (kbps)")
    ax.set_ylabel("File Count")
    ax.set_title(f"Bitrate Distribution  |  avg={s.mean():.0f}  max={s.max():.0f} kbps")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _to_b64(fig)


def chart_aspect_ratio_bar(analysis: Dict[str, Any]) -> Optional[str]:
    """Horizontal bar of aspect ratio counts."""
    df: pd.DataFrame = analysis.get("_df")
    if df is None or "aspect_ratio" not in df.columns:
        return None
    s = df["aspect_ratio"].dropna()
    if s.empty:
        return None

    vc = s.value_counts().head(10)
    fig, ax = plt.subplots(figsize=(7, max(3, len(vc) * 0.45)))
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(vc))]
    bars = ax.barh(vc.index[::-1], vc.values[::-1], color=colors[::-1],
                   alpha=0.85, edgecolor="white")
    for bar, val in zip(bars, vc.values[::-1]):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=8.5)
    ax.set_xlabel("File Count")
    ax.set_title("Aspect Ratio Distribution")
    fig.tight_layout()
    return _to_b64(fig)


# ── Audio charts ──────────────────────────────────────────────────────────────

def chart_sample_rate_bar(analysis: Dict[str, Any]) -> Optional[str]:
    """Bar chart of sample rates (Hz) — nearly always discrete."""
    df: pd.DataFrame = analysis.get("_df")
    if df is None or "sample_rate_hz" not in df.columns:
        return None
    s = df["sample_rate_hz"].dropna()
    if s.empty:
        return None

    vc = s.value_counts().sort_index()
    labels = [f"{int(v):,} Hz" for v in vc.index]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, vc.values, color=PALETTE[1], alpha=0.85, edgecolor="white")
    for bar, val in zip(bars, vc.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(val), ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("Sample Rate")
    ax.set_ylabel("File Count")
    ax.set_title("Sample Rate (Hz) Distribution")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return _to_b64(fig)


def chart_channel_layout_pie(analysis: Dict[str, Any]) -> Optional[str]:
    """Pie / donut of channel layout (Mono / Stereo / Surround)."""
    df: pd.DataFrame = analysis.get("_df")
    if df is None or "channel_layout" not in df.columns:
        return None
    s = df["channel_layout"].dropna()
    if s.empty:
        return None

    vc = s.value_counts()
    fig, ax = plt.subplots(figsize=(5, 4))
    wedge_colors = [PALETTE[i % len(PALETTE)] for i in range(len(vc))]
    ax.pie(
        vc.values, labels=vc.index, autopct="%1.0f%%",
        colors=wedge_colors, startangle=140,
        wedgeprops=dict(width=0.55, edgecolor="white"),
        textprops={"fontsize": 10},
    )
    ax.set_title("Channel Layout")
    fig.tight_layout()
    return _to_b64(fig)


def chart_codec_bar(analysis: Dict[str, Any]) -> Optional[str]:
    """Horizontal bar of codec distribution (video or audio)."""
    df: pd.DataFrame = analysis.get("_df")
    if df is None or "codec" not in df.columns:
        return None
    s = df["codec"].dropna()
    if s.empty:
        return None

    vc = s.value_counts().head(12)
    fig, ax = plt.subplots(figsize=(7, max(3, len(vc) * 0.42)))
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(vc))]
    bars = ax.barh(vc.index[::-1], vc.values[::-1], color=colors[::-1], alpha=0.85, edgecolor="white")
    for bar, val in zip(bars, vc.values[::-1]):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=8.5)
    ax.set_xlabel("File Count")
    ax.set_title("Codec Distribution")
    fig.tight_layout()
    return _to_b64(fig)


# ── Image charts ──────────────────────────────────────────────────────────────

def chart_megapixel_hist(analysis: Dict[str, Any]) -> Optional[str]:
    """Histogram of image megapixels."""
    df: pd.DataFrame = analysis.get("_df")
    if df is None or "megapixels" not in df.columns:
        return None
    s = df["megapixels"].dropna()
    if s.empty:
        return None

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(s, bins=min(20, max(5, int(len(s) ** 0.5))),
            color=PALETTE[2], alpha=0.8, edgecolor="white")
    ax.axvline(s.mean(), color=PALETTE[3], linestyle="--", linewidth=1.5,
               label=f"Mean {s.mean():.1f} MP")
    ax.set_xlabel("Megapixels")
    ax.set_ylabel("File Count")
    ax.set_title(f"Image Megapixel Distribution  |  avg={s.mean():.1f} MP")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _to_b64(fig)


def chart_color_mode_bar(analysis: Dict[str, Any]) -> Optional[str]:
    """Bar chart of image color modes (RGB, RGBA, L, etc.)."""
    df: pd.DataFrame = analysis.get("_df")
    if df is None or "mode" not in df.columns:
        return None
    s = df["mode"].dropna()
    if s.empty:
        return None

    vc = s.value_counts()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bars = ax.bar(vc.index, vc.values, color=[PALETTE[i % len(PALETTE)] for i in range(len(vc))],
                  alpha=0.85, edgecolor="white")
    for bar, val in zip(bars, vc.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(val), ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("Color Mode")
    ax.set_ylabel("File Count")
    ax.set_title("Image Color Mode Distribution")
    fig.tight_layout()
    return _to_b64(fig)

# ── Class distribution ────────────────────────────────────────────────────────

def chart_class_distribution(analysis: Dict[str, Any]) -> Optional[str]:
    cs = analysis.get("class_stats")
    if not cs or len(cs["distribution"]) < 2:
        return None

    labels = list(cs["distribution"].keys())
    values = list(cs["distribution"].values())
    order  = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    labels = [labels[i] for i in order]
    values = [values[i] for i in order]

    majority = values[0]
    bar_colors = []
    for v in values:
        ratio = majority / max(v, 1)
        bar_colors.append(PALETTE[4] if ratio > 5 else PALETTE[3] if ratio > 2 else PALETTE[2])

    height = max(4, len(labels) * 0.46)
    fig, ax = plt.subplots(figsize=(8, height))
    bars = ax.barh(labels[::-1], values[::-1], color=bar_colors[::-1],
                   alpha=0.88, edgecolor="white", linewidth=0.5)

    total = sum(values)
    for bar, val in zip(bars, values[::-1]):
        pct = val / total * 100 if total else 0
        ax.text(bar.get_width() + max(values) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{val:,}  ({pct:.1f}%)", va="center", fontsize=8.5, color="#374151")

    ax.set_xlabel("File Count")
    ax.set_xlim(0, max(values) * 1.28)
    ratio = cs["imbalance_ratio"]
    status = ("highly imbalanced" if ratio > 5 else
              "moderately imbalanced" if ratio > 2 else "balanced")
    ax.set_title(f"Class Distribution  ·  {cs['n_classes']} classes  ·  {ratio:.1f}× ratio  ·  {status}")

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor=PALETTE[2], label="Balanced"),
        Patch(facecolor=PALETTE[3], label=">2× minority"),
        Patch(facecolor=PALETTE[4], label=">5× minority"),
    ], fontsize=8, loc="lower right", framealpha=0.8)

    fig.tight_layout()
    return _to_b64(fig)

# ── Dispatch ──────────────────────────────────────────────────────────────────

def generate_media_charts(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate all media-specific charts for one category.
    Returns a dict of chart_name → base64 PNG (or None).
    """
    category = analysis.get("media_category", "")
    charts: Dict[str, Any] = {}

    # Common to all media types
    charts["class_distribution"] = chart_class_distribution(analysis)
    charts["file_size"] = chart_file_size_histogram(analysis)

    if category == "video":
        charts["duration"] = chart_duration_histogram(analysis, "duration_s", "Duration (seconds)")
        charts["fps"] = chart_fps_distribution(analysis)
        charts["resolution_scatter"] = chart_resolution_scatter(analysis, category=category)
        charts["aspect_ratio"] = chart_aspect_ratio_bar(analysis)
        charts["bitrate"] = chart_bitrate_histogram(analysis)
        charts["codec"] = chart_codec_bar(analysis)

    elif category == "audio":
        charts["duration"] = chart_duration_histogram(analysis, "duration_s", "Duration (seconds)")
        charts["sample_rate"] = chart_sample_rate_bar(analysis)
        charts["channel_layout"] = chart_channel_layout_pie(analysis)
        charts["bitrate"] = chart_bitrate_histogram(analysis)
        charts["codec"] = chart_codec_bar(analysis)

    elif category == "image":
        charts["resolution_scatter"] = chart_resolution_scatter(analysis)
        charts["megapixels"] = chart_megapixel_hist(analysis)
        charts["color_mode"] = chart_color_mode_bar(analysis)
        charts["aspect_ratio"] = chart_aspect_ratio_bar(analysis)

    return {k: v for k, v in charts.items() if v is not None}
