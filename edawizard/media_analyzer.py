"""
Media Analyzer — extracts per-file metadata from video, audio, and image files,
then aggregates results into a pandas DataFrame ready for EDA.

Dependency strategy (all optional — degrades gracefully):
  Video  : opencv-python-headless  →  ffprobe subprocess  →  basic (size only)
  Audio  : mutagen                 →  ffprobe subprocess  →  basic (size only)
  Image  : Pillow                  →  basic (size only)
"""

from __future__ import annotations

import json
import os
import subprocess
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

warnings.filterwarnings("ignore")

# ── Optional import flags ─────────────────────────────────────────────────────

try:
    import cv2 as _cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False

try:
    import mutagen as _mutagen
    _HAS_MUTAGEN = True
except ImportError:
    _HAS_MUTAGEN = False

try:
    from PIL import Image as _PILImage
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False


def _has_ffprobe() -> bool:
    try:
        r = subprocess.run(
            ["ffprobe", "-version"],
            capture_output=True, timeout=5,
        )
        return r.returncode == 0
    except Exception:
        return False


_FFPROBE_AVAILABLE: Optional[bool] = None


def _ffprobe_ok() -> bool:
    global _FFPROBE_AVAILABLE
    if _FFPROBE_AVAILABLE is None:
        _FFPROBE_AVAILABLE = _has_ffprobe()
    return _FFPROBE_AVAILABLE


# ── ffprobe universal extractor ───────────────────────────────────────────────

def _ffprobe_meta(filepath: Path) -> Optional[Dict[str, Any]]:
    """Run ffprobe and return its JSON output as a dict."""
    if not _ffprobe_ok():
        return None
    try:
        cmd = [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(filepath),
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=30)
        if result.returncode != 0:
            return None
        return json.loads(result.stdout.decode("utf-8", errors="ignore"))
    except Exception:
        return None


def _ffprobe_video_stream(meta: Dict) -> Optional[Dict]:
    for s in meta.get("streams", []):
        if s.get("codec_type") == "video":
            return s
    return None


def _ffprobe_audio_stream(meta: Dict) -> Optional[Dict]:
    for s in meta.get("streams", []):
        if s.get("codec_type") == "audio":
            return s
    return None


# ── Video ─────────────────────────────────────────────────────────────────────

def _extract_video_cv2(filepath: Path) -> Dict[str, Any]:
    cap = _cv2.VideoCapture(str(filepath))
    try:
        fps        = cap.get(_cv2.CAP_PROP_FPS)
        width      = int(cap.get(_cv2.CAP_PROP_FRAME_WIDTH))
        height     = int(cap.get(_cv2.CAP_PROP_FRAME_HEIGHT))
        frame_cnt  = int(cap.get(_cv2.CAP_PROP_FRAME_COUNT))
        duration_s = frame_cnt / fps if fps > 0 else None
    finally:
        cap.release()

    return {
        "fps": round(fps, 3) if fps > 0 else None,
        "width": width if width > 0 else None,
        "height": height if height > 0 else None,
        "resolution": f"{width}x{height}" if width > 0 and height > 0 else None,
        "frame_count": frame_cnt if frame_cnt > 0 else None,
        "duration_s": round(duration_s, 3) if duration_s else None,
        "aspect_ratio": _aspect_ratio(width, height),
        "megapixels": round(width * height / 1_000_000, 3) if width > 0 and height > 0 else None,
        "codec": None,
        "video_bitrate_kbps": None,
    }


def _extract_video_ffprobe(filepath: Path) -> Optional[Dict[str, Any]]:
    meta = _ffprobe_meta(filepath)
    if not meta:
        return None

    vs = _ffprobe_video_stream(meta)
    fmt = meta.get("format", {})
    duration_s = float(fmt.get("duration", 0) or 0) or None
    bitrate    = float(fmt.get("bit_rate", 0) or 0)

    if vs is None:
        return None

    width  = int(vs.get("width", 0) or 0)
    height = int(vs.get("height", 0) or 0)

    # fps from r_frame_rate  e.g. "30000/1001" or "25/1"
    raw_fps = vs.get("r_frame_rate", "0/1")
    fps = _parse_fraction(raw_fps)

    return {
        "fps": round(fps, 3) if fps else None,
        "width": width or None,
        "height": height or None,
        "resolution": f"{width}x{height}" if width and height else None,
        "frame_count": int(vs.get("nb_frames", 0) or 0) or None,
        "duration_s": round(duration_s, 3) if duration_s else None,
        "aspect_ratio": _aspect_ratio(width, height),
        "megapixels": round(width * height / 1_000_000, 3) if width and height else None,
        "codec": vs.get("codec_name"),
        "video_bitrate_kbps": round(bitrate / 1000, 1) if bitrate else None,
    }


def extract_video_meta(filepath: Path, root: Optional[Path] = None) -> Dict[str, Any]:
    """Extract video metadata; tries cv2 first, then ffprobe."""
    base = _base_meta(filepath, "video", root)
    data: Dict[str, Any] = {}

    if _HAS_CV2:
        try:
            data = _extract_video_cv2(filepath)
        except Exception:
            data = {}

    # Fill missing fields via ffprobe
    if not data or data.get("fps") is None:
        ff = _extract_video_ffprobe(filepath)
        if ff:
            # ffprobe takes priority for codec / bitrate; cv2 for frame count
            for k, v in ff.items():
                if data.get(k) is None:
                    data[k] = v

    base.update(data)
    return base


# ── Audio ─────────────────────────────────────────────────────────────────────

def _extract_audio_mutagen(filepath: Path) -> Optional[Dict[str, Any]]:
    try:
        audio = _mutagen.File(str(filepath))
        if audio is None:
            return None
        info = audio.info
        return {
            "duration_s": round(float(info.length), 3) if hasattr(info, "length") else None,
            "sample_rate_hz": int(info.sample_rate) if hasattr(info, "sample_rate") else None,
            "channels": int(info.channels) if hasattr(info, "channels") else None,
            "bitrate_kbps": round(info.bitrate / 1000, 1) if hasattr(info, "bitrate") and info.bitrate else None,
            "codec": type(info).__name__.replace("Info", "").replace("Stream", ""),
        }
    except Exception:
        return None


def _extract_audio_ffprobe(filepath: Path) -> Optional[Dict[str, Any]]:
    meta = _ffprobe_meta(filepath)
    if not meta:
        return None
    as_ = _ffprobe_audio_stream(meta)
    fmt = meta.get("format", {})
    duration_s = float(fmt.get("duration", 0) or 0) or None
    bitrate    = float(fmt.get("bit_rate", 0) or 0)

    if as_ is None:
        return None

    return {
        "duration_s": round(duration_s, 3) if duration_s else None,
        "sample_rate_hz": int(as_.get("sample_rate", 0) or 0) or None,
        "channels": int(as_.get("channels", 0) or 0) or None,
        "bitrate_kbps": round(bitrate / 1000, 1) if bitrate else None,
        "codec": as_.get("codec_name"),
    }


def extract_audio_meta(filepath: Path, root: Optional[Path] = None) -> Dict[str, Any]:
    """Extract audio metadata; tries mutagen first, then ffprobe."""
    base = _base_meta(filepath, "audio", root)
    data: Dict[str, Any] = {}

    if _HAS_MUTAGEN:
        data = _extract_audio_mutagen(filepath) or {}

    if not data or data.get("duration_s") is None:
        ff = _extract_audio_ffprobe(filepath)
        if ff:
            for k, v in ff.items():
                if data.get(k) is None:
                    data[k] = v

    # Human-readable channel label
    ch = data.get("channels")
    if ch is not None:
        data["channel_layout"] = (
            "Mono" if ch == 1 else
            "Stereo" if ch == 2 else
            f"{ch}ch Surround"
        )

    base.update(data)
    return base


# ── Image ─────────────────────────────────────────────────────────────────────

def _extract_image_pil(filepath: Path) -> Optional[Dict[str, Any]]:
    try:
        with _PILImage.open(str(filepath)) as img:
            width, height = img.size
            dpi = img.info.get("dpi")
            return {
                "width": width,
                "height": height,
                "resolution": f"{width}x{height}",
                "megapixels": round(width * height / 1_000_000, 3),
                "mode": img.mode,
                "format": img.format,
                "aspect_ratio": _aspect_ratio(width, height),
                "dpi_x": round(dpi[0], 1) if dpi else None,
                "dpi_y": round(dpi[1], 1) if dpi else None,
                "has_transparency": img.mode in ("RGBA", "LA", "PA"),
            }
    except Exception:
        return None


def extract_image_meta(filepath: Path, root: Optional[Path] = None) -> Dict[str, Any]:
    base = _base_meta(filepath, "image", root)
    if _HAS_PIL:
        data = _extract_image_pil(filepath) or {}
        base.update(data)
    return base


# ── Shared helpers ────────────────────────────────────────────────────────────

def _base_meta(filepath: Path, category: str,
               root: Optional[Path] = None) -> Dict[str, Any]:
    size = filepath.stat().st_size
    class_label: Optional[str] = None
    if root is not None:
        try:
            parts = filepath.relative_to(root).parts
            if len(parts) >= 2:
                class_label = parts[0]
        except ValueError:
            pass
    row: Dict[str, Any] = {
        "filename": filepath.name,
        "extension": filepath.suffix.lower(),
        "category": category,
        "file_size_mb": round(size / (1024 ** 2), 3),
        "file_size_bytes": size,
    }
    if class_label is not None:
        row["class_label"] = class_label
    return row


def _aspect_ratio(width: int, height: int) -> Optional[str]:
    if not width or not height:
        return None
    from math import gcd
    g = gcd(width, height)
    return f"{width // g}:{height // g}"


def _parse_fraction(s: str) -> Optional[float]:
    """Parse '30000/1001' style fraction strings."""
    try:
        parts = str(s).split("/")
        if len(parts) == 2:
            n, d = float(parts[0]), float(parts[1])
            return n / d if d != 0 else None
        return float(parts[0])
    except Exception:
        return None


# ── Batch aggregation → DataFrames ───────────────────────────────────────────

def analyze_video_files(paths: List[Path], root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """
    Extract metadata from every video file and return a full analysis dict
    (same structure as tabular analyzer, so reporter can handle it uniformly).
    """
    if not paths:
        return None

    rows = []
    for p in paths:
        try:
            rows.append(extract_video_meta(p, root))
        except Exception:
            rows.append(_base_meta(p, "video", root))

    df = pd.DataFrame(rows)
    return _media_analysis(df, "video", paths)


def analyze_audio_files(paths: List[Path], root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """
    Extract metadata from every audio file and return a full analysis dict.
    """
    if not paths:
        return None

    rows = []
    for p in paths:
        try:
            rows.append(extract_audio_meta(p,root))
        except Exception:
            rows.append(_base_meta(p, "audio",root))

    df = pd.DataFrame(rows)
    return _media_analysis(df, "audio", paths)


def analyze_image_files(paths: List[Path], root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """
    Extract metadata from every image file and return a full analysis dict.
    """
    if not paths:
        return None

    rows = []
    for p in paths:
        try:
            rows.append(extract_image_meta(p,root))
        except Exception:
            rows.append(_base_meta(p, "image",root))

    df = pd.DataFrame(rows)
    return _media_analysis(df, "image", paths)


def _media_analysis(df: pd.DataFrame, category: str, paths: List[Path]) -> Dict[str, Any]:
    """
    Build a minimal analysis dict from a media metadata DataFrame.
    Numeric cols get full stats; categorical cols get value counts.
    The '_df' key stores the DataFrame for the visualizer.
    """
    import numpy as np

    # Drop pure-metadata columns from numeric analysis
    skip_cols = {"filename", "extension", "category", "resolution",
                 "aspect_ratio", "channel_layout", "mode", "format", "codec"}

    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in skip_cols]
    cat_cols = [c for c in df.select_dtypes(include=["object", "string"]).columns if c not in skip_cols]

    r: Dict[str, Any] = {
        "media_category": category,
        "file_count": len(paths),
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "datetime_cols": [],
        "bool_cols": [],
        "missing": {},
        "missing_total_cells": int(df.isnull().sum().sum()),
        "missing_overall_pct": round(df.isnull().mean().mean() * 100, 2),
        "duplicate_rows": 0,
        "duplicate_pct": 0.0,
        "complete_rows": int((~df.isnull().any(axis=1)).sum()),
        "_df": df,
    }

    # Missing per column
    for col in df.columns:
        cnt = int(df[col].isnull().sum())
        if cnt > 0:
            r["missing"][col] = {
                "count": cnt,
                "pct": round(cnt / len(df) * 100, 2),
            }

    # Numeric stats
    if num_cols:
        r["numeric_stats"] = df[num_cols].describe(
            percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]
        ).round(4).to_dict()
        r["skewness"] = df[num_cols].skew(numeric_only=True).round(4).to_dict()
        r["kurtosis"] = df[num_cols].kurt(numeric_only=True).round(4).to_dict()
        r["outliers"] = {}  # skip outliers for media — less meaningful
    else:
        r["numeric_stats"] = {}
        r["skewness"] = {}
        r["kurtosis"] = {}
        r["outliers"] = {}

    # Categorical stats (resolution, codec, channel_layout, etc.)
    r["categorical_stats"] = {}
    cat_display_cols = ["resolution", "codec", "aspect_ratio", "channel_layout",
                        "mode", "format", "extension", "channel_layout"]
    for col in cat_display_cols:
        if col not in df.columns:
            continue
        vc = df[col].value_counts(dropna=False)
        r["categorical_stats"][col] = {
            "unique_count": int(df[col].nunique(dropna=True)),
            "top_values": {str(k): int(v) for k, v in vc.head(15).items()},
            "cardinality_ratio": round(df[col].nunique() / max(len(df), 1), 4),
            "is_high_cardinality": df[col].nunique() / max(len(df), 1) > 0.5,
            "most_common": str(vc.index[0]) if len(vc) > 0 else None,
            "most_common_pct": round(float(vc.iloc[0]) / len(df) * 100, 2) if len(vc) > 0 else 0,
        }

    # Aggregate headline stats (for report cards)
    r["aggregate"] = _aggregate_stats(df, category)
    r["correlation"] = None
    r["top_correlations"] = []

    # Class label distribution (auto-detected from folder structure)
    if "class_label" in df.columns and df["class_label"].notna().any():
        vc = df["class_label"].value_counts()
        counts = vc.values.tolist()
        majority = int(counts[0])
        r["class_stats"] = {
            "n_classes": int(df["class_label"].nunique()),
            "distribution": {str(k): int(v) for k, v in vc.items()},
            "total_files": int(len(df)),
            "majority_class": str(vc.index[0]),
            "majority_count": majority,
            "minority_class": str(vc.index[-1]),
            "minority_count": int(counts[-1]),
            "imbalance_ratio": round(majority / max(int(counts[-1]), 1), 2),
            "is_imbalanced": majority / max(int(counts[-1]), 1) > 3.0,
        }
    else:
        r["class_stats"] = None

    return r




def _aggregate_stats(df: pd.DataFrame, category: str) -> Dict[str, Any]:
    """Compute headline aggregate numbers shown as cards in the report."""
    agg: Dict[str, Any] = {}

    def _fmt(col: str, fmt=".2f") -> Optional[str]:
        if col not in df.columns:
            return None
        s = df[col].dropna()
        if s.empty:
            return None
        return f"{s.mean():{fmt}}"

    total_size = df["file_size_mb"].sum() if "file_size_mb" in df.columns else 0
    agg["total_files"] = len(df)
    agg["total_size_mb"] = round(float(total_size), 2)

    if category == "video":
        agg["avg_duration_s"] = _fmt("duration_s")
        agg["avg_fps"] = _fmt("fps")
        agg["most_common_resolution"] = (
            df["resolution"].mode().iloc[0]
            if "resolution" in df.columns and not df["resolution"].dropna().empty
            else None
        )
        agg["avg_bitrate_kbps"] = _fmt("video_bitrate_kbps")

    elif category == "audio":
        agg["avg_duration_s"] = _fmt("duration_s")
        agg["most_common_sample_rate"] = (
            str(int(df["sample_rate_hz"].mode().iloc[0]))
            if "sample_rate_hz" in df.columns and not df["sample_rate_hz"].dropna().empty
            else None
        )
        agg["most_common_channel_layout"] = (
            df["channel_layout"].mode().iloc[0]
            if "channel_layout" in df.columns and not df["channel_layout"].dropna().empty
            else None
        )
        agg["avg_bitrate_kbps"] = _fmt("bitrate_kbps")

    elif category == "image":
        agg["avg_megapixels"] = _fmt("megapixels")
        agg["most_common_mode"] = (
            df["mode"].mode().iloc[0]
            if "mode" in df.columns and not df["mode"].dropna().empty
            else None
        )
        agg["most_common_resolution"] = (
            df["resolution"].mode().iloc[0]
            if "resolution" in df.columns and not df["resolution"].dropna().empty
            else None
        )

    return agg


# ── Dependency check helpers (used by core.py) ───────────────────────────────

def missing_deps_report() -> Dict[str, bool]:
    return {
        "opencv-python-headless (video)": _HAS_CV2,
        "mutagen (audio)": _HAS_MUTAGEN,
        "Pillow (image)": _HAS_PIL,
        "ffprobe (fallback)": _ffprobe_ok(),
    }
