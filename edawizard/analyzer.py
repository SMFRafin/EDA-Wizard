"""
Analyzer — loads tabular files and computes comprehensive EDA statistics.
All logic-based; no LLM required.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def _load_json(filepath: Path) -> Optional[pd.DataFrame]:
    """
    Try every sensible strategy to load a JSON file into a DataFrame.
    Handles: flat arrays, JSON Lines, single objects, nested dicts,
    and arbitrary nesting via json_normalize.
    """
    import json

    # Strategy 1: pandas default (works for flat arrays of objects)
    try:
        df = pd.read_json(filepath)
        if not df.empty:
            return df
    except Exception:
        pass

    # Strategy 2: JSON Lines  (one JSON object per line)
    try:
        df = pd.read_json(filepath, lines=True)
        if not df.empty:
            return df
    except Exception:
        pass

    # Strategy 3: manual load + normalize (handles nested structures)
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            raw = json.load(f)
    except Exception:
        return None

    # raw is a list of records
    if isinstance(raw, list):
        if len(raw) == 0:
            return None
        if all(isinstance(r, dict) for r in raw):
            try:
                return pd.json_normalize(raw)
            except Exception:
                return pd.DataFrame(raw)
        # List of scalars  e.g. [1, 2, 3]
        return pd.DataFrame({"value": raw})

    # raw is a single dict — could be {key: [records]} or a flat record
    if isinstance(raw, dict):
        # Check if any value is a list of dicts (common API response shape)
        for key, val in raw.items():
            if isinstance(val, list) and len(val) > 0 and isinstance(val[0], dict):
                try:
                    df = pd.json_normalize(val)
                    if not df.empty:
                        return df
                except Exception:
                    pass
        # Try normalizing the whole dict (treats top-level keys as columns)
        try:
            df = pd.json_normalize(raw)
            if not df.empty:
                return df
        except Exception:
            pass
        # Last resort: single-row DataFrame from the dict
        try:
            return pd.DataFrame([raw])
        except Exception:
            pass

    return None



# ── Loaders ──────────────────────────────────────────────────────────────────

def _load(filepath: Path, max_rows: Optional[int]) -> Optional[pd.DataFrame]:
    """Load a file into a DataFrame, optionally sampling large files."""
    ext = filepath.suffix.lower()
    read_kw: Dict[str, Any] = {}

    try:
        if ext == ".csv":
            df = pd.read_csv(filepath, **read_kw)
        elif ext == ".tsv":
            df = pd.read_csv(filepath, sep="\t", **read_kw)
        elif ext == ".xlsx":
            xl = pd.ExcelFile(filepath, engine="openpyxl")
            if len(xl.sheet_names) == 1:
                df = xl.parse(0)
            else:
                # Concatenate all sheets; add a 'sheet' column to distinguish them
                frames = []
                for sheet in xl.sheet_names:
                    try:
                        s = xl.parse(sheet)
                        s.insert(0, "_sheet", sheet)
                        frames.append(s)
                    except Exception:
                        pass
                df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        elif ext == ".xls":
            xl = pd.ExcelFile(filepath, engine="xlrd")
            if len(xl.sheet_names) == 1:
                df = xl.parse(0)
            else:
                frames = []
                for sheet in xl.sheet_names:
                    try:
                        s = xl.parse(sheet)
                        s.insert(0, "_sheet", sheet)
                        frames.append(s)
                    except Exception:
                        pass
                df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        elif ext == ".json":
            df = _load_json(filepath)
            if df is None:
                return None
        elif ext == ".parquet":
            df = pd.read_parquet(filepath)
        elif ext == ".feather":
            df = pd.read_feather(filepath)
        elif ext in (".pkl", ".pickle"):
            obj = pd.read_pickle(filepath)
            if not isinstance(obj, pd.DataFrame):
                return None
            df = obj
        else:
            return None
    except Exception:
        return None

    if df.empty:
        return None

    # Sample if too large
    if max_rows and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42).reset_index(drop=True)

    return df


# ── Helpers ───────────────────────────────────────────────────────────────────

def _detect_datetime_cols(df: pd.DataFrame, obj_cols: List[str]) -> List[str]:
    """Try to parse object columns as datetime; return those that succeed."""
    detected = []
    for col in obj_cols:
        sample = df[col].dropna().head(200)
        if len(sample) == 0:
            continue
        try:
            parsed = pd.to_datetime(sample, infer_datetime_format=True, errors="coerce")
            if parsed.notna().mean() > 0.8:
                detected.append(col)
        except Exception:
            pass
    return detected


def _outlier_counts(series: pd.Series) -> Dict[str, Any]:
    """IQR-based outlier detection."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return {"count": 0, "pct": 0.0, "lower_fence": float(q1), "upper_fence": float(q3)}
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (series < lo) | (series > hi)
    return {
        "count": int(mask.sum()),
        "pct": round(mask.mean() * 100, 2),
        "lower_fence": round(float(lo), 4),
        "upper_fence": round(float(hi), 4),
    }


# ── Main analysis entry-point ─────────────────────────────────────────────────

def analyze_tabular(
    filepath: Path,
    max_rows: Optional[int] = 50_000,
) -> Optional[Dict[str, Any]]:
    """
    Load *filepath* and return a rich analysis dict.
    Returns None if the file cannot be parsed or is empty.
    """
    df = _load(filepath, max_rows)
    if df is None:
        return None

    was_sampled = max_rows is not None and len(df) == max_rows
    r: Dict[str, Any] = {}

    # ── Basic metadata ────────────────────────────────────────────────────────
    r["filepath"] = str(filepath)
    r["filename"] = filepath.name
    r["file_type"] = filepath.suffix.lower()
    r["was_sampled"] = was_sampled
    r["n_rows"] = int(len(df))
    r["n_cols"] = int(len(df.columns))
    r["memory_bytes"] = int(df.memory_usage(deep=True).sum())
    # Only check duplicates on hashable columns (dict/list values crash duplicated())
    _hashable_cols = [c for c in df.columns
                      if not df[c].apply(lambda x: isinstance(x, (dict, list))).any()]
    _dup_df = df[_hashable_cols] if _hashable_cols else df.select_dtypes(exclude="object")
    r["duplicate_rows"] = int(_dup_df.duplicated().sum())
    r["duplicate_pct"] = round(_dup_df.duplicated().mean() * 100, 2)
    r["columns"] = list(df.columns)

    # ── Column type classification ────────────────────────────────────────────
    num_cols: List[str] = df.select_dtypes(include=[np.number]).columns.tolist()
    obj_cols: List[str] = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    bool_cols: List[str] = df.select_dtypes(include=["bool"]).columns.tolist()
    dt_cols: List[str] = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    dt_detected: List[str] = _detect_datetime_cols(df, obj_cols)

    # Promote detected datetime cols
    for col in dt_detected:
        if col in obj_cols:
            obj_cols.remove(col)
            dt_cols.append(col)

    r["numeric_cols"] = num_cols
    r["categorical_cols"] = obj_cols
    r["datetime_cols"] = dt_cols
    r["bool_cols"] = bool_cols

    # ── Missing values ────────────────────────────────────────────────────────
    missing_cnt = df.isnull().sum()
    missing_pct = (df.isnull().mean() * 100).round(2)
    r["missing"] = {
        col: {"count": int(missing_cnt[col]), "pct": float(missing_pct[col])}
        for col in df.columns if missing_cnt[col] > 0
    }
    r["missing_total_cells"] = int(df.isnull().sum().sum())
    r["missing_overall_pct"] = round(df.isnull().mean().mean() * 100, 2)
    r["complete_rows"] = int((~df.isnull().any(axis=1)).sum())

    # ── Numeric statistics ────────────────────────────────────────────────────
    if num_cols:
        desc = df[num_cols].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
        r["numeric_stats"] = desc.round(4).to_dict()
        r["skewness"] = df[num_cols].skew(numeric_only=True).round(4).to_dict()
        r["kurtosis"] = df[num_cols].kurt(numeric_only=True).round(4).to_dict()
        r["zeros"] = {
            col: {"count": int((df[col] == 0).sum()),
                  "pct": round((df[col] == 0).mean() * 100, 2)}
            for col in num_cols
        }
        r["negatives"] = {
            col: {"count": int((df[col] < 0).sum()),
                  "pct": round((df[col] < 0).mean() * 100, 2)}
            for col in num_cols
        }
        r["outliers"] = {col: _outlier_counts(df[col].dropna()) for col in num_cols}

        # Correlation matrix
        if len(num_cols) >= 2:
            r["correlation"] = df[num_cols].corr().round(4).to_dict()
            # Highest absolute correlations (excluding self-pairs)
            _cm = df[num_cols].corr().abs()
            _arr = _cm.to_numpy().copy()
            np.fill_diagonal(_arr, np.nan)
            corr_mat = pd.DataFrame(_arr, index=_cm.index, columns=_cm.columns)
            stacked = corr_mat.stack().dropna().sort_values(ascending=False)
            # Deduplicate symmetric pairs
            seen = set()
            top_pairs = []
            for (a, b), v in stacked.items():
                key = frozenset([a, b])
                if key not in seen:
                    seen.add(key)
                    top_pairs.append({"col_a": a, "col_b": b, "abs_corr": round(float(v), 4)})
                if len(top_pairs) >= 10:
                    break
            r["top_correlations"] = top_pairs
        else:
            r["correlation"] = None
            r["top_correlations"] = []
    else:
        r["numeric_stats"] = {}
        r["skewness"] = {}
        r["kurtosis"] = {}
        r["zeros"] = {}
        r["negatives"] = {}
        r["outliers"] = {}
        r["correlation"] = None
        r["top_correlations"] = []

    # ── Categorical statistics ────────────────────────────────────────────────
    if obj_cols:
        r["categorical_stats"] = {}
        for col in obj_cols:
            # Skip columns containing unhashable types (dicts/lists from nested JSON)
            try:
                vc = df[col].apply(lambda x: str(x) if isinstance(x, (dict, list)) else x).value_counts(dropna=False)
                unique_n = int(df[col].apply(lambda x: str(x) if isinstance(x, (dict, list)) else x).nunique(dropna=True))
            except TypeError:
                continue
            r["categorical_stats"][col] = {
                "unique_count": unique_n,
                "top_values": {str(k): int(v) for k, v in vc.head(15).items()},
                "cardinality_ratio": round(unique_n / max(len(df), 1), 4),
                "is_high_cardinality": unique_n / max(len(df), 1) > 0.5,
                "most_common": str(vc.index[0]) if len(vc) > 0 else None,
                "most_common_pct": round(float(vc.iloc[0]) / len(df) * 100, 2) if len(vc) > 0 else 0,
            }
    else:
        r["categorical_stats"] = {}

    # ── Boolean statistics ────────────────────────────────────────────────────
    if bool_cols:
        r["bool_stats"] = {
            col: {
                "true_count": int(df[col].sum()),
                "true_pct": round(float(df[col].mean()) * 100, 2),
            }
            for col in bool_cols
        }
    else:
        r["bool_stats"] = {}

    # ── Datetime statistics ───────────────────────────────────────────────────
    if dt_cols:
        r["datetime_stats"] = {}
        for col in dt_cols:
            try:
                s = pd.to_datetime(df[col], errors="coerce").dropna()
                if len(s) == 0:
                    continue
                r["datetime_stats"][col] = {
                    "min": str(s.min()),
                    "max": str(s.max()),
                    "range_days": int((s.max() - s.min()).days),
                    "unique_dates": int(s.nunique()),
                }
            except Exception:
                pass
    else:
        r["datetime_stats"] = {}

    # ── Store df for visualizer ───────────────────────────────────────────────
    r["_df"] = df
    return r
