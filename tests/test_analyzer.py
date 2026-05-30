"""Tests for the tabular analyzer."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from edawizard.analyzer import analyze_tabular, _load_json


# ── JSON loader ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("data,expected_rows", [
    ([{"a": 1, "b": 2}, {"a": 3, "b": 4}], 2),          # flat array
    ({"threshold": 0.5, "layers": 12},      1),           # single object
    ({"data": [{"id": 1}, {"id": 2}]},      2),           # API wrapper
    ([1.1, 2.2, 3.3],                        3),           # scalar list
])
def test_load_json_shapes(data, expected_rows, tmp_path):
    p = tmp_path / "test.json"
    p.write_text(json.dumps(data))
    df = _load_json(p)
    assert df is not None
    assert len(df) == expected_rows


# ── Tabular analysis ──────────────────────────────────────────────────────────

def test_analyze_csv_basic(csv_folder):
    p = csv_folder / "students.csv"
    result = analyze_tabular(p)
    assert result is not None
    assert result["n_rows"] == 200
    assert result["n_cols"] == 4
    assert "score" in result["numeric_cols"]
    assert "grade" in result["categorical_cols"]
    assert "passed" in result["bool_cols"]


def test_analyze_detects_missing(csv_folder):
    p = csv_folder / "students.csv"
    result = analyze_tabular(p)
    assert "score" in result["missing"]
    assert result["missing"]["score"]["count"] == 3


def test_analyze_computes_outliers(csv_folder):
    p = csv_folder / "students.csv"
    result = analyze_tabular(p)
    assert "score" in result["outliers"]


def test_analyze_computes_correlation(tmp_path):
    df = pd.DataFrame({"x": range(100), "y": range(100), "z": range(100)})
    p = tmp_path / "corr.csv"
    df.to_csv(p, index=False)
    result = analyze_tabular(p)
    assert result["correlation"] is not None
    assert len(result["top_correlations"]) > 0


def test_analyze_max_rows_sampling(tmp_path):
    df = pd.DataFrame({"v": range(1000)})
    p = tmp_path / "big.csv"
    df.to_csv(p, index=False)
    result = analyze_tabular(p, max_rows=100)
    assert result["n_rows"] == 100
    assert result["was_sampled"] is True


def test_analyze_max_rows_zero_means_no_limit(tmp_path):
    df = pd.DataFrame({"v": range(1000)})
    p = tmp_path / "big.csv"
    df.to_csv(p, index=False)
    result = analyze_tabular(p, max_rows=None)
    assert result["n_rows"] == 1000
    assert result["was_sampled"] is False


def test_analyze_json_flat(json_folder):
    result = analyze_tabular(json_folder / "flat.json")
    assert result is not None
    assert result["n_rows"] == 2


def test_analyze_json_single_object(json_folder):
    result = analyze_tabular(json_folder / "config.json")
    assert result is not None
    assert result["n_rows"] == 1


def test_analyze_json_api_shape(json_folder):
    result = analyze_tabular(json_folder / "api.json")
    assert result is not None
    assert result["n_rows"] == 2


def test_analyze_unreadable_returns_none(tmp_path):
    p = tmp_path / "garbage.csv"
    p.write_bytes(b"\x00\x01\x02\x03" * 100)
    result = analyze_tabular(p)
    assert result is None


def test_analyze_empty_file_returns_none(tmp_path):
    p = tmp_path / "empty.csv"
    p.write_text("")
    result = analyze_tabular(p)
    assert result is None
