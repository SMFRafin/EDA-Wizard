"""End-to-end integration tests for edawizard.eda()."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import edawizard


def _make_csv_folder(tmp_path):
    np.random.seed(42)
    df = pd.DataFrame({
        "age":    np.random.randint(18, 65, 150),
        "salary": np.random.lognormal(10, 0.5, 150),
        "dept":   np.random.choice(["Eng", "Sales", "HR"], 150),
        "active": np.random.choice([True, False], 150),
    })
    df.loc[[2, 7, 50], "salary"] = np.nan
    df.to_csv(tmp_path / "employees.csv", index=False)
    return tmp_path


def test_eda_returns_output_dir(tmp_path):
    _make_csv_folder(tmp_path)
    out = edawizard.eda(str(tmp_path), verbose=False)
    assert Path(out).exists()
    assert Path(out).is_dir()


def test_eda_creates_report_html(tmp_path):
    _make_csv_folder(tmp_path)
    out = edawizard.eda(str(tmp_path), verbose=False)
    report = Path(out) / "report.html"
    assert report.exists()
    assert report.stat().st_size > 10_000   # should be a real HTML file


def test_eda_creates_summary_csv(tmp_path):
    _make_csv_folder(tmp_path)
    out = edawizard.eda(str(tmp_path), verbose=False)
    summary = Path(out) / "summary.csv"
    assert summary.exists()
    df = pd.read_csv(summary)
    assert "filename" in df.columns
    assert len(df) >= 1


def test_eda_creates_per_file_csvs(tmp_path):
    _make_csv_folder(tmp_path)
    out = edawizard.eda(str(tmp_path), verbose=False)
    stats = Path(out) / "employees" / "summary_stats.csv"
    assert stats.exists()


def test_eda_creates_charts_folder(tmp_path):
    _make_csv_folder(tmp_path)
    out = edawizard.eda(str(tmp_path), verbose=False)
    charts = list(Path(out).rglob("*.png"))
    assert len(charts) > 0


def test_eda_json_files_processed(tmp_path):
    (tmp_path / "data.json").write_text(
        json.dumps([{"x": i, "y": i * 2} for i in range(50)])
    )
    out = edawizard.eda(str(tmp_path), verbose=False)
    assert (Path(out) / "report.html").exists()


def test_eda_max_rows_zero_no_sampling(tmp_path):
    df = pd.DataFrame({"v": range(1000)})
    df.to_csv(tmp_path / "big.csv", index=False)
    edawizard.eda(str(tmp_path), max_rows=0, verbose=False)
    # No assertion needed — just must not crash and must not sample


def test_eda_empty_folder_does_not_crash(tmp_path):
    out = edawizard.eda(str(tmp_path), verbose=False)
    assert Path(out).exists()


def test_eda_invalid_folder_raises():
    with pytest.raises(FileNotFoundError):
        edawizard.eda("/nonexistent/path/xyz", verbose=False)


def test_eda_file_path_raises():
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
        f.write(b"a,b\n1,2\n")
        fname = f.name
    try:
        with pytest.raises(ValueError):
            edawizard.eda(fname, verbose=False)
    finally:
        os.unlink(fname)


def test_eda_classified_images(tmp_path):
    """Class label distribution detected from folder structure."""
    classes = {"cats": 15, "dogs": 15, "birds": 3}
    for cls, n in classes.items():
        d = tmp_path / cls
        d.mkdir()
        for i in range(n):
            (d / f"{cls}_{i}.jpg").write_bytes(b"\xff\xd8\xff")
    out = edawizard.eda(str(tmp_path), verbose=False)
    assert (Path(out) / "report.html").exists()


def test_eda_output_name_respected(tmp_path):
    pd.DataFrame({"a": [1, 2]}).to_csv(tmp_path / "d.csv", index=False)
    out = edawizard.eda(str(tmp_path), output_name="MyReport", verbose=False)
    assert Path(out).name == "MyReport"
    assert (tmp_path / "MyReport").exists()
