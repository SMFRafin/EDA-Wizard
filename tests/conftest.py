"""Shared fixtures for EDA_Wizard tests."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture()
def tmp_folder(tmp_path):
    """Return a fresh temporary directory Path."""
    return tmp_path


@pytest.fixture()
def csv_folder(tmp_path):
    """Folder with two CSV files."""
    np.random.seed(0)
    n = 200

    df1 = pd.DataFrame({
        "id": range(n),
        "score": np.random.normal(50, 15, n),
        "grade": np.random.choice(["A", "B", "C", "D"], n),
        "passed": np.random.choice([True, False], n),
    })
    df1.loc[[5, 10, 15], "score"] = np.nan   # inject missing

    df2 = pd.DataFrame({
        "x": np.random.uniform(0, 1, 100),
        "y": np.random.uniform(0, 1, 100),
        "label": np.random.choice(["cat", "dog", "bird"], 100),
    })

    df1.to_csv(tmp_path / "students.csv", index=False)
    df2.to_csv(tmp_path / "points.csv", index=False)
    return tmp_path


@pytest.fixture()
def json_folder(tmp_path):
    """Folder with three JSON shapes."""
    # Flat array
    (tmp_path / "flat.json").write_text(
        json.dumps([{"a": 1, "b": "x"}, {"a": 2, "b": "y"}])
    )
    # Single object
    (tmp_path / "config.json").write_text(
        json.dumps({"threshold": 0.5, "model": "bert", "layers": 12})
    )
    # Nested API shape
    (tmp_path / "api.json").write_text(
        json.dumps({"status": "ok", "data": [{"id": 1, "val": 10}, {"id": 2, "val": 20}]})
    )
    return tmp_path


@pytest.fixture()
def classified_image_folder(tmp_path):
    """Folder mimicking a classified image dataset (no real images needed)."""
    classes = {"cats": 40, "dogs": 40, "birds": 8}
    for cls, n in classes.items():
        d = tmp_path / cls
        d.mkdir()
        for i in range(n):
            (d / f"{cls}_{i:03d}.jpg").write_bytes(b"\xff\xd8\xff")  # minimal JPEG header
    return tmp_path, classes
