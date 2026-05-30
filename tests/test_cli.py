"""Tests for the CLI entry point (python -m edawizard)."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest


def _run(*args):
    return subprocess.run(
        [sys.executable, "-m", "edawizard", *args],
        capture_output=True, text=True,
    )


def test_version():
    r = _run("--version")
    assert r.returncode == 0
    assert "EDA Wizard" in r.stdout


def test_no_args_prints_help():
    r = _run()
    assert r.returncode == 0
    assert "usage" in r.stdout.lower() or "folder" in r.stdout.lower()


def test_invalid_folder():
    r = _run("/definitely/does/not/exist")
    assert r.returncode == 1
    assert "Error" in r.stderr


def test_runs_on_csv_folder(tmp_path):
    pd.DataFrame({"x": range(20), "y": range(20)}).to_csv(
        tmp_path / "data.csv", index=False
    )
    r = _run(str(tmp_path), "--quiet")
    assert r.returncode == 0
    out_dir = Path(r.stdout.strip())
    assert out_dir.exists()
    assert (out_dir / "report.html").exists()


def test_custom_output_name(tmp_path):
    pd.DataFrame({"x": [1, 2]}).to_csv(tmp_path / "d.csv", index=False)
    r = _run(str(tmp_path), "--output", "CustomOut", "--quiet")
    assert r.returncode == 0
    assert (tmp_path / "CustomOut").exists()
