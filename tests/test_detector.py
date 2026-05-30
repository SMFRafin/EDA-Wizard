"""Tests for file detection."""

from pathlib import Path
import pytest
from edawizard.detector import detect_files


def test_detects_csv(tmp_path):
    (tmp_path / "data.csv").write_text("a,b\n1,2\n")
    result = detect_files(tmp_path)
    assert len(result["tabular"]) == 1
    assert result["tabular"][0].name == "data.csv"


def test_detects_video(tmp_path):
    (tmp_path / "clip.mp4").write_bytes(b"\x00" * 16)
    result = detect_files(tmp_path)
    assert len(result["video"]) == 1


def test_detects_audio(tmp_path):
    (tmp_path / "song.mp3").write_bytes(b"\xff\xfb" + b"\x00" * 14)
    result = detect_files(tmp_path)
    assert len(result["audio"]) == 1


def test_detects_image(tmp_path):
    (tmp_path / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 8)
    result = detect_files(tmp_path)
    assert len(result["image"]) == 1


def test_excludes_output_folder(tmp_path):
    (tmp_path / "data.csv").write_text("a,b\n1,2\n")
    out = tmp_path / "EDA_Wizard_Output"
    out.mkdir()
    (out / "report.html").write_text("<html/>")
    (out / "summary.csv").write_text("type,filename\n")
    result = detect_files(tmp_path, "EDA_Wizard_Output")
    # Only the real data.csv, not files inside output
    assert all(p.parent == tmp_path for p in result["tabular"])


def test_excludes_hidden_files(tmp_path):
    (tmp_path / ".DS_Store").write_bytes(b"\x00" * 4)
    (tmp_path / "data.csv").write_text("a,b\n1,2\n")
    result = detect_files(tmp_path)
    assert len(result["tabular"]) == 1


def test_mixed_folder(tmp_path):
    (tmp_path / "data.csv").write_text("a,b\n1,2\n")
    (tmp_path / "data.json").write_text('[{"a":1}]')
    (tmp_path / "clip.mp4").write_bytes(b"\x00" * 16)
    (tmp_path / "song.mp3").write_bytes(b"\xff\xfb" + b"\x00" * 14)
    result = detect_files(tmp_path)
    assert len(result["tabular"]) == 2
    assert len(result["video"]) == 1
    assert len(result["audio"]) == 1
