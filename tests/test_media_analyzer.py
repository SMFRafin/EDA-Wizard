"""Tests for media metadata extraction and class label detection."""

from pathlib import Path
import pytest
from edawizard.media_analyzer import (
    analyze_image_files,
    analyze_audio_files,
    analyze_video_files,
    _base_meta,
)


def test_base_meta_no_root(tmp_path):
    f = tmp_path / "file.jpg"
    f.write_bytes(b"\x00")
    meta = _base_meta(f, "image", root=None)
    assert "class_label" not in meta


def test_base_meta_root_flat(tmp_path):
    """Files directly in root get no class label."""
    f = tmp_path / "file.jpg"
    f.write_bytes(b"\x00")
    meta = _base_meta(f, "image", root=tmp_path)
    assert "class_label" not in meta


def test_base_meta_root_one_level(tmp_path):
    """Files one level deep get class label from parent dir."""
    d = tmp_path / "cats"
    d.mkdir()
    f = d / "cat1.jpg"
    f.write_bytes(b"\x00")
    meta = _base_meta(f, "image", root=tmp_path)
    assert meta.get("class_label") == "cats"


def test_class_stats_detected(classified_image_folder):
    tmp_path, classes = classified_image_folder
    paths = list(tmp_path.rglob("*.jpg"))
    result = analyze_image_files(paths, root=tmp_path)
    assert result is not None
    cs = result["class_stats"]
    assert cs is not None
    assert cs["n_classes"] == 3
    assert cs["distribution"]["cats"] == 40
    assert cs["distribution"]["birds"] == 8
    assert cs["is_imbalanced"] is True   # 40/8 = 5x > 3x threshold


def test_class_stats_balanced(tmp_path):
    for cls in ["a", "b", "c"]:
        d = tmp_path / cls
        d.mkdir()
        for i in range(10):
            (d / f"f{i}.jpg").write_bytes(b"\x00")
    paths = list(tmp_path.rglob("*.jpg"))
    result = analyze_image_files(paths, root=tmp_path)
    cs = result["class_stats"]
    assert cs["is_imbalanced"] is False


def test_class_stats_none_when_flat(tmp_path):
    """No class labels when all files are in root."""
    for i in range(5):
        (tmp_path / f"img{i}.jpg").write_bytes(b"\x00")
    paths = list(tmp_path.glob("*.jpg"))
    result = analyze_image_files(paths, root=tmp_path)
    assert result["class_stats"] is None


def test_empty_paths_returns_none():
    assert analyze_image_files([]) is None
    assert analyze_audio_files([]) is None
    assert analyze_video_files([]) is None
