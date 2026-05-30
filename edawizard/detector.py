"""
File detection — scans a root folder and categorizes every file by type.
Ignores the EDA-Wizard output folder itself and hidden directories.
"""

from pathlib import Path
from typing import Dict, List


# ── Supported extensions ─────────────────────────────────────────────────────

TABULAR_EXTS = {
    ".csv", ".tsv", ".xlsx", ".xls",
    ".json", ".parquet", ".feather", ".pkl", ".pickle",
}

TEXT_EXTS = {".txt", ".md", ".log", ".rst"}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tiff", ".tif"}

VIDEO_EXTS = {
    ".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv",
    ".webm", ".m4v", ".mpeg", ".mpg", ".3gp", ".ts", ".mts",
}

AUDIO_EXTS = {
    ".mp3", ".wav", ".flac", ".aac", ".ogg", ".m4a",
    ".wma", ".opus", ".aiff", ".aif", ".alac",
}

# Extensions we recognise but skip silently
SKIP_EXTS = {
    ".py", ".ipynb", ".sh", ".bat", ".html", ".css", ".js",
    ".zip", ".tar", ".gz", ".rar", ".7z",
    ".pdf", ".docx", ".pptx",
    ".gitignore", ".env", "",
}


def detect_files(folder: Path, output_name: str = "EDA_Wizard_Output") -> Dict[str, List[Path]]:
    """
    Recursively scan *folder* and group files by category.

    Returns
    -------
    dict with keys: 'tabular', 'text', 'image', 'video', 'audio', 'unknown'
    """
    result: Dict[str, List[Path]] = {
        "tabular": [],
        "text": [],
        "image": [],
        "video": [],
        "audio": [],
        "unknown": [],
    }

    output_dir = folder / output_name

    for path in sorted(folder.rglob("*")):
        if path.is_dir():
            continue
        # Skip anything inside the output folder
        try:
            path.relative_to(output_dir)
            continue
        except ValueError:
            pass
        # Skip hidden files / dirs
        if any(part.startswith(".") for part in path.parts):
            continue

        ext = path.suffix.lower()

        if ext in TABULAR_EXTS:
            result["tabular"].append(path)
        elif ext in VIDEO_EXTS:
            result["video"].append(path)
        elif ext in AUDIO_EXTS:
            result["audio"].append(path)
        elif ext in IMAGE_EXTS:
            result["image"].append(path)
        elif ext in TEXT_EXTS:
            result["text"].append(path)
        elif ext not in SKIP_EXTS:
            result["unknown"].append(path)

    return result


def file_type_label(filepath: Path) -> str:
    labels = {
        ".csv": "CSV", ".tsv": "TSV",
        ".xlsx": "Excel", ".xls": "Excel (legacy)",
        ".json": "JSON", ".parquet": "Parquet",
        ".feather": "Feather", ".pkl": "Pickle", ".pickle": "Pickle",
        ".txt": "Text", ".md": "Markdown", ".log": "Log",
        ".mp4": "MP4 Video", ".avi": "AVI Video", ".mkv": "MKV Video",
        ".mov": "MOV Video", ".wmv": "WMV Video", ".webm": "WebM Video",
        ".mp3": "MP3 Audio", ".wav": "WAV Audio", ".flac": "FLAC Audio",
        ".aac": "AAC Audio", ".ogg": "OGG Audio", ".m4a": "M4A Audio",
        ".png": "PNG Image", ".jpg": "JPEG Image", ".jpeg": "JPEG Image",
        ".tiff": "TIFF Image", ".webp": "WebP Image",
    }
    return labels.get(filepath.suffix.lower(), filepath.suffix.upper().lstrip(".") or "Unknown")
