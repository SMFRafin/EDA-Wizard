"""
Core — the main eda() entry-point that orchestrates the full pipeline:
  detect → analyze → visualize → report
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional
import webbrowser 
from .detector import detect_files
from .analyzer import analyze_tabular
from .visualizer import generate_charts
from .media_analyzer import (
    analyze_video_files,
    analyze_audio_files,
    analyze_image_files,
    missing_deps_report,
)
from .media_visualizer import generate_media_charts
from .reporter import generate_report
from .utils import (
    print_banner, print_step, print_ok, print_warn,
    human_bytes, elapsed_str, slugify,
)


def eda(
    folder_path: str,
    output_name: str = "EDA_Wizard_Output",
    max_rows: int = 50_000,
    verbose: bool = True,
) -> str:
    """
    Run automated EDA on every supported file inside *folder_path*.

    Supported file types
    --------------------
    Tabular : CSV, TSV, Excel, JSON, Parquet, Feather, Pickle
    Video   : MP4, AVI, MKV, MOV, WMV, FLV, WebM, MPEG, 3GP …
    Audio   : MP3, WAV, FLAC, AAC, OGG, M4A, WMA, OPUS, AIFF …
    Image   : PNG, JPG, JPEG, WebP, TIFF, BMP, GIF

    Parameters
    ----------
    folder_path : str
        Root directory to scan (recursively).
    output_name : str
        Output folder name created inside *folder_path* (default: "EDA_Wizard_Output").
    max_rows : int
        Row limit for tabular files to keep analysis fast (default: 50,000).
        Set to 0 or None to disable sampling.
    verbose : bool
        Print progress to console (default: True).

    Returns
    -------
    str
        Absolute path to the generated output folder.

    Examples
    --------
    >>> import edawizard
    >>> edawizard.eda("/path/to/my/data")
    >>> edawizard.eda("/path/to/videos", verbose=False)
    """
    start = time.time()

    # ── Validate input ────────────────────────────────────────────────────────
    folder = Path(folder_path).resolve()
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    if not folder.is_dir():
        raise ValueError(f"Not a directory: {folder_path}")

    output_dir = folder / output_name
    output_dir.mkdir(exist_ok=True)

    if verbose:
        print_banner()
        print(f"  Source : {folder}")
        print(f"  Output : {output_dir}\n")

    # ── Dependency hints ──────────────────────────────────────────────────────
    if verbose:
        deps = missing_deps_report()
        missing = [name for name, ok in deps.items() if not ok]
        if missing:
            print_warn("Some optional deps are missing — partial metadata only:")
            for m in missing:
                print(f"       pip install {m.split('(')[0].strip()}")
            print()

    # ── File detection ────────────────────────────────────────────────────────
    if verbose:
        print_step("Scanning folder…")
    detected = detect_files(folder, output_name)

    n_tab   = len(detected["tabular"])
    n_vid   = len(detected["video"])
    n_aud   = len(detected["audio"])
    n_img   = len(detected["image"])
    n_total = n_tab + n_vid + n_aud + n_img

    if n_total == 0:
        print_warn("No supported files found. Nothing to analyse.")
        return str(output_dir)

    if verbose:
        parts = []
        if n_tab: parts.append(f"{n_tab} tabular")
        if n_vid: parts.append(f"{n_vid} video")
        if n_aud: parts.append(f"{n_aud} audio")
        if n_img: parts.append(f"{n_img} image")
        print_ok(f"Found: {', '.join(parts)}\n")

    # ── Tabular analysis ──────────────────────────────────────────────────────
    tabular_results = []
    if n_tab:
        if verbose:
            print_step(f"Analysing {n_tab} tabular file(s)…")
        for i, filepath in enumerate(detected["tabular"], 1):
            rel = filepath.relative_to(folder)
            if verbose:
                print(f"    [{i}/{n_tab}] {rel}", end=" ", flush=True)
            analysis = analyze_tabular(filepath, max_rows=max_rows if max_rows and max_rows > 0 else None)
            if analysis is None:
                if verbose: print("  skipped (unreadable)")
                continue
            charts_dir = output_dir / slugify(filepath.stem) / "charts"
            charts = generate_charts(analysis,save_dir=charts_dir)
            tabular_results.append({
                "filepath": filepath,
                "rel_name": str(rel),
                "stem": filepath.stem,
                "analysis": analysis,
                "charts": charts,
            })
            if verbose:
                rows  = analysis.get("n_rows", 0)
                cols  = analysis.get("n_cols", 0)
                miss  = analysis.get("missing_overall_pct", 0)
                print(f"ok  ({rows:,} rows x {cols} cols, {miss:.1f}% missing)")
        if verbose: print()

    # ── Media analysis ────────────────────────────────────────────────────────
    media_results = []

    def _run_media(paths, label, analyzer_fn):
        if not paths:
            return
        if verbose:
            print_step(f"Analysing {len(paths)} {label} file(s)…")
        analysis = analyzer_fn(paths, root=folder)
        if analysis is None:
            return
        # Reuse tabular charts on the aggregated metadata DataFrame
        charts = generate_charts(analysis,save_dir=output_dir / f"{label}_charts")
        # Add media-specific charts
        media_charts = generate_media_charts(analysis)
        media_results.append({
            "paths": paths,
            "analysis": analysis,
            "charts": charts,
            "media_charts": media_charts,
        })
        if verbose:
            agg = analysis.get("aggregate", {})
            size_mb = agg.get("total_size_mb", 0)
            print_ok(f"{label.title()}: {len(paths)} files, {size_mb:.1f} MB total\n")

    _run_media(detected["video"], "video", analyze_video_files)
    _run_media(detected["audio"], "audio", analyze_audio_files)
    _run_media(detected["image"], "image", analyze_image_files)

    # ── Report generation ────────────────────────────────────────────────────
    if verbose:
        print_step("Generating report…")

    report_path = generate_report(
        results=tabular_results,
        media_results=media_results,
        output_dir=output_dir,
        folder=folder,
        start_time=start,
    )

    elapsed = time.time() - start
    if verbose:
        print_ok(f"Done in {elapsed_str(elapsed)}")
        print(f"\n  Report  -> {report_path}")
        print(f"  Outputs -> {output_dir}\n")
        print("Opening report in browser…")
        webbrowser.open(report_path.as_uri())
        
    return str(output_dir)
