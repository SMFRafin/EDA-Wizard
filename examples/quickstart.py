"""
EDA_Wizard quickstart examples.
Run from the project root: python examples/quickstart.py
"""

import edawizard

# ── Example 1: Tabular data folder ───────────────────────────────────────────
# Works with CSVs, Excel, JSON, Parquet — anything in the folder.
# edawizard.eda("path/to/tabular/data")

# ── Example 2: Video dataset ──────────────────────────────────────────────────
# Has a folder of .mp4 / .avi files?
# EDA_Wizard extracts FPS, resolution, duration, codec, bitrate for every file,
# then generates aggregate charts + metadata.csv.
# edawizard.eda("path/to/video/dataset")

# ── Example 3: Audio dataset ─────────────────────────────────────────────────
# MP3, WAV, FLAC, AAC … → sample rate (Hz), channels, bitrate, duration charts.
# edawizard.eda("path/to/audio/dataset")

# ── Example 4: Mixed folder ───────────────────────────────────────────────────
# A real-world project folder with CSVs, images, audio, video all together?
# EDA_Wizard handles each type in its own section of the report.
# edawizard.eda("path/to/mixed/project")

# ── Example 5: Large tabular file (with sampling) ─────────────────────────────
# Default max_rows=50_000 keeps analysis fast on huge CSVs.
# Set max_rows=0 to analyse everything (slower).
# edawizard.eda("path/to/big/data", max_rows=0)

# ── Example 6: Custom output folder name ──────────────────────────────────────
# edawizard.eda("path/to/data", output_name="my_eda_results")

# ── Demo: generate synthetic data and run EDA on it ───────────────────────────
if __name__ == "__main__":
    import os
    import tempfile
    import pandas as pd
    import numpy as np

    print("Generating synthetic demo data…")
    tmp = tempfile.mkdtemp()

    # Tabular: sales data
    np.random.seed(42)
    n = 500
    sales = pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=n, freq="D"),
        "revenue": np.random.lognormal(10, 1, n),
        "units": np.random.poisson(50, n),
        "region": np.random.choice(["North", "South", "East", "West"], n),
        "category": np.random.choice(["Electronics", "Clothing", "Food", "Books"], n),
        "discount_pct": np.random.uniform(0, 30, n),
        "returned": np.random.choice([True, False], n, p=[0.05, 0.95]),
    })
    # Add some missing values
    sales.loc[np.random.choice(n, 30), "discount_pct"] = np.nan
    sales.to_csv(os.path.join(tmp, "sales.csv"), index=False)

    # Tabular: customer data
    customers = pd.DataFrame({
        "customer_id": range(200),
        "age": np.random.randint(18, 75, 200),
        "spend_usd": np.random.exponential(150, 200),
        "country": np.random.choice(["BD", "US", "UK", "IN", "DE"], 200),
        "segment": np.random.choice(["Premium", "Standard", "Basic"], 200),
        "churn": np.random.choice([0, 1], 200, p=[0.8, 0.2]),
    })
    customers.to_csv(os.path.join(tmp, "customers.csv"), index=False)

    print(f"Demo data written to: {tmp}")
    print("Running EDA-Wizard…\n")
    out = edawizard.eda(tmp, verbose=True)
    print(f"\nOpen the report: {out}/report.html")
