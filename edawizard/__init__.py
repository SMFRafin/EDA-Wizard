"""
EDA Wizard — Zero-config Automated Exploratory Data Analysis
--------------------------------------------------------
Usage:
    import edawizard
    edawizard.eda("path/to/any/folder")

Output:
    EDA_Wirzard_Output/ folder inside your target directory containing:
      - report.html        (self-contained interactive report)
      - summary.csv        (all-files overview)
      - <file>/ folders    (per-file CSVs: stats, missing, correlation, value counts)
"""

from .core import eda

__version__ = "0.1.0"
__author__ = "SMFRafin"
__license__ = "MIT"
__all__ = ["eda"]
