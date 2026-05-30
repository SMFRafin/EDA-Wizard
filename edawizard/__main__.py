"""
Allows running edawizard directly:
    python -m edawizard <folder>
    python -m edawizard <folder> --output MyReport --max-rows 100000 --quiet
    python -m edawizard --version
"""

from __future__ import annotations

import argparse
import sys

from . import __version__


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="edawizard",
        description="Zero-config automated EDA — pass any folder, get a full report.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m edawizard ./data
  python -m edawizard ./videos --output VideoEDA --quiet
  python -m edawizard ./dataset --max-rows 0
        """,
    )
    parser.add_argument(
        "folder",
        nargs="?",
        help="Path to the folder to analyse.",
    )
    parser.add_argument(
        "--output", "-o",
        default="EDA_Wizard_Output",
        metavar="NAME",
        help="Output folder name (default: EDA_Wizard_Output).",
    )
    parser.add_argument(
        "--max-rows", "-r",
        type=int,
        default=50_000,
        metavar="N",
        help="Max rows per tabular file (default: 50000, 0 = no limit).",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress console output.",
    )
    parser.add_argument(
        "--version", "-v",
        action="version",
        version=f"EDA Wizard {__version__}",
    )

    args = parser.parse_args()

    if args.folder is None:
        parser.print_help()
        sys.exit(0)

    from . import eda
    try:
        out = eda(
            folder_path=args.folder,
            output_name=args.output,
            max_rows=args.max_rows if args.max_rows > 0 else None,
            verbose=not args.quiet,
        )
        if args.quiet:
            print(out)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
