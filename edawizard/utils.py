"""Utility helpers for EDA_Wizard."""

import re
import time


BANNER = r"""
  ███████╗██████╗  █████╗     ██╗    ██╗██╗███████╗ █████╗ ██████╗ ██████╗
  ██╔════╝██╔══██╗██╔══██╗    ██║    ██║██║╚══███╔╝██╔══██╗██╔══██╗██╔══██╗
  █████╗  ██║  ██║███████║    ██║ █╗ ██║██║  ███╔╝ ███████║██████╔╝██║  ██║
  ██╔══╝  ██║  ██║██╔══██║    ██║███╗██║██║ ███╔╝  ██╔══██║██╔══██╗██║  ██║
  ███████╗██████╔╝██║  ██║    ╚███╔███╔╝██║███████╗██║  ██║██║  ██║██████╔╝
  ╚══════╝╚═════╝ ╚═╝  ╚═╝     ╚══╝╚══╝ ╚═╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═════╝
  Automated Exploratory Data Analysis v0.1.0
"""


def print_banner() -> None:
    print("\033[96m" + BANNER + "\033[0m")


def print_step(msg: str) -> None:
    print(f"  \033[93m→\033[0m {msg}")


def print_ok(msg: str) -> None:
    print(f"  \033[92m✓\033[0m {msg}")


def print_warn(msg: str) -> None:
    print(f"  \033[91m⚠\033[0m {msg}")


def slugify(name: str) -> str:
    """Convert a filename stem to a safe directory name."""
    name = re.sub(r"[^\w\s-]", "", name)
    name = re.sub(r"[\s]+", "_", name)
    return name.strip("_") or "unnamed"


def human_bytes(num_bytes: float) -> str:
    """Convert bytes to human-readable string."""
    for unit in ["B", "KB", "MB", "GB"]:
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} TB"


def elapsed_str(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s}s"
