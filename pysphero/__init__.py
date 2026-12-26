"""PySphero — Automated size distribution analysis for spherical particles."""

from __future__ import annotations

from pathlib import Path

__version__ = "0.4.0"


def get_asset_path(filename: str) -> Path:
    """Return the absolute path to a packaged static asset inside pysphero/assets/."""
    return Path(__file__).resolve().parent / "assets" / filename


def get_parameters_dir() -> Path:
    """Return (and create if needed) the default parameters/ directory for JSON profiles."""
    params_dir = Path(__file__).resolve().parent.parent / "parameters"
    params_dir.mkdir(parents=True, exist_ok=True)
    return params_dir
