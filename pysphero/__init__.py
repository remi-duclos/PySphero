"""PySphero — Automated size distribution analysis for spherical particles."""

from __future__ import annotations

from pathlib import Path

__version__ = "0.2.1"


def get_asset_path(filename: str) -> Path:
    """Return the absolute path to a packaged static asset inside pysphero/assets/."""
    return Path(__file__).resolve().parent / "assets" / filename
