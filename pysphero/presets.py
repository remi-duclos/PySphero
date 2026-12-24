"""Persistent management of microscope spatial calibration presets (nm/pixel, OM/SEM/TEM)."""

from __future__ import annotations

import json
from pathlib import Path

from .models import ScalePreset

DEFAULT_PRESETS: list[ScalePreset] = [
    ScalePreset(
        name="Default (694.17 nm/px)",
        nm_per_px=694.17,
        description="Default calibration scale",
    ),
    ScalePreset(
        name="OM 10x (example)",
        nm_per_px=694.17,
        description="Calibrate with a stage micrometer",
    ),
    ScalePreset(
        name="OM 20x (example)",
        nm_per_px=347.09,
        description="Calibrate with a stage micrometer",
    ),
    ScalePreset(
        name="SEM 500x (example)",
        nm_per_px=250.0,
        description="Calibrate from SEM scale bar or metadata",
    ),
    ScalePreset(
        name="SEM 2000x (example)",
        nm_per_px=62.5,
        description="Calibrate from SEM scale bar or metadata",
    ),
    ScalePreset(
        name="TEM 50kx (example)",
        nm_per_px=2.0,
        description="Calibrate from TEM scale bar or metadata",
    ),
]


def default_presets_path() -> Path:
    return Path.home() / ".pysphero_presets.json"


def load_presets(path: Path | None = None) -> list[ScalePreset]:
    target = path or default_presets_path()
    if not target.exists():
        return list(DEFAULT_PRESETS)
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        presets = [ScalePreset.from_dict(item) for item in raw]
        return presets if presets else list(DEFAULT_PRESETS)
    except Exception:
        return list(DEFAULT_PRESETS)


def save_presets(presets: list[ScalePreset], path: Path | None = None) -> Path:
    target = path or default_presets_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [p.to_dict() for p in presets]
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target
