"""Robust microscopy image loading (RGB, Unicode Windows paths, metadata scale, safe ROI crop)."""

from __future__ import annotations

import re
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from .models import DetectionParams

SUPPORTED_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def load_image_rgb(path: str | Path) -> np.ndarray:
    """Load an image as uint8 RGB with full Unicode path support on Windows."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # Read via np.fromfile + cv.imdecode to avoid OpenCV Unicode path issues on Windows
    raw_bytes = np.fromfile(str(file_path), dtype=np.uint8)
    bgr = cv.imdecode(raw_bytes, cv.IMREAD_UNCHANGED)

    if bgr is not None:
        if bgr.dtype != np.uint8:
            # Clean min-max normalization for 16-bit microscopy TIFFs
            img_f = bgr.astype(np.float64)
            lo, hi = float(np.min(img_f)), float(np.max(img_f))
            if hi > lo:
                bgr = np.clip((img_f - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
            else:
                bgr = np.zeros_like(bgr, dtype=np.uint8)

        if bgr.ndim == 2:
            return cv.cvtColor(bgr, cv.COLOR_GRAY2RGB)
        if bgr.shape[2] == 4:
            return cv.cvtColor(bgr, cv.COLOR_BGRA2RGB)
        return cv.cvtColor(bgr, cv.COLOR_BGR2RGB)

    # Pillow fallback for exotic TIFF/BMP encodings
    with Image.open(file_path) as pil_img:
        return np.array(pil_img.convert("RGB"), dtype=np.uint8)


def _rational_to_float(val: object) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if val > 0 else None
    if isinstance(val, tuple) and len(val) == 2 and val[1]:
        res = float(val[0]) / float(val[1])
        return res if res > 0 else None
    try:
        res = float(val)
        return res if res > 0 else None
    except (TypeError, ValueError):
        return None


def extract_scale_from_metadata(path: str | Path) -> tuple[float | None, str]:
    """Attempt to read spatial calibration (nm/px) from TIFF/EXIF/ImageJ/OME metadata.

    Returns (nm_per_px, source_description) or (None, "") if no reliable scale is found.
    """
    file_path = Path(path)
    if not file_path.exists():
        return None, ""

    try:
        with Image.open(file_path) as img:
            # 1. ImageJ / OME metadata in ImageDescription (tag 270)
            tags = getattr(img, "tag_v2", None)
            if tags is not None:
                desc = str(tags.get(270, ""))
                if desc:
                    unit_match = re.search(r"unit\s*=\s*([^\s\r\n]+)", desc, re.IGNORECASE)
                    x_res = _rational_to_float(tags.get(282))  # XResolution (px / unit)
                    if unit_match and x_res:
                        unit = unit_match.group(1).strip().lower()
                        if unit in {"um", "µm", "μm", "micron", "microns", "\\u00b5m"}:
                            nm_per_px = 1000.0 / x_res
                            return nm_per_px, f"ImageJ metadata ({x_res:.4g} px/µm)"
                        if unit == "nm":
                            nm_per_px = 1.0 / x_res
                            return nm_per_px, f"ImageJ metadata ({x_res:.4g} px/nm)"
                        if unit == "mm":
                            nm_per_px = 1_000_000.0 / x_res
                            return nm_per_px, f"ImageJ metadata ({x_res:.4g} px/mm)"

                    # OME-XML PhysicalSizeX
                    ome_match = re.search(
                        r'PhysicalSizeX="([0-9.eE+-]+)"[^>]*PhysicalSizeXUnit="([^"]+)"',
                        desc,
                    )
                    if ome_match:
                        val = float(ome_match.group(1))
                        unit = ome_match.group(2).strip().lower()
                        if unit in {"µm", "μm", "um"}:
                            return val * 1000.0, f"OME-TIFF metadata ({val:.4g} µm/px)"
                        if unit == "nm":
                            return val, f"OME-TIFF metadata ({val:.4g} nm/px)"
                        if unit == "mm":
                            return val * 1_000_000.0, f"OME-TIFF metadata ({val:.4g} mm/px)"

                # 2. Standard TIFF resolution (ignore common screen defaults like 72/96/150/300 DPI)
                x_res = _rational_to_float(tags.get(282))
                res_unit = tags.get(296)  # 2 = inch, 3 = centimeter
                if x_res and res_unit == 3:
                    nm_per_px = 1e7 / x_res
                    if 0.01 <= nm_per_px <= 1e7:
                        return nm_per_px, f"TIFF XResolution ({x_res:.4g} px/cm)"
                elif x_res and res_unit == 2 and x_res not in {72.0, 96.0, 150.0, 300.0}:
                    nm_per_px = 2.54e7 / x_res
                    if 0.01 <= nm_per_px <= 1e7:
                        return nm_per_px, f"TIFF XResolution ({x_res:.4g} px/in)"

            # 3. Standard EXIF fallback
            exif = img.getexif()
            if exif:
                x_res = _rational_to_float(exif.get(282))
                res_unit = exif.get(296)
                if x_res and res_unit == 3:
                    nm_per_px = 1e7 / x_res
                    if 0.01 <= nm_per_px <= 1e7:
                        return nm_per_px, f"EXIF XResolution ({x_res:.4g} px/cm)"
    except Exception:
        return None, ""

    return None, ""


def crop_image(
    image_rgb: np.ndarray, params: DetectionParams
) -> tuple[np.ndarray, tuple[int, int, int, int], list[str]]:
    """Safely apply ROI border cropping (never produces an empty image)."""
    h, w = image_rgb.shape[:2]
    warnings: list[str] = []

    y0 = max(0, int(params.crop_top))
    y1 = max(0, h - max(0, int(params.crop_bottom)))
    x0 = max(0, int(params.crop_left))
    x1 = max(0, w - max(0, int(params.crop_right)))

    if y0 >= y1 - 10 or x0 >= x1 - 10:
        warnings.append(
            f"Invalid ROI crop for {w}x{h} px image: falling back to full image."
        )
        y0, y1, x0, x1 = 0, h, 0, w

    return image_rgb[y0:y1, x0:x1].copy(), (y0, y1, x0, x1), warnings


def list_images_in_folder(folder: str | Path, recursive: bool = False) -> list[Path]:
    """List supported image files in a directory, sorted case-insensitively."""
    root = Path(folder)
    if not root.is_dir():
        return []
    iterator = root.rglob("*") if recursive else root.iterdir()
    files = [
        p for p in iterator if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files, key=lambda p: p.name.lower())
