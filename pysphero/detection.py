"""Microscopy image preprocessing and sphere detection engines (sub-pixel Hough ALT & Watershed)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.morphology import disk, opening
from skimage.restoration import rolling_ball
from skimage.segmentation import watershed

from .image_io import crop_image, extract_scale_from_metadata, load_image_rgb
from .metrology import compute_metrics
from .models import DetectedParticle, DetectionParams, ImageAnalysisResult


def _make_odd(value: int, minimum: int = 3) -> int:
    v = max(minimum, int(value))
    return v if v % 2 == 1 else v + 1


def _extract_channel(roi_rgb: np.ndarray, channel: str) -> np.ndarray:
    """Extract a single 8-bit intensity channel from an RGB ROI."""
    if channel == "red":
        return roi_rgb[:, :, 0].copy()
    if channel == "green":
        return roi_rgb[:, :, 1].copy()
    if channel == "blue":
        return roi_rgb[:, :, 2].copy()
    if channel == "hsv_s":
        return cv.cvtColor(roi_rgb, cv.COLOR_RGB2HSV)[:, :, 1]
    if channel == "hsv_v":
        return cv.cvtColor(roi_rgb, cv.COLOR_RGB2HSV)[:, :, 2]
    return cv.cvtColor(roi_rgb, cv.COLOR_RGB2GRAY)


def _estimate_rolling_ball_bg(img_u8: np.ndarray, radius: int) -> np.ndarray:
    """Estimate smooth rolling-ball background with automatic downscaling for speed on large images."""
    h, w = img_u8.shape[:2]
    max_dim = max(h, w)
    if max_dim > 600:
        scale = 600.0 / float(max_dim)
        sw = max(16, int(round(w * scale)))
        sh = max(16, int(round(h * scale)))
        small = cv.resize(img_u8, (sw, sh), interpolation=cv.INTER_AREA)
        r_small = max(3, int(round(radius * scale)))
        bg_small = rolling_ball(small, radius=r_small).astype(np.float32)
        return cv.resize(bg_small, (w, h), interpolation=cv.INTER_LINEAR)
    return rolling_ball(img_u8, radius=max(3, int(radius))).astype(np.float32)


def preprocess_image(roi_rgb: np.ndarray, params: DetectionParams) -> np.ndarray:
    """Extract channel and apply configured preprocessing filters in metrologically sound order."""
    # 1. Color channel extraction
    gray = _extract_channel(roi_rgb, params.color_channel)

    # 2. Optional inversion
    if params.invert_image:
        gray = 255 - gray

    # 3. Illumination / uneven background correction (OM vignetting or SEM/TEM shading)
    bg_mode = params.background_correction
    if bg_mode != "none":
        radius = _make_odd(params.background_radius, minimum=5)
        h, w = gray.shape[:2]
        if bg_mode == "divide_gaussian":
            # Estimate smooth background at half scale on large images (4x faster, equivalent result)
            if max(h, w) > 1200 and radius >= 25:
                small = cv.resize(gray, (w // 2, h // 2), interpolation=cv.INTER_AREA)
                bg_small = cv.GaussianBlur(
                    small.astype(np.float32),
                    (_make_odd(radius // 2, 5), _make_odd(radius // 2, 5)),
                    0,
                )
                bg = cv.resize(bg_small, (w, h), interpolation=cv.INTER_LINEAR)
            else:
                bg = cv.GaussianBlur(gray.astype(np.float32), (radius, radius), 0)
            median_bg = float(np.median(bg))
            corrected = (gray.astype(np.float32) / np.maximum(bg, 1.0)) * median_bg
            gray = np.clip(corrected, 0, 255).astype(np.uint8)
        elif bg_mode == "rolling_ball_bright":
            # ImageJ-style rolling ball for brightfield (dark spheres on uneven bright background)
            inv = 255 - gray
            bg_inv = _estimate_rolling_ball_bg(inv, radius)
            corr = 255.0 - np.clip(inv.astype(np.float32) - bg_inv, 0.0, 255.0)
            gray = np.clip(corr, 0, 255).astype(np.uint8)
        elif bg_mode == "rolling_ball_dark":
            # ImageJ-style rolling ball for darkfield / SEM (bright spheres on uneven dark background)
            bg = _estimate_rolling_ball_bg(gray, radius)
            corr = np.clip(gray.astype(np.float32) - bg, 0.0, 255.0)
            gray = corr.astype(np.uint8)
        elif bg_mode == "tophat":
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (radius, radius))
            gray = cv.morphologyEx(gray, cv.MORPH_TOPHAT, kernel)
        elif bg_mode == "blackhat":
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (radius, radius))
            gray = cv.morphologyEx(gray, cv.MORPH_BLACKHAT, kernel)

    # 4. Robust percentile contrast stretching & Gamma correction
    if params.use_contrast_stretch:
        lo_p = max(0.0, min(49.0, float(params.stretch_low_pct)))
        hi_p = max(lo_p + 0.5, min(100.0, float(params.stretch_high_pct)))
        v_lo, v_hi = [float(v) for v in np.percentile(gray, [lo_p, hi_p])]
        if v_hi > v_lo + 1e-6:
            stretched = (gray.astype(np.float32) - v_lo) / (v_hi - v_lo) * 255.0
            gray = np.clip(stretched, 0, 255).astype(np.uint8)

    gamma = max(0.05, float(params.gamma))
    if abs(gamma - 1.0) > 1e-3:
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(
            np.uint8
        )
        gray = cv.LUT(gray, lut)

    # 5. Local adaptive contrast enhancement (CLAHE)
    if params.use_clahe:
        tile = max(2, int(params.clahe_tile_size))
        clip = max(0.1, float(params.clahe_clip_limit))
        clahe = cv.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
        gray = clahe.apply(gray)

    # 6. Configurable denoising (including edge-preserving Bilateral filter)
    blur = params.blur_method
    ksize = int(params.blur_ksize)
    if blur != "none" and ksize >= 3:
        k = _make_odd(ksize, minimum=3)
        if blur == "median":
            gray = cv.medianBlur(gray, k)
        elif blur == "gaussian":
            gray = cv.GaussianBlur(gray, (k, k), 0)
        elif blur == "bilateral":
            d_bilat = min(k, 15)
            sigma_c = max(1.0, float(params.bilateral_sigma_color))
            sigma_s = max(1.0, float(params.bilateral_sigma_space))
            gray = cv.bilateralFilter(gray, d=d_bilat, sigmaColor=sigma_c, sigmaSpace=sigma_s)

    # 7. Optional edge sharpening (Unsharp Mask for slightly out-of-focus spheres)
    if params.use_unsharp_mask:
        sigma = max(0.3, float(params.unsharp_radius))
        amount = max(0.0, float(params.unsharp_amount))
        if amount > 0.0:
            g_f = gray.astype(np.float32)
            blurred = cv.GaussianBlur(g_f, (0, 0), sigmaX=sigma)
            sharp = g_f + amount * (g_f - blurred)
            gray = np.clip(sharp, 0, 255).astype(np.uint8)

    return gray


def _detect_hough(
    gray: np.ndarray, params: DetectionParams
) -> tuple[list[dict[str, Any]], list[str]]:
    """Detect spheres via cv.HOUGH_GRADIENT_ALT while preserving sub-pixel float radii."""
    warnings: list[str] = []

    min_dist = max(1.0, float(params.hough_min_dist))
    dp = max(0.5, float(params.hough_dp))
    param1 = max(1.0, float(params.hough_param1))
    param2 = min(0.999, max(0.05, float(params.hough_param2)))
    min_r = max(1, int(params.min_radius_px))
    max_r = int(params.max_radius_px)
    if max_r > 0 and max_r < min_r:
        warnings.append(
            f"maxRadius ({max_r} px) < minRadius ({min_r} px): maxRadius adjusted to {min_r + 1} px."
        )
        max_r = min_r + 1

    circles = cv.HoughCircles(
        gray,
        cv.HOUGH_GRADIENT_ALT,
        dp=dp,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_r,
        maxRadius=max_r,
    )

    if circles is None or circles.size == 0:
        return [], warnings

    # Keep sub-pixel floating-point precision (no integer truncation before metrology!)
    raw: list[dict[str, Any]] = []
    for x, y, r in circles[0, :]:
        xf, yf, rf = float(x), float(y), float(r)
        if rf > 0 and math.isfinite(xf) and math.isfinite(yf) and math.isfinite(rf):
            raw.append(
                {
                    "x_px": xf,
                    "y_px": yf,
                    "radius_px": rf,
                    "circularity": None,
                    "eccentricity": None,
                }
            )
    return raw, warnings


def _detect_watershed(
    gray: np.ndarray, params: DetectionParams
) -> tuple[list[dict[str, Any]], list[str]]:
    """Thresholding + Euclidean Distance Transform + Watershed with shape filtering."""
    warnings: list[str] = []

    thresh_mode = params.ws_threshold_method
    dark = bool(params.ws_dark_objects)

    if thresh_mode == "otsu":
        flag = (cv.THRESH_BINARY_INV if dark else cv.THRESH_BINARY) + cv.THRESH_OTSU
        _, binary_u8 = cv.threshold(gray, 0, 255, flag)
    elif thresh_mode == "adaptive":
        block = _make_odd(params.ws_adaptive_block_size, minimum=3)
        flag = cv.THRESH_BINARY_INV if dark else cv.THRESH_BINARY
        binary_u8 = cv.adaptiveThreshold(
            gray,
            255,
            cv.ADAPTIVE_THRESH_GAUSSIAN_C,
            flag,
            block,
            float(params.ws_adaptive_c),
        )
    else:
        flag = cv.THRESH_BINARY_INV if dark else cv.THRESH_BINARY
        _, binary_u8 = cv.threshold(gray, int(params.ws_manual_threshold), 255, flag)

    binary = binary_u8 > 0

    # Light morphological opening + fill internal holes (e.g. bright optical reflections)
    open_r = int(params.ws_morph_open_radius)
    if open_r >= 1:
        binary = opening(binary, disk(open_r))
    binary = ndi.binary_fill_holes(binary)

    if not np.any(binary):
        return [], warnings

    # Separate touching spheres via distance transform + watershed
    distance = ndi.distance_transform_edt(binary)
    min_dist = max(1, int(params.ws_min_distance))
    coords = peak_local_max(distance, min_distance=min_dist, labels=binary.astype(np.int32))

    if coords.size == 0:
        return [], warnings

    markers_mask = np.zeros(distance.shape, dtype=bool)
    markers_mask[tuple(coords.T)] = True
    markers, _ = ndi.label(markers_mask)
    labels = watershed(-distance, markers, mask=binary)

    min_r = max(1.0, float(params.min_radius_px))
    max_r = float(params.max_radius_px) if int(params.max_radius_px) > 0 else float("inf")
    if max_r < min_r:
        warnings.append(
            f"maxRadius ({int(max_r)} px) < minRadius ({int(min_r)} px): maxRadius adjusted."
        )
        max_r = min_r + 1.0

    min_circ = float(params.ws_min_circularity)
    max_ecc = float(params.ws_max_eccentricity)

    raw: list[dict[str, Any]] = []
    for prop in regionprops(labels):
        area = float(prop.area)
        if area <= 0:
            continue
        radius = math.sqrt(area / math.pi)
        if radius < min_r or radius > max_r:
            continue

        perim = float(prop.perimeter)
        if perim <= 1e-6:
            continue
        circularity = min(1.0, (4.0 * math.pi * area) / (perim * perim))
        eccentricity = float(prop.eccentricity)

        if circularity < min_circ or eccentricity > max_ecc:
            continue

        cy, cx = prop.centroid
        raw.append(
            {
                "x_px": float(cx),
                "y_px": float(cy),
                "radius_px": radius,
                "circularity": circularity,
                "eccentricity": eccentricity,
            }
        )

    return raw, warnings


def _compute_circle_contrast(gray: np.ndarray, x: float, y: float, r: float) -> float:
    """Compute local intensity contrast |mean(inner disk) - mean(outer ring)|."""
    h, w = gray.shape[:2]
    r_out = max(r * 1.45, r + 2.5)
    r_ring_in = max(r * 1.05, r + 0.5)
    r_disk = max(0.7 * r, 0.8)

    x0 = max(0, int(math.floor(x - r_out)))
    x1 = min(w, int(math.ceil(x + r_out)) + 1)
    y0 = max(0, int(math.floor(y - r_out)))
    y1 = min(h, int(math.ceil(y + r_out)) + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0

    patch = gray[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist2 = (xx - x) ** 2 + (yy - y) ** 2

    inner_mask = dist2 <= r_disk * r_disk
    ring_mask = (dist2 >= r_ring_in * r_ring_in) & (dist2 <= r_out * r_out)

    if not np.any(inner_mask) or not np.any(ring_mask):
        return 0.0

    inner_mean = float(np.mean(patch[inner_mask]))
    ring_mean = float(np.mean(patch[ring_mask]))
    return abs(inner_mean - ring_mean)


def _circle_overlap_ratio(
    x1: float, y1: float, r1: float, x2: float, y2: float, r2: float
) -> float:
    """Intersection area ratio normalized by the smaller circle area (0..1)."""
    d = math.hypot(x1 - x2, y1 - y2)
    if d >= r1 + r2:
        return 0.0
    r_min = min(r1, r2)
    if r_min <= 0:
        return 0.0
    if d <= abs(r1 - r2):
        return 1.0

    cos1 = max(-1.0, min(1.0, (d * d + r1 * r1 - r2 * r2) / (2.0 * d * r1)))
    cos2 = max(-1.0, min(1.0, (d * d + r2 * r2 - r1 * r1) / (2.0 * d * r2)))
    part1 = r1 * r1 * math.acos(cos1)
    part2 = r2 * r2 * math.acos(cos2)
    radicand = max(
        0.0, (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)
    )
    inter_area = part1 + part2 - 0.5 * math.sqrt(radicand)
    return min(1.0, max(0.0, inter_area / (math.pi * r_min * r_min)))


def _suppress_overlaps(
    detections: list[dict[str, Any]], max_overlap: float
) -> list[dict[str, Any]]:
    """Geometric non-maximum suppression to eliminate concentric or heavily overlapping circles."""
    if max_overlap >= 0.999 or len(detections) <= 1:
        return detections

    ordered = sorted(
        detections,
        key=lambda d: (
            d.get("contrast") or 0.0,
            d.get("circularity") or 0.0,
            d["radius_px"],
        ),
        reverse=True,
    )

    kept: list[dict[str, Any]] = []
    for cand in ordered:
        cx, cy, cr = cand["x_px"], cand["y_px"], cand["radius_px"]
        is_duplicate = False
        for k in kept:
            kr = k["radius_px"]
            r_sum = cr + kr
            # Fast bounding-box pre-check before trigonometric intersection
            if abs(cx - k["x_px"]) >= r_sum or abs(cy - k["y_px"]) >= r_sum:
                continue
            if _circle_overlap_ratio(cx, cy, cr, k["x_px"], k["y_px"], kr) > max_overlap:
                is_duplicate = True
                break
        if not is_duplicate:
            kept.append(cand)
    return kept


def is_touching_border(
    x: float, y: float, r: float, width: int, height: int, margin: int
) -> bool:
    """Return True if a sphere touches or extends beyond the ROI frame boundary."""
    m = max(0, int(margin))
    return (
        (x - r) <= m
        or (y - r) <= m
        or (x + r) >= (width - m)
        or (y + r) >= (height - m)
    )


def analyze_image_array(
    image_rgb: np.ndarray,
    params: DetectionParams,
    image_path: str = "",
    image_name: str = "image",
    metadata_scale: float | None = None,
    metadata_info: str = "",
) -> tuple[ImageAnalysisResult, np.ndarray, np.ndarray]:
    """Run the complete analysis pipeline on an in-memory RGB image.

    Returns (ImageAnalysisResult, roi_rgb, preprocessed_gray).
    """
    orig_h, orig_w = image_rgb.shape[:2]
    roi_rgb, roi_bounds, warnings = crop_image(image_rgb, params)
    roi_h, roi_w = roi_rgb.shape[:2]

    gray = preprocess_image(roi_rgb, params)

    if params.detector == "watershed":
        raw_dets, det_warnings = _detect_watershed(gray, params)
    else:
        raw_dets, det_warnings = _detect_hough(gray, params)
    warnings.extend(det_warnings)

    # Compute local contrast only when filter is enabled or particle count is moderate
    min_contrast = max(0.0, float(params.min_contrast))
    need_contrast = min_contrast > 0.0 or len(raw_dets) <= 250
    filtered: list[dict[str, Any]] = []
    if need_contrast:
        for det in raw_dets:
            c_val = _compute_circle_contrast(gray, det["x_px"], det["y_px"], det["radius_px"])
            det["contrast"] = c_val
            if min_contrast > 0.0 and c_val < min_contrast:
                continue
            filtered.append(det)
    else:
        for det in raw_dets:
            det["contrast"] = None
            filtered.append(det)

    # Suppress concentric or heavily overlapping duplicate detections
    filtered = _suppress_overlaps(filtered, float(params.nms_max_overlap))

    # Build DetectedParticle objects and flag border-touching spheres
    scale = max(1e-6, float(params.scale_nm_per_px))
    particles: list[DetectedParticle] = []
    for idx, det in enumerate(filtered, start=1):
        r_px = float(det["radius_px"])
        d_um = 2.0 * r_px * scale / 1000.0
        border = is_touching_border(
            det["x_px"], det["y_px"], r_px, roi_w, roi_h, params.border_margin_px
        )
        particles.append(
            DetectedParticle(
                id=idx,
                x_px=float(det["x_px"]),
                y_px=float(det["y_px"]),
                radius_px=r_px,
                diameter_um=d_um,
                circularity=det["circularity"],
                eccentricity=det["eccentricity"],
                contrast=det["contrast"],
                excluded_border=border,
                source="auto",
                image_name=image_name,
            )
        )

    metrics = compute_metrics(
        particles=particles,
        exclude_border=params.exclude_border,
        min_sample_warning=params.min_sample_warning,
    )

    result = ImageAnalysisResult(
        image_path=image_path,
        image_name=image_name,
        original_shape=(orig_h, orig_w),
        roi_bounds=roi_bounds,
        particles=particles,
        metrics=metrics,
        params=DetectionParams.from_dict(params.to_dict()),
        metadata_scale_nm_per_px=metadata_scale,
        metadata_scale_info=metadata_info,
        warnings=warnings,
    )
    return result, roi_rgb, gray


def analyze_image_file(
    path: str, params: DetectionParams
) -> tuple[ImageAnalysisResult, np.ndarray, np.ndarray]:
    """Load an image file from disk and run the full analysis pipeline."""
    file_path = Path(path)
    img_rgb = load_image_rgb(file_path)
    meta_scale, meta_info = extract_scale_from_metadata(file_path)
    return analyze_image_array(
        image_rgb=img_rgb,
        params=params,
        image_path=str(file_path),
        image_name=file_path.stem,
        metadata_scale=meta_scale,
        metadata_info=meta_info,
    )
