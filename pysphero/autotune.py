"""Physics-guided, parallelized 3-tier Auto-Tune engine (Fast / Thorough / Complete).

Optimizes preprocessing, radius bounds, detection engine (Hough ALT, EDCircles NFA,
Watershed v2), engine-specific parameters, and sub-pixel radial edge refinement using
unsupervised, ungameable quality scoring (A, C, Q) evaluated on the fixed source channel.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import cv2 as cv
import numpy as np
from scipy import ndimage as ndi

from .detection import (
    _detect_edcircles,
    _detect_hough,
    _detect_watershed,
    _extract_channel,
    _suppress_overlaps,
    is_touching_border,
    preprocess_image,
    refine_radii_subpixel,
)
from .models import DetectionParams

ProgressCallback = Callable[[int, int, str, float, float], None]  # done, total, msg, elapsed_s, eta_s
CancelCheck = Callable[[], bool]

_ENGINE_WORK_WEIGHT: dict[str, float] = {
    "edcircles": 0.50,
    "hough": 0.75,
    "watershed": 3.50,
}


@dataclass
class ImageDiagnostics:
    """Unsupervised physical diagnostics extracted from the cropped ROI source channel."""

    raw_noise_sigma: float
    shading_ratio: float
    grad_p90: float
    dark_objects: bool
    polarity_ambiguous: bool
    est_min_r: int
    est_max_r: int
    est_median_r: float
    radius_source: str


@dataclass
class AutoTuneCandidate:
    """Single evaluated Auto-Tune configuration and its physics-based scores."""

    label: str
    preproc_label: str
    detector: str
    params: DetectionParams
    count: int
    excluded_border_count: int
    alignment_a: float
    coverage_c: float
    quality_q: float
    objective: float
    elapsed_ms: float
    raw_dets: list[dict[str, Any]] | None = field(default=None, repr=False)


@dataclass
class AutoTuneResult:
    """Complete output of an Auto-Tune run, including the per-engine podium."""

    mode: str  # "fast", "thorough", "complete"
    scope: str  # "all", "hough", "edcircles", "watershed"
    diagnostics: ImageDiagnostics
    winner: AutoTuneCandidate | None
    engine_podium: list[AutoTuneCandidate] = field(default_factory=list)
    total_tested: int = 0
    elapsed_s: float = 0.0
    canceled: bool = False


class ReferenceQualityField:
    """Precomputed source-channel Gaussian-derivative field for fast (~2 ms) A/C/Q scoring."""

    def __init__(self, ref_gray: np.ndarray, n_angles: int = 36) -> None:
        self.h, self.w = ref_gray.shape[:2]
        self.n_angles = n_angles
        g_raw = ref_gray.astype(np.float32)
        lap = cv.Laplacian(g_raw, cv.CV_32F)
        self.raw_sigma = float(np.median(np.abs(lap)) * 1.4826 / math.sqrt(6.0))
        sigma_g = 1.0
        self.g_sm = cv.GaussianBlur(g_raw, (0, 0), sigmaX=sigma_g)
        self.noise_sigma = max(1.0, self.raw_sigma / (2.0 * math.sqrt(math.pi) * sigma_g))
        self.edge_thresh = max(4.0, 2.0 * self.noise_sigma)

        self.gx = cv.Scharr(self.g_sm, cv.CV_32F, 1, 0) / 16.0
        self.gy = cv.Scharr(self.g_sm, cv.CV_32F, 0, 1) / 16.0
        self.gmag = np.hypot(self.gx, self.gy)

        angles = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)
        self.cos_a = np.cos(angles)[None, :]
        self.sin_a = np.sin(angles)[None, :]

    def score_individual(
        self, detections: list[dict[str, Any]]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return per-circle (A, C, q) arrays for the given detections."""
        if not detections or self.h < 4 or self.w < 4:
            empty = np.array([], dtype=np.float64)
            return empty, empty, empty

        cx = np.array([float(d["x_px"]) for d in detections], dtype=np.float64)[:, None]
        cy = np.array([float(d["y_px"]) for d in detections], dtype=np.float64)[:, None]
        rad = np.array([float(d["radius_px"]) for d in detections], dtype=np.float64)[:, None]

        px = np.rint(cx + rad * self.cos_a).astype(np.int32)
        py = np.rint(cy + rad * self.sin_a).astype(np.int32)
        valid = (px >= 0) & (px < self.w) & (py >= 0) & (py < self.h)
        valid_counts = np.sum(valid, axis=1)
        keep = valid_counts >= (self.n_angles // 2)
        if not np.any(keep):
            empty = np.array([], dtype=np.float64)
            return empty, empty, empty

        px_c = np.clip(px[keep], 0, self.w - 1)
        py_c = np.clip(py[keep], 0, self.h - 1)
        valid_k = valid[keep]
        valid_f = valid_k.astype(np.float64)
        cnt = valid_counts[keep].astype(np.float64)

        gxv = self.gx[py_c, px_c]
        gyv = self.gy[py_c, px_c]
        gmv = self.gmag[py_c, px_c]

        dot = (gxv * self.cos_a + gyv * self.sin_a) / (gmv + 1e-6)
        a_arr = np.abs(np.sum(dot * valid_f, axis=1) / cnt)
        c_arr = np.sum((gmv >= self.edge_thresh) & valid_k, axis=1) / cnt

        cx_k, cy_k, rad_k = cx[keep], cy[keep], rad[keep]
        r_in1 = np.maximum(0.5, 0.35 * rad_k)
        r_in2 = np.maximum(0.8, 0.65 * rad_k)
        r_out = np.maximum(rad_k + 2.0, 1.25 * rad_k)

        def _ring_mean(rr: np.ndarray) -> np.ndarray:
            rx = np.rint(cx_k + rr * self.cos_a).astype(np.int32)
            ry = np.rint(cy_k + rr * self.sin_a).astype(np.int32)
            rv = (rx >= 0) & (rx < self.w) & (ry >= 0) & (ry < self.h)
            r_cnt = np.maximum(1.0, np.sum(rv, axis=1).astype(np.float64))
            vals = self.g_sm[np.clip(ry, 0, self.h - 1), np.clip(rx, 0, self.w - 1)]
            return np.sum(vals * rv, axis=1) / r_cnt

        inner_mean = 0.5 * (_ring_mean(r_in1) + _ring_mean(r_in2))
        outer_mean = _ring_mean(r_out)
        snr_arr = np.abs(inner_mean - outer_mean) / (self.noise_sigma + 1e-6)
        q_arr = a_arr * c_arr * np.tanh(snr_arr / 3.0)
        return a_arr, c_arr, q_arr

    def score_detections(
        self,
        detections: list[dict[str, Any]],
        exclude_border: bool = True,
        border_margin_px: int = 2,
    ) -> tuple[int, int, float, float, float, float]:
        """Return (valid_count, border_count, mean_A, mean_C, score_Q, guarded_objective)."""
        if not detections:
            return 0, 0, 0.0, 0.0, 0.0, -1e9

        active: list[dict[str, Any]] = []
        border_count = 0
        for det in detections:
            is_b = is_touching_border(
                det["x_px"], det["y_px"], det["radius_px"], self.w, self.h, border_margin_px
            )
            if is_b:
                border_count += 1
            if not (exclude_border and is_b):
                active.append(det)

        if not active:
            return 0, border_count, 0.0, 0.0, 0.0, -1e9

        a_arr, c_arr, q_arr = self.score_individual(active)
        if q_arr.size == 0:
            return len(active), border_count, 0.0, 0.0, 0.0, -1e9

        mean_a = float(np.mean(a_arr))
        mean_c = float(np.mean(c_arr))
        q_thr = 0.25
        good_sum = float(np.sum(q_arr[q_arr >= q_thr]))
        weak_pen = float(np.sum(q_thr - q_arr[q_arr < q_thr]))
        score_q = good_sum - 1.5 * weak_pen

        # Soft precision guard: pure Q maximization for clean detections (A >= 0.72, C >= 0.70),
        # with smooth quadratic taper below 0.72/0.70 so over-splitting (high N, low A) can never win.
        objective = score_q
        if score_q > 0.0 and (mean_a < 0.72 or mean_c < 0.70):
            taper_a = min(1.0, mean_a / 0.72) ** 3
            taper_c = min(1.0, mean_c / 0.70) ** 3
            objective = score_q * taper_a * taper_c
        if mean_a < 0.55 or mean_c < 0.55:
            deficit = max(0.0, 0.55 - mean_a) + max(0.0, 0.55 - mean_c)
            objective = min(objective * 0.25, objective - 50.0 * deficit - 100.0)

        return len(active), border_count, mean_a, mean_c, score_q, objective


def estimate_autotune_seconds(
    roi_shape: tuple[int, int], mode: str = "thorough", scope: str = "all"
) -> tuple[float, float]:
    """Return a realistic (min_s, max_s) wall-clock estimate calibrated on real 3-5 MP micrographs."""
    h, w = int(roi_shape[0]), int(roi_shape[1])
    mpix = max(0.15, (h * w) / 1_000_000.0)
    scale = (mpix / 5.0) ** 0.85
    n_engines = 3 if scope == "all" else 1
    eng_factor = 1.0 if n_engines == 3 else 0.42

    if mode == "fast":
        lo, hi = 4.0, 9.0
    elif mode == "complete":
        lo, hi = 140.0, 360.0
    else:
        lo, hi = 75.0, 120.0

    est_lo = max(0.5, lo * scale * eng_factor)
    est_hi = max(est_lo + 1.0, hi * scale * eng_factor)
    return round(est_lo, 1), round(est_hi, 1)


def _clone_params(base: DetectionParams, **overrides: Any) -> DetectionParams:
    d = base.to_dict()
    d.update(overrides)
    return DetectionParams.from_dict(d)


def _edcircles_available() -> bool:
    return bool(hasattr(cv, "ximgproc") and hasattr(cv.ximgproc, "createEdgeDrawing"))


def diagnose_image(
    roi_rgb: np.ndarray,
    base_params: DetectionParams,
    ref_field: ReferenceQualityField,
    keep_radius_bounds: bool = False,
) -> ImageDiagnostics:
    """Measure noise, shading, polarity, and characteristic sphere radius range."""
    ref_gray = _extract_channel(roi_rgb, base_params.color_channel)
    h, w = ref_gray.shape[:2]

    # 1. Illumination shading ratio (measured at 1/4 scale for speed)
    sw, sh = max(32, w // 4), max(32, h // 4)
    small = cv.resize(ref_gray, (sw, sh), interpolation=cv.INTER_AREA).astype(np.float32)
    k_bg = max(15, (min(sw, sh) // 6) | 1)
    bg_est = cv.GaussianBlur(small, (k_bg, k_bg), 0)
    dyn_range = max(1.0, float(np.percentile(small, 95) - np.percentile(small, 5)))
    shading_ratio = float(np.percentile(bg_est, 92) - np.percentile(bg_est, 8)) / dyn_range

    # 2. Typical strong gradient magnitude (90th percentile of non-tiny gradients)
    grad_p90 = float(np.percentile(ref_field.gmag, 90))

    # 3. Object polarity (dark objects on bright background vs bright on dark)
    otsu_thr, _ = cv.threshold(ref_gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    median_val = float(np.median(ref_gray))
    frac_bright = float(np.mean(ref_gray > otsu_thr))
    # Brightfield OM/TEM: background is bright (median > otsu or >55% bright pixels)
    dark_objects = (median_val > float(otsu_thr)) or (frac_bright >= 0.56)
    polarity_ambiguous = abs(frac_bright - 0.50) < 0.14

    # 4. Characteristic sphere radius range [min_r, max_r]
    max_allowed_r = max(12, min(h, w) // 5)
    if keep_radius_bounds:
        est_min = max(2, int(base_params.min_radius_px))
        est_max = int(base_params.max_radius_px) if int(base_params.max_radius_px) > 0 else max_allowed_r
        if est_max <= est_min:
            est_max = est_min + 10
        est_med = 0.5 * (est_min + est_max)
        return ImageDiagnostics(
            raw_noise_sigma=ref_field.raw_sigma,
            shading_ratio=shading_ratio,
            grad_p90=grad_p90,
            dark_objects=dark_objects,
            polarity_ambiguous=polarity_ambiguous,
            est_min_r=est_min,
            est_max_r=est_max,
            est_median_r=est_med,
            radius_source="locked by user",
        )

    probe_radii: list[float] = []
    radius_source = "EDCircles probe"

    # Probe A: Fast scale-free EDCircles over wide bounds
    if _edcircles_available():
        probe_gray = (
            cv.bilateralFilter(ref_gray, 7, max(20.0, ref_field.raw_sigma * 1.4), 5.0)
            if ref_field.raw_sigma >= 12.0
            else cv.medianBlur(ref_gray, 3)
        )
        p_probe = _clone_params(
            base_params,
            detector="edcircles",
            min_radius_px=3,
            max_radius_px=max_allowed_r,
            ed_pf_mode=False,
            ed_gradient_threshold=20,
            ed_anchor_threshold=4,
            ed_nfa_validation=True,
            ed_min_aspect_ratio=0.75,
        )
        raw_ed, _ = _detect_edcircles(probe_gray, p_probe)
        if raw_ed:
            raw_ed = _suppress_overlaps(raw_ed, 0.35)
            _, _, q_arr = ref_field.score_individual(raw_ed)
            # Keep only physically well-supported spheres to estimate true size distribution
            good_r = [
                float(det["radius_px"])
                for det, qv in zip(raw_ed, q_arr)
                if qv >= 0.35
            ]
            if len(good_r) >= 8:
                probe_radii = good_r
            elif len(raw_ed) >= 8:
                probe_radii = [float(det["radius_px"]) for det in raw_ed]

    # Probe B: Fallback EDT peak heights on Otsu foreground if EDCircles found too few spheres
    if len(probe_radii) < 8:
        radius_source = "EDT fallback probe"
        sm = cv.medianBlur(ref_gray, 5)
        flag = (cv.THRESH_BINARY_INV if dark_objects else cv.THRESH_BINARY) + cv.THRESH_OTSU
        _, bin_u8 = cv.threshold(sm, 0, 255, flag)
        binary = ndi.binary_fill_holes(bin_u8 > 0)
        if np.any(binary):
            dist = ndi.distance_transform_edt(binary)
            max_filt = ndi.maximum_filter(dist, size=7)
            peaks = (dist == max_filt) & (dist >= 3.0) & (dist <= max_allowed_r)
            vals = dist[peaks]
            if vals.size >= 3:
                probe_radii = [float(v) for v in vals]

    if probe_radii:
        arr_r = np.asarray(probe_radii, dtype=np.float64)
        r05, r50, r95 = [float(x) for x in np.percentile(arr_r, [5.0, 50.0, 95.0])]
        est_min = max(3, int(math.floor(0.55 * r05)))
        est_max = min(max_allowed_r, max(est_min + 8, int(math.ceil(1.55 * r95))))
        est_med = r50
    else:
        radius_source = "default fallback"
        est_min = max(3, int(base_params.min_radius_px))
        est_max = min(max_allowed_r, max(est_min + 15, int(base_params.max_radius_px or 70)))
        est_med = 0.5 * (est_min + est_max)

    return ImageDiagnostics(
        raw_noise_sigma=ref_field.raw_sigma,
        shading_ratio=shading_ratio,
        grad_p90=grad_p90,
        dark_objects=dark_objects,
        polarity_ambiguous=polarity_ambiguous,
        est_min_r=est_min,
        est_max_r=est_max,
        est_median_r=est_med,
        radius_source=radius_source,
    )


def _preproc_cache_key(p: DetectionParams) -> tuple[Any, ...]:
    """Canonical hashable key capturing all parameters that affect preprocess_image()."""
    return (
        p.color_channel,
        bool(p.invert_image),
        p.background_correction,
        int(p.background_radius) if p.background_correction != "none" else 0,
        bool(p.use_contrast_stretch),
        round(float(p.stretch_low_pct), 2) if p.use_contrast_stretch else 0.0,
        round(float(p.stretch_high_pct), 2) if p.use_contrast_stretch else 100.0,
        round(float(p.gamma), 3),
        bool(p.use_clahe),
        round(float(p.clahe_clip_limit), 2) if p.use_clahe else 0.0,
        int(p.clahe_tile_size) if p.use_clahe else 0,
        p.blur_method,
        int(p.blur_ksize) if p.blur_method != "none" else 0,
        round(float(p.bilateral_sigma_color), 1) if p.blur_method == "bilateral" else 0.0,
        round(float(p.bilateral_sigma_space), 1) if p.blur_method == "bilateral" else 0.0,
        bool(p.use_unsharp_mask),
        round(float(p.unsharp_radius), 2) if p.use_unsharp_mask else 0.0,
        round(float(p.unsharp_amount), 2) if p.use_unsharp_mask else 0.0,
    )


def _format_preproc_label(p: DetectionParams) -> str:
    """Build a concise human-readable summary of active preprocessing settings."""
    parts: list[str] = []
    bg_map = {
        "divide_gaussian": "Flat-field",
        "rolling_ball_bright": "Rolling Ball",
        "rolling_ball_dark": "Rolling Ball",
        "tophat": "Top-hat",
        "blackhat": "Black-hat",
    }
    if p.background_correction in bg_map:
        parts.append(bg_map[p.background_correction])
    if p.use_contrast_stretch:
        parts.append(f"Stretch {p.stretch_low_pct:g}-{p.stretch_high_pct:g}%")
    if abs(float(p.gamma) - 1.0) > 1e-2:
        parts.append(f"γ={p.gamma:.2g}")
    if p.use_clahe:
        parts.append(f"CLAHE {p.clahe_clip_limit:g}")
    if p.blur_method == "median":
        parts.append(f"Med {int(p.blur_ksize)}")
    elif p.blur_method == "gaussian":
        parts.append(f"Gauss {int(p.blur_ksize)}")
    elif p.blur_method == "bilateral":
        parts.append(f"Bilat {int(p.blur_ksize)}")
    if p.use_unsharp_mask:
        parts.append(f"Unsharp {p.unsharp_amount:g}")
    return " + ".join(parts) if parts else "Raw"


def _build_preproc_profiles(
    base_params: DetectionParams,
    diag: ImageDiagnostics,
    mode: str,
) -> list[tuple[str, DetectionParams]]:
    """Build curated preprocessing profiles tailored to image diagnostics and Auto-Tune tier."""
    bg_rad = max(25, min(201, int(round(diag.est_max_r * 2.5)) | 1))
    hat_rad = max(21, min(81, int(round(diag.est_max_r * 2.2)) | 1))
    bilat_sig_c = float(np.clip(diag.raw_noise_sigma * 1.35, 25.0, 65.0))
    rb_mode = "rolling_ball_bright" if diag.dark_objects else "rolling_ball_dark"
    hat_mode = "blackhat" if diag.dark_objects else "tophat"
    hat_label = "Black-hat" if diag.dark_objects else "Top-hat"

    common_reset = dict(
        invert_image=False,
        background_correction="none",
        background_radius=bg_rad,
        use_contrast_stretch=False,
        gamma=1.0,
        use_clahe=False,
        blur_method="median",
        blur_ksize=3,
        bilateral_sigma_color=bilat_sig_c,
        bilateral_sigma_space=6.0,
        use_unsharp_mask=False,
    )

    p_med3 = _clone_params(base_params, **common_reset)
    p_gauss5 = _clone_params(base_params, **{**common_reset, "blur_method": "gaussian", "blur_ksize": 5})
    p_bilat = _clone_params(
        base_params,
        **{**common_reset, "blur_method": "bilateral", "blur_ksize": 9},
    )
    p_flat = _clone_params(
        base_params,
        **{
            **common_reset,
            "background_correction": "divide_gaussian",
            "blur_method": "median",
            "blur_ksize": 3,
        },
    )
    p_clahe = _clone_params(
        base_params,
        **{
            **common_reset,
            "use_clahe": True,
            "clahe_clip_limit": 2.0,
            "clahe_tile_size": 8,
            "blur_method": "bilateral" if diag.raw_noise_sigma >= 12.0 else "median",
            "blur_ksize": 7 if diag.raw_noise_sigma >= 12.0 else 3,
        },
    )
    p_rb = _clone_params(
        base_params,
        **{
            **common_reset,
            "background_correction": rb_mode,
            "blur_method": "median",
            "blur_ksize": 3,
        },
    )
    p_hat = _clone_params(
        base_params,
        **{
            **common_reset,
            "background_correction": hat_mode,
            "background_radius": hat_rad,
            "blur_method": "median",
            "blur_ksize": 3,
        },
    )
    p_stretch = _clone_params(
        base_params,
        **{
            **common_reset,
            "use_contrast_stretch": True,
            "stretch_low_pct": 1.0,
            "stretch_high_pct": 99.0,
            "blur_method": "bilateral" if diag.raw_noise_sigma >= 12.0 else "median",
            "blur_ksize": 7 if diag.raw_noise_sigma >= 12.0 else 3,
        },
    )
    p_unsharp = _clone_params(
        base_params,
        **{
            **common_reset,
            "blur_method": "median",
            "blur_ksize": 3,
            "use_unsharp_mask": True,
            "unsharp_radius": 2.0,
            "unsharp_amount": 1.0,
        },
    )

    if mode == "fast":
        if diag.raw_noise_sigma >= 12.0:
            return [("Bilateral", p_bilat)]
        if diag.shading_ratio > 0.30:
            return [("Flat-field + Med 3", p_flat)]
        return [("Median 3", p_med3)]

    if mode == "thorough":
        return [
            ("Median 3", p_med3),
            ("Gaussian 5", p_gauss5),
            ("Bilateral", p_bilat),
            ("Flat-field + Med 3", p_flat),
            ("Rolling Ball", p_rb),
            ("CLAHE", p_clahe),
        ]

    # Complete mode: full 9-profile bank (adds polarity-matched Top-hat / Black-hat)
    return [
        ("Median 3", p_med3),
        ("Gaussian 5", p_gauss5),
        ("Bilateral", p_bilat),
        ("Flat-field + Med 3", p_flat),
        ("Rolling Ball", p_rb),
        ("CLAHE", p_clahe),
        (hat_label, p_hat),
        ("Contrast Stretch", p_stretch),
        ("Unsharp Mask", p_unsharp),
    ]


def _postprocess_and_score(
    preproc_label: str,
    preproc_gray: np.ndarray,
    raw_dets_in: list[dict[str, Any]],
    params: DetectionParams,
    ref_field: ReferenceQualityField,
    t0: float,
    label_suffix: str = "",
) -> AutoTuneCandidate:
    """Apply shape/aspect filter, radial refinement, vectorized contrast filter, NMS, and A/C/Q scoring."""
    # Fast post-filtering on cached raw detections (100% identical to filtering inside detectors)
    if params.detector == "edcircles":
        min_asp = min(1.0, max(0.1, float(params.ed_min_aspect_ratio)))
        raw_dets = [
            dict(d)
            for d in raw_dets_in
            if d.get("circularity") is None or float(d["circularity"]) >= min_asp
        ]
    elif params.detector == "watershed":
        min_circ = float(params.ws_min_circularity)
        max_ecc = float(params.ws_max_eccentricity)
        raw_dets = [
            dict(d)
            for d in raw_dets_in
            if (d.get("circularity") is None or float(d["circularity"]) >= min_circ)
            and (d.get("eccentricity") is None or float(d["eccentricity"]) <= max_ecc)
        ]
    else:
        raw_dets = [dict(d) for d in raw_dets_in]

    if params.use_radial_refinement and raw_dets:
        min_r = max(1.0, float(params.min_radius_px))
        max_r = float(params.max_radius_px) if int(params.max_radius_px) > 0 else float("inf")
        if max_r < min_r:
            max_r = min_r + 1.0
        raw_dets = refine_radii_subpixel(
            preproc_gray,
            raw_dets,
            min_r=min_r,
            max_r=max_r,
            search_px=float(params.radial_search_px),
        )

    min_c = max(0.0, float(params.min_contrast))
    if min_c > 0.0 and raw_dets:
        # Fast vectorized inner-vs-outer ring contrast (matching _compute_circle_contrast scale)
        h_g, w_g = preproc_gray.shape[:2]
        g_f = preproc_gray.astype(np.float32)
        cx_a = np.array([float(d["x_px"]) for d in raw_dets], dtype=np.float64)[:, None]
        cy_a = np.array([float(d["y_px"]) for d in raw_dets], dtype=np.float64)[:, None]
        r_a = np.array([float(d["radius_px"]) for d in raw_dets], dtype=np.float64)[:, None]
        cos_a, sin_a = ref_field.cos_a, ref_field.sin_a

        def _rm(rr: np.ndarray) -> np.ndarray:
            rx = np.rint(cx_a + rr * cos_a).astype(np.int32)
            ry = np.rint(cy_a + rr * sin_a).astype(np.int32)
            rv = (rx >= 0) & (rx < w_g) & (ry >= 0) & (ry < h_g)
            cnt = np.maximum(1.0, np.sum(rv, axis=1).astype(np.float64))
            return np.sum(g_f[np.clip(ry, 0, h_g - 1), np.clip(rx, 0, w_g - 1)] * rv, axis=1) / cnt

        in_m = 0.5 * (_rm(np.maximum(0.5, 0.35 * r_a)) + _rm(np.maximum(0.8, 0.65 * r_a)))
        out_m = _rm(np.maximum(r_a + 2.0, 1.25 * r_a))
        c_vals = np.abs(in_m - out_m)
        raw_dets = [d for d, cv_v in zip(raw_dets, c_vals) if float(cv_v) >= min_c]

    filtered = _suppress_overlaps(raw_dets, float(params.nms_max_overlap))
    n_valid, n_border, mean_a, mean_c, score_q, obj = ref_field.score_detections(
        filtered,
        exclude_border=params.exclude_border,
        border_margin_px=params.border_margin_px,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    eng_names = {"hough": "Hough ALT", "edcircles": "EDCircles (NFA)", "watershed": "Watershed v2"}
    eng_txt = eng_names.get(params.detector, params.detector)
    rad_txt = " + Radial" if params.use_radial_refinement else ""
    full_label = f"{eng_txt}{rad_txt} ({preproc_label}{label_suffix})"

    return AutoTuneCandidate(
        label=full_label,
        preproc_label=preproc_label,
        detector=params.detector,
        params=DetectionParams.from_dict(params.to_dict()),
        count=n_valid,
        excluded_border_count=n_border,
        alignment_a=mean_a,
        coverage_c=mean_c,
        quality_q=score_q,
        objective=obj,
        elapsed_ms=elapsed_ms,
        raw_dets=raw_dets_in,
    )


def _evaluate_candidate(
    preproc_label: str,
    preproc_gray: np.ndarray,
    params: DetectionParams,
    ref_field: ReferenceQualityField,
    label_suffix: str = "",
) -> AutoTuneCandidate:
    """Run one detector configuration on a cached preprocessed grayscale image and score it.

    Extracts raw detections with relaxed shape/aspect bounds so subsequent post-only sweeps
    over aspect ratio, circularity, eccentricity, radial refinement, contrast, and NMS
    execute in ~1 ms without re-running detection.
    """
    t0 = time.perf_counter()
    if params.detector == "edcircles":
        det_p = _clone_params(params, ed_min_aspect_ratio=min(0.60, float(params.ed_min_aspect_ratio)))
        raw_dets, _ = _detect_edcircles(preproc_gray, det_p)
    elif params.detector == "watershed":
        det_p = _clone_params(
            params,
            ws_min_circularity=min(0.45, float(params.ws_min_circularity)),
            ws_max_eccentricity=max(0.90, float(params.ws_max_eccentricity)),
        )
        raw_dets, _ = _detect_watershed(preproc_gray, det_p)
    else:
        raw_dets, _ = _detect_hough(preproc_gray, params)

    return _postprocess_and_score(
        preproc_label=preproc_label,
        preproc_gray=preproc_gray,
        raw_dets_in=raw_dets,
        params=params,
        ref_field=ref_field,
        t0=t0,
        label_suffix=label_suffix,
    )


def _build_engine_schedule(
    det: str, diag: ImageDiagnostics
) -> list[tuple[str, bool, list[dict[str, Any]]]]:
    """Return the coordinate-ascent parameter schedule for one detection engine."""
    base_min_dist = max(4.0, round(1.5 * diag.est_min_r))
    sauv_base_win = max(21, min(181, int(round(diag.est_median_r * 4.5)) | 1))
    # Peak distance tied to typical sphere radius (never tiny min_r that causes over-splitting!)
    ws_peak_dist = max(5, int(round(0.95 * diag.est_median_r)))

    post_common: list[tuple[str, bool, list[dict[str, Any]]]] = [
        (
            "radial refinement",
            True,
            [
                {"use_radial_refinement": False},
                {"use_radial_refinement": True, "radial_search_px": 1.5},
                {"use_radial_refinement": True, "radial_search_px": 2.5},
                {"use_radial_refinement": True, "radial_search_px": 4.0},
            ],
        ),
        ("min contrast", True, [{"min_contrast": v} for v in (0.0, 5.0, 10.0, 18.0, 28.0)]),
        # Cap NMS at 0.35 so overlapping split duplicates can never double-count the same sphere
        ("NMS overlap", True, [{"nms_max_overlap": v} for v in (0.20, 0.30, 0.35)]),
    ]

    if det == "hough":
        p1_mid = max(60.0, min(320.0, round(diag.grad_p90 * 3.5, -1)))
        dp_vals = (1.0, 1.25, 1.5, 2.0) if diag.est_median_r <= 12.0 else (1.25, 1.5, 2.0)
        return [
            ("param2", False, [{"hough_param2": v} for v in (0.65, 0.72, 0.78, 0.85, 0.91)]),
            (
                "param1",
                False,
                [
                    {"hough_param1": max(35.0, min(420.0, round(p1_mid * f, 1)))}
                    for f in (0.60, 0.90, 1.20, 1.55)
                ],
            ),
            (
                "minDist",
                False,
                [
                    {"hough_min_dist": max(3.0, round(base_min_dist * f, 1))}
                    for f in (0.75, 1.0, 1.30)
                ],
            ),
            ("dp", False, [{"hough_dp": v} for v in dp_vals]),
            *post_common,
        ]
    if det == "edcircles":
        return [
            (
                "edge threshold",
                False,
                [
                    {"ed_pf_mode": True},
                    {"ed_pf_mode": False, "ed_gradient_threshold": 8},
                    {"ed_pf_mode": False, "ed_gradient_threshold": 14},
                    {"ed_pf_mode": False, "ed_gradient_threshold": 22},
                    {"ed_pf_mode": False, "ed_gradient_threshold": 34},
                    {"ed_pf_mode": False, "ed_gradient_threshold": 48},
                ],
            ),
            ("anchor threshold", False, [{"ed_pf_mode": False, "ed_anchor_threshold": v} for v in (1, 3, 6, 10)]),
            ("aspect ratio", True, [{"ed_min_aspect_ratio": v} for v in (0.68, 0.75, 0.80, 0.86)]),
            *post_common,
        ]
    return [
        (
            "thresholding",
            False,
            [
                {"ws_threshold_method": "otsu"},
                {"ws_threshold_method": "sauvola", "ws_sauvola_window": sauv_base_win, "ws_sauvola_k": 0.08},
                {"ws_threshold_method": "sauvola", "ws_sauvola_window": sauv_base_win, "ws_sauvola_k": 0.16},
                {"ws_threshold_method": "adaptive", "ws_adaptive_block_size": sauv_base_win, "ws_adaptive_c": 4.0},
            ],
        ),
        (
            "seed method",
            False,
            [
                {"ws_use_h_maxima": True, "ws_h_rel": 0.16},
                {"ws_use_h_maxima": True, "ws_h_rel": 0.25},
                {"ws_use_h_maxima": True, "ws_h_rel": 0.38},
                {"ws_use_h_maxima": False, "ws_min_distance": ws_peak_dist},
            ],
        ),
        (
            "Sauvola window",
            False,
            [
                {"ws_sauvola_window": max(15, int(round(sauv_base_win * f)) | 1)}
                for f in (0.7, 1.0, 1.4)
            ],
        ),
        ("morph opening", False, [{"ws_morph_open_radius": v} for v in (0, 1, 2)]),
        ("Taubin fit", False, [{"ws_use_taubin_fit": True}, {"ws_use_taubin_fit": False}]),
        ("min circularity", True, [{"ws_min_circularity": v} for v in (0.50, 0.60, 0.70, 0.80)]),
        ("max eccentricity", True, [{"ws_max_eccentricity": v} for v in (0.60, 0.70, 0.78, 0.85)]),
        *post_common,
    ]


def _schedule_budget(det: str, diag: ImageDiagnostics, n_passes: int) -> tuple[int, float]:
    """Return exact maximum (step_count, work_weight) for n_passes of coordinate ascent."""
    schedule = _build_engine_schedule(det, diag)
    w_det = _ENGINE_WORK_WEIGHT.get(det, 1.0)
    steps_per_pass = sum(len(vs) for _, _, vs in schedule)
    work_per_pass = sum(len(vs) * (0.05 if post_only else w_det) for _, post_only, vs in schedule)
    return steps_per_pass * max(1, n_passes), work_per_pass * max(1, n_passes)


def _coordinate_ascent_engine(
    start_cand: AutoTuneCandidate,
    preproc_gray: np.ndarray,
    ref_field: ReferenceQualityField,
    diag: ImageDiagnostics,
    n_passes: int,
    cancel_check: CancelCheck | None,
    step_cb: Callable[[str, float], None] | None,
    skip_cb: Callable[[int, float], None] | None,
    max_workers: int = 3,
) -> tuple[AutoTuneCandidate, int]:
    """Sequential coordinate ascent (parallelized within each axis) across ALL engine parameters."""
    best = start_cand
    tested = 0
    det = best.detector
    param_schedule = _build_engine_schedule(det, diag)
    w_det = _ENGINE_WORK_WEIGHT.get(det, 1.0)
    axis_workers = 2 if det == "watershed" else max(1, min(4, max_workers))
    total_passes = max(1, n_passes)

    for pass_i in range(total_passes):
        improved_in_pass = False
        for axis_idx, (axis_name, post_only, variants) in enumerate(param_schedule):
            w_item = 0.05 if post_only else w_det
            if cancel_check is not None and cancel_check():
                return best, tested
            if (axis_name == "Sauvola window" and best.params.ws_threshold_method != "sauvola") or (
                axis_name == "anchor threshold" and best.params.ed_pf_mode and pass_i > 0
            ):
                if skip_cb is not None:
                    skip_cb(len(variants), len(variants) * w_item)
                continue

            todo_params: list[DetectionParams] = []
            best_dict = best.params.to_dict()
            for ov in variants:
                cp = _clone_params(best.params, **ov)
                if cp.to_dict() != best_dict:
                    todo_params.append(cp)

            skipped_n = len(variants) - len(todo_params)
            if skipped_n > 0 and skip_cb is not None:
                skip_cb(skipped_n, skipped_n * w_item)
            if not todo_params:
                continue

            axis_best = best
            if post_only and best.raw_dets is not None:
                for cp in todo_params:
                    if cancel_check is not None and cancel_check():
                        return best, tested
                    cand = _postprocess_and_score(
                        best.preproc_label, preproc_gray, best.raw_dets, cp, ref_field, time.perf_counter()
                    )
                    tested += 1
                    if step_cb is not None:
                        step_cb(f"Fine-tuning {det} ({axis_name})…", w_item)
                    if cand.objective > axis_best.objective:
                        axis_best = cand
            else:
                with ThreadPoolExecutor(max_workers=min(axis_workers, len(todo_params))) as pool:
                    futs = [
                        pool.submit(
                            _evaluate_candidate,
                            best.preproc_label,
                            preproc_gray,
                            cp,
                            ref_field,
                        )
                        for cp in todo_params
                    ]
                    for fut in futs:
                        if cancel_check is not None and cancel_check():
                            for f_r in futs:
                                f_r.cancel()
                            return best, tested
                        cand = fut.result()
                        tested += 1
                        if step_cb is not None:
                            step_cb(f"Fine-tuning {det} ({axis_name})…", w_item)
                        if cand.objective > axis_best.objective:
                            axis_best = cand

            if axis_best.objective > best.objective:
                best = axis_best
                improved_in_pass = True

        if not improved_in_pass:
            # Release budget for any unexecuted subsequent passes
            rem_passes = total_passes - pass_i - 1
            if rem_passes > 0 and skip_cb is not None:
                rem_s, rem_w = _schedule_budget(det, diag, rem_passes)
                skip_cb(rem_s, rem_w)
            break

    return best, tested


def _build_preproc_finetune_schedule(
    det: str, diag: ImageDiagnostics
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Return preprocessing coordinate-ascent axes for Complete-mode Phase 3 fine-tuning."""
    bg_rad = max(25, min(201, int(round(diag.est_max_r * 2.5)) | 1))
    hat_rad = max(21, min(81, int(round(diag.est_max_r * 2.2)) | 1))
    bilat_sig_c = float(np.clip(diag.raw_noise_sigma * 1.35, 25.0, 65.0))
    rb_mode = "rolling_ball_bright" if diag.dark_objects else "rolling_ball_dark"
    hat_mode = "blackhat" if diag.dark_objects else "tophat"
    hat_ov: dict[str, Any] = {"background_correction": hat_mode, "background_radius": hat_rad}
    if det == "watershed" and diag.dark_objects:
        hat_ov["ws_dark_objects"] = False

    bg_variants: list[dict[str, Any]] = [
        {"background_correction": "none"},
        {"background_correction": "divide_gaussian", "background_radius": bg_rad},
        {"background_correction": rb_mode, "background_radius": bg_rad},
        hat_ov,
    ]
    if diag.polarity_ambiguous:
        alt_rb = "rolling_ball_dark" if diag.dark_objects else "rolling_ball_bright"
        bg_variants.append({"background_correction": alt_rb, "background_radius": bg_rad})

    if det == "watershed":
        # Compact high-impact preprocessing schedule for slower Watershed (~2x faster)
        return [
            ("background", bg_variants),
            ("gamma", [{"gamma": v} for v in (0.65, 0.85, 1.0, 1.30)]),
            (
                "contrast",
                [
                    {"use_contrast_stretch": False, "use_clahe": False},
                    {
                        "use_contrast_stretch": True,
                        "stretch_low_pct": 1.0,
                        "stretch_high_pct": 99.0,
                        "use_clahe": False,
                    },
                    {
                        "use_contrast_stretch": False,
                        "use_clahe": True,
                        "clahe_clip_limit": 2.5,
                        "clahe_tile_size": 8,
                    },
                ],
            ),
            (
                "denoising",
                [
                    {"blur_method": "none"},
                    {"blur_method": "median", "blur_ksize": 3},
                    {"blur_method": "median", "blur_ksize": 5},
                    {"blur_method": "gaussian", "blur_ksize": 5},
                    {
                        "blur_method": "bilateral",
                        "blur_ksize": 7,
                        "bilateral_sigma_color": round(bilat_sig_c, 1),
                        "bilateral_sigma_space": 5.0,
                    },
                ],
            ),
            (
                "unsharp mask",
                [
                    {"use_unsharp_mask": False},
                    {"use_unsharp_mask": True, "unsharp_radius": 2.0, "unsharp_amount": 1.2},
                ],
            ),
        ]

    return [
        ("background", bg_variants),
        (
            "background radius",
            [
                {"background_radius": max(15, min(201, int(round(bg_rad * f)) | 1))}
                for f in (0.7, 1.0, 1.4)
            ],
        ),
        ("gamma", [{"gamma": v} for v in (0.65, 0.85, 1.0, 1.25, 1.50)]),
        (
            "contrast",
            [
                {"use_contrast_stretch": False, "use_clahe": False},
                {
                    "use_contrast_stretch": True,
                    "stretch_low_pct": 1.0,
                    "stretch_high_pct": 99.0,
                    "use_clahe": False,
                },
                {
                    "use_contrast_stretch": True,
                    "stretch_low_pct": 2.0,
                    "stretch_high_pct": 98.0,
                    "use_clahe": False,
                },
                {
                    "use_contrast_stretch": False,
                    "use_clahe": True,
                    "clahe_clip_limit": 1.5,
                    "clahe_tile_size": 8,
                },
                {
                    "use_contrast_stretch": False,
                    "use_clahe": True,
                    "clahe_clip_limit": 2.5,
                    "clahe_tile_size": 8,
                },
                {
                    "use_contrast_stretch": False,
                    "use_clahe": True,
                    "clahe_clip_limit": 4.0,
                    "clahe_tile_size": 12,
                },
            ],
        ),
        (
            "denoising",
            [
                {"blur_method": "none"},
                {"blur_method": "median", "blur_ksize": 3},
                {"blur_method": "median", "blur_ksize": 5},
                {"blur_method": "median", "blur_ksize": 7},
                {"blur_method": "gaussian", "blur_ksize": 3},
                {"blur_method": "gaussian", "blur_ksize": 5},
                {
                    "blur_method": "bilateral",
                    "blur_ksize": 7,
                    "bilateral_sigma_color": max(18.0, round(bilat_sig_c * 0.75, 1)),
                    "bilateral_sigma_space": 5.0,
                },
                {
                    "blur_method": "bilateral",
                    "blur_ksize": 9,
                    "bilateral_sigma_color": min(95.0, round(bilat_sig_c * 1.35, 1)),
                    "bilateral_sigma_space": 7.0,
                },
            ],
        ),
        (
            "unsharp mask",
            [
                {"use_unsharp_mask": False},
                {"use_unsharp_mask": True, "unsharp_radius": 1.5, "unsharp_amount": 0.7},
                {"use_unsharp_mask": True, "unsharp_radius": 2.0, "unsharp_amount": 1.2},
                {"use_unsharp_mask": True, "unsharp_radius": 2.5, "unsharp_amount": 2.0},
            ],
        ),
    ]


def _build_core_retune_schedule(
    det: str, diag: ImageDiagnostics
) -> list[tuple[str, bool, list[dict[str, Any]]]]:
    """Compact core-threshold + instant post-filter re-tune run only if Phase 3 changed preprocessing."""
    full = _build_engine_schedule(det, diag)
    if det == "hough":
        keep_axes = {"param2", "param1", "radial refinement", "min contrast", "NMS overlap"}
    elif det == "edcircles":
        keep_axes = {"edge threshold", "anchor threshold", "aspect ratio", "radial refinement", "min contrast", "NMS overlap"}
    else:
        keep_axes = {
            "thresholding",
            "seed method",
            "min circularity",
            "max eccentricity",
            "radial refinement",
            "min contrast",
            "NMS overlap",
        }
    return [item for item in full if item[0] in keep_axes]


def _preproc_finetune_budget(det: str, diag: ImageDiagnostics) -> tuple[int, float]:
    """Return exact maximum (step_count, work_weight) for Phase 3 preprocessing fine-tuning + core re-tune."""
    pp_sched = _build_preproc_finetune_schedule(det, diag)
    w_det = _ENGINE_WORK_WEIGHT.get(det, 1.0)
    w_pp_item = 0.20 + w_det
    s_pp = sum(len(vs) for _, vs in pp_sched)
    w_pp = s_pp * w_pp_item

    rt_sched = _build_core_retune_schedule(det, diag)
    s_rt = sum(len(vs) for _, _, vs in rt_sched)
    w_rt = sum(len(vs) * (0.05 if post_only else w_det) for _, post_only, vs in rt_sched)
    return s_pp + s_rt, w_pp + w_rt


def _finetune_preproc_for_engine(
    start_cand: AutoTuneCandidate,
    roi_rgb: np.ndarray,
    gray_cache: dict[tuple[Any, ...], np.ndarray],
    cache_lock: threading.Lock,
    ref_field: ReferenceQualityField,
    diag: ImageDiagnostics,
    cancel_check: CancelCheck | None,
    step_cb: Callable[[str, float], None] | None,
    skip_cb: Callable[[int, float], None] | None,
    max_workers: int = 3,
) -> tuple[AutoTuneCandidate, int]:
    """Phase 3 (Complete): per-engine preprocessing fine-tuning + conditional core threshold re-tune."""
    best = start_cand
    tested = 0
    det = best.detector
    pp_schedule = _build_preproc_finetune_schedule(det, diag)
    rt_schedule = _build_core_retune_schedule(det, diag)
    w_det = _ENGINE_WORK_WEIGHT.get(det, 1.0)
    w_pp_item = 0.20 + w_det
    axis_workers = 2 if det == "watershed" else max(1, min(4, max_workers))
    start_pp_key = _preproc_cache_key(best.params)

    def _get_or_compute_gray(p: DetectionParams) -> np.ndarray:
        key = _preproc_cache_key(p)
        with cache_lock:
            cached = gray_cache.get(key)
        if cached is not None:
            return cached
        computed = preprocess_image(roi_rgb, p)
        with cache_lock:
            gray_cache[key] = computed
        return computed

    def _eval_with_preproc(cp: DetectionParams) -> AutoTuneCandidate:
        g_img = _get_or_compute_gray(cp)
        plab = _format_preproc_label(cp)
        return _evaluate_candidate(plab, g_img, cp, ref_field)

    # Stage 3a: Coordinate ascent over all preprocessing sub-parameters
    for axis_name, variants in pp_schedule:
        if cancel_check is not None and cancel_check():
            return best, tested

        if axis_name == "background radius" and best.params.background_correction == "none":
            if skip_cb is not None:
                skip_cb(len(variants), len(variants) * w_pp_item)
            continue

        todo_params: list[DetectionParams] = []
        best_key = _preproc_cache_key(best.params)
        seen_keys: set[tuple[Any, ...]] = {best_key}
        for ov in variants:
            ov_eff = dict(ov)
            if axis_name == "background radius" and best.params.background_correction in {"tophat", "blackhat"}:
                ov_eff["background_radius"] = min(81, int(ov_eff["background_radius"]))
            cp = _clone_params(best.params, **ov_eff)
            ckey = _preproc_cache_key(cp)
            if ckey not in seen_keys:
                seen_keys.add(ckey)
                todo_params.append(cp)

        skipped_n = len(variants) - len(todo_params)
        if skipped_n > 0 and skip_cb is not None:
            skip_cb(skipped_n, skipped_n * w_pp_item)
        if not todo_params:
            continue

        axis_best = best
        with ThreadPoolExecutor(max_workers=min(axis_workers, len(todo_params))) as pool:
            futs = [pool.submit(_eval_with_preproc, cp) for cp in todo_params]
            for fut in futs:
                if cancel_check is not None and cancel_check():
                    for f_r in futs:
                        f_r.cancel()
                    return best, tested
                cand = fut.result()
                tested += 1
                if step_cb is not None:
                    step_cb(f"Preprocessing {det} ({axis_name})…", w_pp_item)
                if cand.objective > axis_best.objective:
                    axis_best = cand

        if axis_best.objective > best.objective:
            best = axis_best

    # Stage 3b: Compact core-threshold re-tune ONLY if preprocessing actually changed
    if _preproc_cache_key(best.params) == start_pp_key:
        s_rt = sum(len(vs) for _, _, vs in rt_schedule)
        w_rt = sum(len(vs) * (0.05 if post_only else w_det) for _, post_only, vs in rt_schedule)
        if skip_cb is not None:
            skip_cb(s_rt, w_rt)
        return best, tested

    best_gray = _get_or_compute_gray(best.params)
    for axis_name, post_only, variants in rt_schedule:
        w_item = 0.05 if post_only else w_det
        if cancel_check is not None and cancel_check():
            return best, tested
        if axis_name == "anchor threshold" and best.params.ed_pf_mode:
            if skip_cb is not None:
                skip_cb(len(variants), len(variants) * w_item)
            continue

        todo_params = []
        best_dict = best.params.to_dict()
        for ov in variants:
            cp = _clone_params(best.params, **ov)
            if cp.to_dict() != best_dict:
                todo_params.append(cp)

        skipped_n = len(variants) - len(todo_params)
        if skipped_n > 0 and skip_cb is not None:
            skip_cb(skipped_n, skipped_n * w_item)
        if not todo_params:
            continue

        axis_best = best
        if post_only and best.raw_dets is not None:
            for cp in todo_params:
                if cancel_check is not None and cancel_check():
                    return best, tested
                cand = _postprocess_and_score(
                    best.preproc_label, best_gray, best.raw_dets, cp, ref_field, time.perf_counter()
                )
                tested += 1
                if step_cb is not None:
                    step_cb(f"Re-tuning {det} ({axis_name})…", w_item)
                if cand.objective > axis_best.objective:
                    axis_best = cand
        else:
            with ThreadPoolExecutor(max_workers=min(axis_workers, len(todo_params))) as pool:
                futs = [
                    pool.submit(_evaluate_candidate, best.preproc_label, best_gray, cp, ref_field)
                    for cp in todo_params
                ]
                for fut in futs:
                    if cancel_check is not None and cancel_check():
                        for f_r in futs:
                            f_r.cancel()
                        return best, tested
                    cand = fut.result()
                    tested += 1
                    if step_cb is not None:
                        step_cb(f"Re-tuning {det} ({axis_name})…", w_item)
                    if cand.objective > axis_best.objective:
                        axis_best = cand

        if axis_best.objective > best.objective:
            best = axis_best

    return best, tested


def _scale_params_for_p1(p: DetectionParams, scale: float) -> DetectionParams:
    """Scale pixel-unit detection & preprocessing parameters proportionally for fast Phase 1 screening."""
    min_r_s = max(3, int(round(p.min_radius_px * scale)))
    max_r_s = (
        max(min_r_s + 4, int(round(p.max_radius_px * scale)))
        if int(p.max_radius_px) > 0
        else 0
    )
    return _clone_params(
        p,
        min_radius_px=min_r_s,
        max_radius_px=max_r_s,
        hough_min_dist=max(3.0, round(float(p.hough_min_dist) * scale, 1)),
        background_radius=max(15, int(round(p.background_radius * scale)) | 1),
        ws_sauvola_window=max(15, int(round(p.ws_sauvola_window * scale)) | 1),
        ws_adaptive_block_size=max(15, int(round(p.ws_adaptive_block_size * scale)) | 1),
        ws_min_distance=max(3, int(round(p.ws_min_distance * scale))),
    )


def _phase4_budget(engines: list[str], keep_radius_bounds: bool) -> tuple[int, float]:
    """Exact upper-bound (steps, work_weight) for Complete-mode Phase 4 local fine-zoom + radius guard."""
    max_w = max((_ENGINE_WORK_WEIGHT.get(e, 1.0) for e in engines), default=1.0)
    n_rad = 0 if keep_radius_bounds else 2
    n_zoom = 6  # up to 3 continuous axes x 2 (+/- half-step)
    n_gamma = 2  # gamma +/- 0.10
    n_post = 6  # final instant post-filter polish
    total_s = n_rad + n_zoom + n_gamma + n_post
    total_w = n_rad * max_w + n_zoom * max_w + n_gamma * (0.20 + max_w) + n_post * 0.05
    return total_s, total_w


def _run_phase4_local_zoom(
    start_cand: AutoTuneCandidate,
    roi_rgb: np.ndarray,
    gray_cache: dict[tuple[Any, ...], np.ndarray],
    cache_lock: threading.Lock,
    ref_field: ReferenceQualityField,
    keep_radius_bounds: bool,
    budget_steps: int,
    budget_work: float,
    cancel_check: CancelCheck | None,
    step_cb: Callable[[str, float], None] | None,
    skip_cb: Callable[[int, float], None] | None,
    max_workers: int = 3,
) -> tuple[AutoTuneCandidate, int]:
    """Phase 4 (Complete): radius-bounds guard, +/- half-step local zoom, and final post polish on winner."""
    best = start_cand
    tested = 0
    used_s = 0
    used_w = 0.0
    det = best.detector
    w_det = _ENGINE_WORK_WEIGHT.get(det, 1.0)
    axis_workers = 2 if det == "watershed" else max(1, min(4, max_workers))
    h_img, w_img = roi_rgb.shape[:2]
    max_allowed_r = max(12, min(h_img, w_img) // 5)

    def _get_gray(p: DetectionParams) -> np.ndarray:
        key = _preproc_cache_key(p)
        with cache_lock:
            cached = gray_cache.get(key)
        if cached is not None:
            return cached
        comp = preprocess_image(roi_rgb, p)
        with cache_lock:
            gray_cache[key] = comp
        return comp

    def _run_axis(
        axis_label: str,
        variants: list[dict[str, Any]],
        needs_preproc: bool = False,
        post_only: bool = False,
    ) -> None:
        nonlocal best, tested, used_s, used_w
        if not variants or (cancel_check is not None and cancel_check()):
            return
        best_dict = best.params.to_dict()
        todo: list[DetectionParams] = []
        for ov in variants:
            cp = _clone_params(best.params, **ov)
            if cp.to_dict() != best_dict:
                todo.append(cp)
        if not todo:
            return
        w_item = 0.05 if post_only else ((0.20 + w_det) if needs_preproc else w_det)
        axis_best = best
        if post_only and best.raw_dets is not None:
            g_cur = _get_gray(best.params)
            for cp in todo:
                if cancel_check is not None and cancel_check():
                    return
                cand = _postprocess_and_score(
                    best.preproc_label, g_cur, best.raw_dets, cp, ref_field, time.perf_counter()
                )
                tested += 1
                used_s += 1
                used_w += w_item
                if step_cb is not None:
                    step_cb(f"Final polish {det} ({axis_label})…", w_item)
                if cand.objective > axis_best.objective:
                    axis_best = cand
        else:
            def _eval_one(cp: DetectionParams) -> AutoTuneCandidate:
                g_c = _get_gray(cp)
                plab = _format_preproc_label(cp) if needs_preproc else best.preproc_label
                return _evaluate_candidate(plab, g_c, cp, ref_field)

            with ThreadPoolExecutor(max_workers=min(axis_workers, len(todo))) as pool:
                futs = [pool.submit(_eval_one, cp) for cp in todo]
                for fut in futs:
                    if cancel_check is not None and cancel_check():
                        for f_r in futs:
                            f_r.cancel()
                        return
                    cand = fut.result()
                    tested += 1
                    used_s += 1
                    used_w += w_item
                    if step_cb is not None:
                        step_cb(f"Local zoom {det} ({axis_label})…", w_item)
                    if cand.objective > axis_best.objective:
                        axis_best = cand
        if axis_best.objective > best.objective:
            best = axis_best

    # Stage 4a: Radius-bounds guard (catches bimodal tails missed by initial probe)
    if not keep_radius_bounds:
        rad_vars: list[dict[str, Any]] = []
        lo_try = max(3, int(round(best.params.min_radius_px * 0.65)))
        if lo_try < best.params.min_radius_px:
            rad_vars.append({"min_radius_px": lo_try})
        cur_max = int(best.params.max_radius_px)
        if cur_max > 0:
            hi_try = min(max_allowed_r, max(cur_max + 6, int(round(cur_max * 1.35))))
            if hi_try > cur_max:
                rad_vars.append({"max_radius_px": hi_try})
        _run_axis("radius bounds", rad_vars)

    # Stage 4b: +/- half-step continuous fine-zoom around winning engine thresholds
    if det == "hough":
        p2 = float(best.params.hough_param2)
        p1 = float(best.params.hough_param1)
        md = float(best.params.hough_min_dist)
        _run_axis(
            "param2 fine",
            [
                {"hough_param2": round(max(0.50, min(0.96, p2 - 0.03)), 2)},
                {"hough_param2": round(max(0.50, min(0.96, p2 + 0.03)), 2)},
            ],
        )
        _run_axis(
            "param1 fine",
            [
                {"hough_param1": max(25.0, round(p1 * 0.88, 1))},
                {"hough_param1": min(500.0, round(p1 * 1.12, 1))},
            ],
        )
        _run_axis(
            "minDist fine",
            [
                {"hough_min_dist": max(2.5, round(md * 0.88, 1))},
                {"hough_min_dist": round(md * 1.12, 1)},
            ],
        )
    elif det == "edcircles":
        if not best.params.ed_pf_mode:
            g_t = int(best.params.ed_gradient_threshold)
            a_t = int(best.params.ed_anchor_threshold)
            _run_axis(
                "gradient fine",
                [
                    {"ed_gradient_threshold": max(3, g_t - 3)},
                    {"ed_gradient_threshold": min(120, g_t + 3)},
                ],
            )
            _run_axis(
                "anchor fine",
                [
                    {"ed_anchor_threshold": max(0, a_t - 1)},
                    {"ed_anchor_threshold": min(50, a_t + 1)},
                ],
            )
    else:  # watershed
        if best.params.ws_threshold_method == "sauvola":
            kv = float(best.params.ws_sauvola_k)
            _run_axis(
                "Sauvola k fine",
                [
                    {"ws_sauvola_k": round(max(0.02, kv - 0.03), 2)},
                    {"ws_sauvola_k": round(min(0.50, kv + 0.03), 2)},
                ],
            )
        if best.params.ws_use_h_maxima:
            hv = float(best.params.ws_h_rel)
            _run_axis(
                "H-maxima fine",
                [
                    {"ws_h_rel": round(max(0.08, hv - 0.05), 2)},
                    {"ws_h_rel": round(min(0.80, hv + 0.05), 2)},
                ],
            )
        else:
            dv = int(best.params.ws_min_distance)
            _run_axis(
                "peak distance fine",
                [
                    {"ws_min_distance": max(2, dv - 2)},
                    {"ws_min_distance": dv + 2},
                ],
            )

    # Fine-zoom gamma if active
    gam = float(best.params.gamma)
    if abs(gam - 1.0) > 1e-2:
        _run_axis(
            "gamma fine",
            [
                {"gamma": round(max(0.45, gam - 0.10), 2)},
                {"gamma": round(min(2.00, gam + 0.10), 2)},
            ],
            needs_preproc=True,
        )

    # Stage 4c: Final instant post-filter polish on zoomed winner
    rad_p = float(best.params.radial_search_px)
    post_rad: list[dict[str, Any]] = (
        [
            {"use_radial_refinement": True, "radial_search_px": round(max(0.5, rad_p - 0.5), 1)},
            {"use_radial_refinement": True, "radial_search_px": round(min(6.0, rad_p + 0.5), 1)},
        ]
        if best.params.use_radial_refinement
        else [{"use_radial_refinement": True, "radial_search_px": 2.0}]
    )
    _run_axis("radial fine", post_rad, post_only=True)
    _run_axis("NMS fine", [{"nms_max_overlap": v} for v in (0.20, 0.30, 0.35)], post_only=True)

    # Release any unused Phase 4 budget cleanly
    if skip_cb is not None:
        skip_cb(max(0, budget_steps - used_s), max(0.0, budget_work - used_w))

    return best, tested


def run_autotune(
    roi_rgb: np.ndarray,
    base_params: DetectionParams,
    mode: str = "thorough",
    scope: str = "all",
    keep_radius_bounds: bool = False,
    progress_cb: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
) -> AutoTuneResult:
    """Execute 3-tier parallel Auto-Tune (Fast / Thorough / Complete) on a cropped RGB ROI."""
    t_start = time.perf_counter()
    mode_norm = mode if mode in {"fast", "thorough", "complete"} else "thorough"

    def _is_canceled() -> bool:
        return bool(cancel_check is not None and cancel_check())

    # 1. Precompute fixed reference quality field ONCE at full resolution
    if progress_cb is not None:
        progress_cb(0, 100, "Analyzing image noise, shading & scale…", 0.0, -1.0)
    ref_gray = _extract_channel(roi_rgb, base_params.color_channel)
    ref_field = ReferenceQualityField(ref_gray)
    diag = diagnose_image(roi_rgb, base_params, ref_field, keep_radius_bounds=keep_radius_bounds)

    # Determine which engines participate
    if scope in {"hough", "edcircles", "watershed"}:
        engines = [scope]
    else:
        engines = ["hough", "edcircles", "watershed"]
    if "edcircles" in engines and not _edcircles_available():
        engines = [e for e in engines if e != "edcircles"]
        if not engines:
            engines = ["hough"]

    # Common size & geometry defaults derived from diagnostics
    min_r = diag.est_min_r
    max_r = diag.est_max_r
    min_dist = max(4.0, round(1.5 * min_r))
    p1_est = max(70.0, min(300.0, round(diag.grad_p90 * 3.5, -1)))
    sauv_win = max(21, min(181, int(round(diag.est_median_r * 4.5)) | 1))

    # Multi-resolution Phase 1 screening on very large micrographs (> 2.5 MP with large spheres >= 18 px)
    # Phases 1b, 2, 3, and 4 ALWAYS run at 100% full resolution on ref_field!
    h_roi, w_roi = roi_rgb.shape[:2]
    use_p1_downscale = (
        mode_norm in {"thorough", "complete"}
        and (h_roi * w_roi) > 2_500_000
        and diag.est_median_r >= 18.0
    )
    if use_p1_downscale:
        s_p1 = max(0.65, min(0.85, math.sqrt(1_500_000.0 / float(h_roi * w_roi))))
        roi_p1 = cv.resize(
            roi_rgb,
            (max(64, int(round(w_roi * s_p1))), max(64, int(round(h_roi * s_p1)))),
            interpolation=cv.INTER_AREA,
        )
        ref_field_p1 = ReferenceQualityField(_extract_channel(roi_p1, base_params.color_channel))
    else:
        s_p1 = 1.0
        roi_p1 = roi_rgb
        ref_field_p1 = ref_field

    # Build preprocessing profile list & Phase 1 screening jobs upfront so total step budget is exact
    profiles = _build_preproc_profiles(base_params, diag, mode_norm)
    profile_params_map = {plab: ppar for plab, ppar in profiles}
    phase1_jobs: list[tuple[str, DetectionParams]] = []
    for plabel, p_pre in profiles:
        base_job = _clone_params(
            p_pre,
            min_radius_px=min_r,
            max_radius_px=max_r,
            min_contrast=0.0,
            nms_max_overlap=0.35,
            use_radial_refinement=False,
            radial_search_px=2.5,
        )
        if "hough" in engines:
            phase1_jobs.append(
                (
                    plabel,
                    _clone_params(
                        base_job,
                        detector="hough",
                        hough_dp=1.5,
                        hough_min_dist=min_dist,
                        hough_param1=p1_est,
                        hough_param2=0.80,
                    ),
                )
            )
        if "edcircles" in engines:
            phase1_jobs.append(
                (
                    plabel,
                    _clone_params(
                        base_job,
                        detector="edcircles",
                        ed_pf_mode=False,
                        ed_gradient_threshold=20,
                        ed_anchor_threshold=4,
                        ed_nfa_validation=True,
                        ed_min_aspect_ratio=0.78,
                    ),
                )
            )
            if mode_norm == "fast":
                phase1_jobs.append(
                    (
                        plabel,
                        _clone_params(
                            base_job,
                            detector="edcircles",
                            ed_pf_mode=True,
                            ed_nfa_validation=True,
                            ed_min_aspect_ratio=0.78,
                        ),
                    )
                )
        if "watershed" in engines:
            if p_pre.background_correction == "blackhat":
                polarities = [False]
            elif diag.polarity_ambiguous:
                polarities = [True, False]
            elif mode_norm == "complete" and plabel == "Median 3":
                polarities = [diag.dark_objects, not diag.dark_objects]
            else:
                polarities = [diag.dark_objects]
            for dark_flag in polarities:
                ws_method = (
                    "otsu"
                    if (mode_norm == "fast" and diag.shading_ratio <= 0.25)
                    else "sauvola"
                )
                phase1_jobs.append(
                    (
                        plabel,
                        _clone_params(
                            base_job,
                            detector="watershed",
                            ws_threshold_method=ws_method,
                            ws_sauvola_window=sauv_win,
                            ws_sauvola_k=0.14,
                            ws_dark_objects=dark_flag,
                            ws_use_h_maxima=True,
                            ws_h_rel=0.25,
                            ws_min_circularity=0.60,
                            ws_max_eccentricity=0.75,
                            ws_use_taubin_fit=True,
                        ),
                    )
                )

    # Exact upper-bound step & weighted-work budget across ALL stages (never overflows past 100%!)
    p1_w_mult = 0.45 if use_p1_downscale else 1.0
    n_pre = len(profiles)
    work_pre = (0.12 if use_p1_downscale else 0.20) * n_pre
    n_p1 = len(phase1_jobs)
    work_p1 = sum(p1_w_mult * _ENGINE_WORK_WEIGHT.get(pp.detector, 1.0) for _, pp in phase1_jobs)

    n_promote = 0
    work_promote = 0.0
    if use_p1_downscale:
        k_prom = 2 if (mode_norm == "complete" and len(profiles) >= 2) else 1
        for eng in engines:
            n_promote += k_prom
            work_promote += k_prom * (0.20 + _ENGINE_WORK_WEIGHT.get(eng, 1.0))

    n_grid = 0
    work_grid = 0.0
    n_p2 = 0
    work_p2 = 0.0
    n_p3 = 0
    work_p3 = 0.0
    n_p4 = 0
    work_p4 = 0.0
    if mode_norm == "fast":
        n_p2 = len(engines)
        work_p2 = 0.05 * n_p2
    elif mode_norm == "thorough":
        for eng in engines:
            s_e, w_e = _schedule_budget(eng, diag, n_passes=1)
            n_p2 += s_e
            work_p2 += w_e
    else:  # complete
        for eng in engines:
            g_cnt = 10 if eng == "edcircles" else 9
            n_grid += g_cnt
            work_grid += g_cnt * _ENGINE_WORK_WEIGHT.get(eng, 1.0)
            n_starts_passes = 2 if len(profiles) >= 2 else 1
            s_e, w_e = _schedule_budget(eng, diag, n_passes=n_starts_passes)
            n_p2 += s_e
            work_p2 += w_e
            s_pp, w_pp = _preproc_finetune_budget(eng, diag)
            n_p3 += s_pp
            work_p3 += w_pp
        n_p4, work_p4 = _phase4_budget(engines, keep_radius_bounds)

    total_steps = max(1, n_pre + n_p1 + n_promote + n_grid + n_p2 + n_p3 + n_p4)
    work_total = max(0.1, work_pre + work_p1 + work_promote + work_grid + work_p2 + work_p3 + work_p4)
    done_steps = 0
    work_done = 0.0
    t_work_start: float | None = None

    def _emit(msg: str, finish: bool = False) -> None:
        if progress_cb is None:
            return
        elapsed = time.perf_counter() - t_start
        if finish:
            progress_cb(total_steps, total_steps, msg, elapsed, 0.0)
            return
        safe_done = min(done_steps, max(0, total_steps - 1))
        eta = -1.0
        if t_work_start is not None and work_done >= 0.8 and work_total > work_done:
            work_elapsed = max(0.05, time.perf_counter() - t_work_start)
            eta = work_elapsed * (work_total - work_done) / work_done
        progress_cb(safe_done, total_steps, msg, elapsed, eta)

    def _skip_budget(n_sk: int, w_sk: float) -> None:
        nonlocal total_steps, work_total
        total_steps = max(done_steps + 1, total_steps - max(0, n_sk))
        work_total = max(work_done + 0.05, work_total - max(0.0, w_sk))

    # 2. Compute preprocessing cache for Phase 1 (downscaled on >1.8 MP, full-res otherwise)
    preproc_cache: dict[str, tuple[np.ndarray, DetectionParams]] = {}
    preproc_p1_cache: dict[str, np.ndarray] = {}
    gray_by_key: dict[tuple[Any, ...], np.ndarray] = {}
    gray_cache_lock = threading.Lock()

    def _get_fullres_profile_gray(plabel: str) -> np.ndarray:
        if plabel in preproc_cache:
            return preproc_cache[plabel][0]
        pparams = profile_params_map[plabel]
        g_full = preprocess_image(roi_rgb, pparams)
        preproc_cache[plabel] = (g_full, pparams)
        with gray_cache_lock:
            gray_by_key[_preproc_cache_key(pparams)] = g_full
        return g_full

    for plabel, pparams in profiles:
        if _is_canceled():
            return AutoTuneResult(
                mode=mode_norm,
                scope=scope,
                diagnostics=diag,
                winner=None,
                engine_podium=[],
                total_tested=0,
                elapsed_s=time.perf_counter() - t_start,
                canceled=True,
            )
        if use_p1_downscale:
            p_scaled = _scale_params_for_p1(pparams, s_p1)
            preproc_p1_cache[plabel] = preprocess_image(roi_p1, p_scaled)
            work_done += 0.12
        else:
            g_cached = preprocess_image(roi_rgb, pparams)
            preproc_cache[plabel] = (g_cached, pparams)
            preproc_p1_cache[plabel] = g_cached
            gray_by_key[_preproc_cache_key(pparams)] = g_cached
            work_done += 0.20
        done_steps += 1
        _emit(f"Caching preprocessing: {plabel}…")

    t_work_start = time.perf_counter()
    extra_tested = 0
    all_candidates: list[AutoTuneCandidate] = []
    canceled = False

    n_workers = min(4, max(1, os.cpu_count() or 2), max(1, len(phase1_jobs)))

    def _run_batch_parallel(
        jobs: list[tuple[str, DetectionParams]],
        stage_prefix: str,
        downscaled: bool = False,
    ) -> list[AutoTuneCandidate]:
        nonlocal done_steps, work_done, canceled
        results: list[AutoTuneCandidate] = []
        if not jobs or _is_canceled():
            return results

        def _exec_job(plab: str, ppar_full: DetectionParams) -> AutoTuneCandidate:
            if downscaled:
                p_eval = _scale_params_for_p1(ppar_full, s_p1)
                c = _evaluate_candidate(plab, preproc_p1_cache[plab], p_eval, ref_field_p1)
                # Keep exact full-res params on candidate so promotion uses unscaled bounds
                c.params = DetectionParams.from_dict(ppar_full.to_dict())
                c.raw_dets = None
                return c
            return _evaluate_candidate(plab, _get_fullres_profile_gray(plab), ppar_full, ref_field)

        with ThreadPoolExecutor(max_workers=min(n_workers, len(jobs))) as pool:
            futures = [
                (pool.submit(_exec_job, plab, ppar), plab, ppar.detector)
                for plab, ppar in jobs
            ]
            w_m = 0.45 if downscaled else 1.0
            for fut, plab, det_name in futures:
                if _is_canceled():
                    canceled = True
                    for f_rem, _, _ in futures:
                        f_rem.cancel()
                    break
                cand = fut.result()
                results.append(cand)
                done_steps += 1
                work_done += w_m * _ENGINE_WORK_WEIGHT.get(det_name, 1.0)
                _emit(f"{stage_prefix}: {det_name} ({plab})…")
        return results

    # Group best results per engine (distinct preprocessing profiles)
    def _top_by_engine(cands: list[AutoTuneCandidate], k: int = 1) -> dict[str, list[AutoTuneCandidate]]:
        by_eng: dict[str, list[AutoTuneCandidate]] = {e: [] for e in engines}
        for c in cands:
            if c.detector in by_eng:
                by_eng[c.detector].append(c)
        out: dict[str, list[AutoTuneCandidate]] = {}
        for e, lst in by_eng.items():
            lst.sort(key=lambda c: c.objective, reverse=True)
            seen_pre: set[str] = set()
            picked: list[AutoTuneCandidate] = []
            for item in lst:
                if item.preproc_label not in seen_pre:
                    picked.append(item)
                    seen_pre.add(item.preproc_label)
                if len(picked) >= k:
                    break
            out[e] = picked
        return out

    # Execute Phase 1 screening in parallel
    p1_results = _run_batch_parallel(phase1_jobs, "Screening", downscaled=use_p1_downscale)
    if use_p1_downscale:
        extra_tested += len(p1_results)
        # Promote winning Phase-1 profiles to 100% full resolution before Phases 1b/2/3/4
        if not canceled and p1_results:
            k_prom = 2 if (mode_norm == "complete" and len(profiles) >= 2) else 1
            top_p1 = _top_by_engine(p1_results, k=k_prom)
            prom_jobs: list[tuple[str, DetectionParams]] = []
            for eng in engines:
                picked = top_p1.get(eng, [])
                if len(picked) < k_prom:
                    miss = k_prom - len(picked)
                    _skip_budget(miss, miss * (0.20 + _ENGINE_WORK_WEIGHT.get(eng, 1.0)))
                for c_p1 in picked:
                    prom_jobs.append((c_p1.preproc_label, c_p1.params))
            # Precompute only the promoted full-res preprocessings once
            for plab, _ in prom_jobs:
                if _is_canceled():
                    canceled = True
                    break
                _get_fullres_profile_gray(plab)
            if not canceled and prom_jobs:
                # Adjust work weight per promoted job to include 0.20 full-res preproc cost
                all_candidates.extend(_run_batch_parallel(prom_jobs, "Full-res seed", downscaled=False))
                work_done += 0.20 * len(prom_jobs)
    else:
        all_candidates.extend(p1_results)

    def _on_ascent_step(msg: str, w_item: float) -> None:
        nonlocal done_steps, work_done
        done_steps += 1
        work_done += w_item
        _emit(msg)

    # 4. Phase 1b, Phase 2, Phase 3 & Phase 4 refinement depending on mode (100% full resolution)
    if not canceled and all_candidates:
        if mode_norm == "fast":
            top1 = _top_by_engine(all_candidates, k=1)
            for eng in engines:
                lst = top1.get(eng, [])
                if not lst:
                    _skip_budget(1, 0.05)
                    continue
                if _is_canceled():
                    canceled = True
                    break
                seed = lst[0]
                cp = _clone_params(seed.params, use_radial_refinement=True, radial_search_px=2.5)
                if seed.raw_dets is not None:
                    cand = _postprocess_and_score(
                        seed.preproc_label,
                        _get_fullres_profile_gray(seed.preproc_label),
                        seed.raw_dets,
                        cp,
                        ref_field,
                        time.perf_counter(),
                    )
                else:
                    cand = _evaluate_candidate(
                        seed.preproc_label,
                        _get_fullres_profile_gray(seed.preproc_label),
                        cp,
                        ref_field,
                    )
                all_candidates.append(cand)
                done_steps += 1
                work_done += 0.05
                _emit(f"Radial refinement: {seed.detector}…")

        elif mode_norm == "thorough":
            top1 = _top_by_engine(all_candidates, k=1)
            for eng in engines:
                if _is_canceled():
                    canceled = True
                    break
                if not top1.get(eng):
                    s_e, w_e = _schedule_budget(eng, diag, n_passes=1)
                    _skip_budget(s_e, w_e)
                    continue
                seed = top1[eng][0]
                refined, n_t = _coordinate_ascent_engine(
                    seed,
                    _get_fullres_profile_gray(seed.preproc_label),
                    ref_field,
                    diag,
                    n_passes=1,
                    cancel_check=_is_canceled,
                    step_cb=_on_ascent_step,
                    skip_cb=_skip_budget,
                    max_workers=n_workers,
                )
                extra_tested += max(0, n_t - 1)
                all_candidates.append(refined)

        else:  # "complete"
            top2 = _top_by_engine(all_candidates, k=2)
            best_p1_obj = max((lst[0].objective for lst in top2.values() if lst), default=-1e9)
            grid_jobs: list[tuple[str, DetectionParams]] = []
            for eng in engines:
                seeds_eng = top2.get(eng, [])
                g_cnt = 10 if eng == "edcircles" else 9
                if not seeds_eng or (
                    len(engines) > 1
                    and best_p1_obj > 0.0
                    and seeds_eng[0].objective < 0.65 * best_p1_obj
                ):
                    _skip_budget(g_cnt, g_cnt * _ENGINE_WORK_WEIGHT.get(eng, 1.0))
                    continue
                seed = seeds_eng[0]
                plab = seed.preproc_label
                sp = seed.params
                if eng == "hough":
                    for p1 in (max(50.0, p1_est * 0.65), p1_est, min(380.0, p1_est * 1.45)):
                        for p2 in (0.68, 0.78, 0.88):
                            grid_jobs.append(
                                (plab, _clone_params(sp, hough_param1=p1, hough_param2=p2))
                            )
                elif eng == "edcircles":
                    grid_jobs.append((plab, _clone_params(sp, ed_pf_mode=True)))
                    for g_thr in (10, 20, 34):
                        for a_thr in (2, 4, 8):
                            grid_jobs.append(
                                (
                                    plab,
                                    _clone_params(
                                        sp,
                                        ed_pf_mode=False,
                                        ed_gradient_threshold=g_thr,
                                        ed_anchor_threshold=a_thr,
                                    ),
                                )
                            )
                elif eng == "watershed":
                    for k_val in (0.06, 0.14, 0.22):
                        for h_rel in (0.16, 0.25, 0.36):
                            grid_jobs.append(
                                (
                                    plab,
                                    _clone_params(
                                        sp,
                                        ws_threshold_method="sauvola",
                                        ws_sauvola_k=k_val,
                                        ws_h_rel=h_rel,
                                    ),
                                )
                            )
            all_candidates.extend(_run_batch_parallel(grid_jobs, "2D coupled search"))

            if not canceled:
                top2_refined = _top_by_engine(all_candidates, k=2)
                best_grid_obj = max(
                    (lst[0].objective for lst in top2_refined.values() if lst), default=-1e9
                )
                expected_passes = 2 if len(profiles) >= 2 else 1
                for eng in engines:
                    seeds_eng = top2_refined.get(eng, [])
                    if not seeds_eng:
                        s_m, w_m = _schedule_budget(eng, diag, expected_passes)
                        _skip_budget(s_m, w_m)
                        continue
                    eng_competitive = (
                        len(engines) == 1
                        or best_grid_obj <= 0.0
                        or seeds_eng[0].objective >= 0.70 * best_grid_obj
                    )
                    run_second = (
                        len(seeds_eng) >= 2
                        and eng_competitive
                        and seeds_eng[1].objective >= 0.85 * seeds_eng[0].objective
                    )
                    chosen_seeds = seeds_eng[:2] if run_second else seeds_eng[:1]
                    missing_passes = expected_passes - len(chosen_seeds)
                    if missing_passes > 0:
                        s_m, w_m = _schedule_budget(eng, diag, missing_passes)
                        _skip_budget(s_m, w_m)
                    for seed in chosen_seeds:
                        if _is_canceled():
                            canceled = True
                            break
                        refined, n_t = _coordinate_ascent_engine(
                            seed,
                            _get_fullres_profile_gray(seed.preproc_label),
                            ref_field,
                            diag,
                            n_passes=1,
                            cancel_check=_is_canceled,
                            step_cb=_on_ascent_step,
                            skip_cb=_skip_budget,
                            max_workers=n_workers,
                        )
                        extra_tested += max(0, n_t - 1)
                        all_candidates.append(refined)

            # Phase 3 (Complete): preprocessing fine-tuning on competitive engines (>=75% of leader)
            if not canceled:
                top1_p2 = _top_by_engine(all_candidates, k=1)
                best_p2_obj = max(
                    (lst[0].objective for lst in top1_p2.values() if lst), default=-1e9
                )
                for eng in engines:
                    if _is_canceled():
                        canceled = True
                        break
                    seeds_p3 = top1_p2.get(eng, [])
                    is_competitive = (
                        bool(seeds_p3)
                        and (
                            len(engines) == 1
                            or best_p2_obj <= 0.0
                            or seeds_p3[0].objective >= 0.75 * best_p2_obj
                        )
                    )
                    if not is_competitive:
                        s_pp, w_pp = _preproc_finetune_budget(eng, diag)
                        _skip_budget(s_pp, w_pp)
                        continue
                    pp_refined, n_pp = _finetune_preproc_for_engine(
                        seeds_p3[0],
                        roi_rgb,
                        gray_by_key,
                        gray_cache_lock,
                        ref_field,
                        diag,
                        cancel_check=_is_canceled,
                        step_cb=_on_ascent_step,
                        skip_cb=_skip_budget,
                        max_workers=n_workers,
                    )
                    extra_tested += max(0, n_pp - 1)
                    all_candidates.append(pp_refined)

            # Phase 4 (Complete): radius-bounds guard + +/- half-step local zoom on winning engine
            if not canceled:
                top1_p3 = _top_by_engine(all_candidates, k=1)
                p3_list = [lst[0] for lst in top1_p3.values() if lst]
                p3_list.sort(key=lambda c: c.objective, reverse=True)
                if p3_list:
                    zoomed, n_z = _run_phase4_local_zoom(
                        p3_list[0],
                        roi_rgb,
                        gray_by_key,
                        gray_cache_lock,
                        ref_field,
                        keep_radius_bounds=keep_radius_bounds,
                        budget_steps=n_p4,
                        budget_work=work_p4,
                        cancel_check=_is_canceled,
                        step_cb=_on_ascent_step,
                        skip_cb=_skip_budget,
                        max_workers=n_workers,
                    )
                    extra_tested += max(0, n_z - 1)
                    all_candidates.append(zoomed)
                else:
                    _skip_budget(n_p4, work_p4)

    # Clear cached raw_dets on returned podium to keep memory lean
    podium_map = _top_by_engine(all_candidates, k=1)
    podium = [lst[0] for lst in podium_map.values() if lst]
    podium.sort(key=lambda c: c.objective, reverse=True)
    for c in podium:
        c.raw_dets = None
    winner = podium[0] if (podium and podium[0].count > 0) else None

    elapsed_s = time.perf_counter() - t_start
    total_steps = max(1, done_steps)
    _emit("Auto-Tune complete.", finish=True)
    return AutoTuneResult(
        mode=mode_norm,
        scope=scope,
        diagnostics=diag,
        winner=winner,
        engine_podium=podium,
        total_tested=len(all_candidates) + extra_tested,
        elapsed_s=elapsed_s,
        canceled=canceled,
    )
