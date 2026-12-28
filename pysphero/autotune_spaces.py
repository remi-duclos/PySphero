"""Declarative parameter spaces, image diagnostics, and Sobol sampling for PySphero Auto-Tune.

Separates search-space geometry and diagnostic estimation from the optimization
engine (``autotune.py``), ensuring:
- Strict statelessness (no stale GUI widget values leak into Auto-Tune).
- Full-fidelity pixel-parameter scaling when multi-resolution screening is used.
- Stratified low-discrepancy Sobol sampling across coupled (preprocessing, engine)
  dimensions so no engine is ever evaluated only at a single hardcoded default.
- Bidirectional radius-bounds proposals (both widening AND tightening) to handle
  both bimodal tails and spurious small-speck / large-aggregate outliers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2 as cv
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import qmc

from .detection import _detect_edcircles, _extract_channel, _suppress_overlaps
from .models import DetectionParams
from .quality import ReferenceQualityField


@dataclass
class ImageDiagnostics:
    """Fast upfront image diagnostics guiding Auto-Tune parameter spaces."""

    raw_noise_sigma: float
    shading_ratio: float
    grad_p90: float
    dark_objects: bool
    polarity_ambiguous: bool
    est_min_r: int
    est_max_r: int
    est_median_r: float
    radius_source: str


def clone_params(base: DetectionParams, **overrides: Any) -> DetectionParams:
    """Return a clean deep copy of ``DetectionParams`` with explicit field overrides."""
    d = base.to_dict()
    d.update(overrides)
    return DetectionParams.from_dict(d)


def edcircles_available() -> bool:
    """Return True if OpenCV ximgproc EdgeDrawing/EDCircles is installed."""
    return bool(hasattr(cv, "ximgproc") and hasattr(cv.ximgproc, "createEdgeDrawing"))


def preproc_cache_key(p: DetectionParams) -> tuple[Any, ...]:
    """Canonical hashable key capturing every parameter that affects ``preprocess_image``."""
    return (
        p.color_channel,
        bool(p.invert_image),
        p.background_correction,
        int(p.background_radius),
        bool(p.use_contrast_stretch),
        round(float(p.stretch_low_pct), 2),
        round(float(p.stretch_high_pct), 2),
        round(float(p.gamma), 3),
        bool(p.use_clahe),
        round(float(p.clahe_clip_limit), 2),
        int(p.clahe_tile_size),
        p.blur_method,
        int(p.blur_ksize),
        round(float(p.bilateral_sigma_color), 1),
        round(float(p.bilateral_sigma_space), 1),
        bool(p.use_unsharp_mask),
        round(float(p.unsharp_radius), 2),
        round(float(p.unsharp_amount), 2),
    )


def format_preproc_label(p: DetectionParams) -> str:
    """Compact human-readable summary of active preprocessing settings."""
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
        parts.append("Stretch")
    if abs(float(p.gamma) - 1.0) > 1e-2:
        parts.append(f"γ={float(p.gamma):.2g}")
    if p.use_clahe:
        parts.append(f"CLAHE({float(p.clahe_clip_limit):.1f})")
    if p.blur_method == "median":
        parts.append(f"Med {int(p.blur_ksize)}")
    elif p.blur_method == "gaussian":
        parts.append(f"Gauss {int(p.blur_ksize)}")
    elif p.blur_method == "bilateral":
        parts.append(f"Bilat {int(p.blur_ksize)}")
    if p.use_unsharp_mask:
        parts.append("Unsharp")
    return " + ".join(parts) if parts else "Raw"


def diagnose_image(
    roi_rgb: np.ndarray,
    base_params: DetectionParams,
    ref_field: ReferenceQualityField,
    keep_radius_bounds: bool = False,
) -> ImageDiagnostics:
    """Measure noise, shading, physical polarity, and characteristic sphere radius range."""
    ref_gray = _extract_channel(roi_rgb, base_params.color_channel)
    h, w = ref_gray.shape[:2]

    # 1. Illumination shading ratio (measured at 1/4 scale for speed)
    sw, sh = max(32, w // 4), max(32, h // 4)
    small = cv.resize(ref_gray, (sw, sh), interpolation=cv.INTER_AREA).astype(np.float32)
    k_bg = max(15, (min(sw, sh) // 6) | 1)
    bg_est = cv.GaussianBlur(small, (k_bg, k_bg), 0)
    dyn_range = max(1.0, float(np.percentile(small, 95) - np.percentile(small, 5)))
    shading_ratio = float(np.percentile(bg_est, 92) - np.percentile(bg_est, 8)) / dyn_range

    # 2. Typical strong gradient magnitude
    grad_p90 = float(np.percentile(ref_field.gmag, 90))

    # 3. Initial intensity-histogram polarity prior (may be refined physically by probe circles)
    otsu_thr, _ = cv.threshold(ref_gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    median_val = float(np.median(ref_gray))
    frac_bright = float(np.mean(ref_gray > otsu_thr))
    dark_objects = (median_val > float(otsu_thr)) or (frac_bright >= 0.56)
    polarity_ambiguous = abs(frac_bright - 0.50) < 0.16

    max_allowed_r = max(12, min(h, w) // 5)
    probe_radii: list[float] = []
    probe_pol_signs: list[float] = []
    radius_source = "EDCircles probe"

    # Probe A: Adaptive-threshold EDCircles (plus Parameter-Free fallback if few found)
    if edcircles_available():
        probe_gray = (
            cv.bilateralFilter(ref_gray, 7, max(20.0, ref_field.raw_sigma * 1.4), 5.0)
            if ref_field.raw_sigma >= 12.0
            else cv.medianBlur(ref_gray, 3)
        )
        g_thr_adapt = max(8, min(32, int(round(ref_field.edge_scale * 1.15))))
        probe_configs = [
            {"ed_pf_mode": False, "ed_gradient_threshold": g_thr_adapt, "ed_anchor_threshold": 4},
            {"ed_pf_mode": True},
        ]
        best_good_r: list[float] = []
        best_good_pol: list[float] = []
        best_raw_r: list[float] = []
        for cfg in probe_configs:
            p_probe = clone_params(
                base_params,
                detector="edcircles",
                min_radius_px=3,
                max_radius_px=max_allowed_r,
                ed_nfa_validation=True,
                ed_min_aspect_ratio=0.75,
                **cfg,
            )
            raw_ed, _ = _detect_edcircles(probe_gray, p_probe)
            if not raw_ed:
                continue
            raw_ed = _suppress_overlaps(raw_ed, 0.35)
            det_scores = ref_field.score_individual_detailed(raw_ed)
            valid_m = det_scores["valid"]
            q_arr = det_scores["q"]
            u_arr = det_scores["U"]
            a_arr = det_scores["A"]
            pol_arr = det_scores["pol_sign"]

            good_mask = valid_m & (q_arr >= 0.40) & (u_arr >= 0.45) & (a_arr >= 0.60)
            good_r = [float(raw_ed[i]["radius_px"]) for i in np.flatnonzero(good_mask)]
            good_pol = [float(pol_arr[i]) for i in np.flatnonzero(good_mask)]
            if len(good_r) > len(best_good_r):
                best_good_r = good_r
                best_good_pol = good_pol
            if len(raw_ed) > len(best_raw_r):
                best_raw_r = [float(d["radius_px"]) for d in raw_ed]
            if len(best_good_r) >= 12:
                break

        if len(best_good_r) >= 5:
            probe_radii = best_good_r
            probe_pol_signs = best_good_pol
        elif len(best_raw_r) >= 8:
            probe_radii = best_raw_r

    # Physical polarity refinement from outward radial gradient sign of high-quality probe circles:
    # Works accurately even on 80%-packed monolayers where Otsu area balance fails!
    if len(probe_pol_signs) >= 5:
        mean_pol = float(np.mean(probe_pol_signs))
        if abs(mean_pol) >= 0.45:
            dark_objects = mean_pol > 0.0
            polarity_ambiguous = abs(mean_pol) < 0.72
        else:
            polarity_ambiguous = True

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

    # Probe B: Fallback EDT peak heights on Otsu foreground if EDCircles found too few spheres
    if len(probe_radii) < 5:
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
        est_min = max(3, int(math.floor(0.72 * r05)))
        est_max = min(max_allowed_r, max(est_min + 8, int(math.ceil(1.50 * r95))))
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


def make_clean_base_params(base_params: DetectionParams, diag: ImageDiagnostics) -> DetectionParams:
    """Create a strictly stateless canonical parameter baseline for Auto-Tune.

    Resets EVERY preprocessing, detection, and post-filter parameter explicitly so
    previous UI settings never leak into Auto-Tune, while strictly preserving user
    scale calibration, display unit, ROI crop, color channel, border settings, and
    Stats/Style preferences.
    """
    bg_rad = max(25, min(151, int(round(diag.est_max_r * 2.4)) | 1))
    sauv_win = max(21, min(181, int(round(diag.est_median_r * 4.5)) | 1))
    bilat_sig_c = round(max(25.0, min(80.0, diag.raw_noise_sigma * 2.2)), 1)
    p1_est = max(60.0, min(320.0, round(diag.grad_p90 * 3.5, -1)))
    min_dist = max(4.0, round(1.5 * diag.est_min_r, 1))
    ws_peak_dist = max(5, int(round(0.95 * diag.est_median_r)))
    ws_open = 1 if diag.est_median_r >= 6.0 else 0

    return clone_params(
        base_params,
        # Preprocessing (explicitly reset)
        invert_image=False,
        background_correction="none",
        background_radius=bg_rad,
        use_contrast_stretch=False,
        stretch_low_pct=1.0,
        stretch_high_pct=99.0,
        gamma=1.0,
        use_clahe=False,
        clahe_clip_limit=2.0,
        clahe_tile_size=8,
        blur_method="bilateral" if diag.raw_noise_sigma >= 12.0 else "median",
        blur_ksize=7 if diag.raw_noise_sigma >= 12.0 else 3,
        bilateral_sigma_color=bilat_sig_c,
        bilateral_sigma_space=6.0,
        use_unsharp_mask=False,
        unsharp_radius=2.0,
        unsharp_amount=1.0,
        # Detection geometry & engines (explicitly reset)
        min_radius_px=diag.est_min_r,
        max_radius_px=diag.est_max_r,
        hough_dp=1.5,
        hough_min_dist=min_dist,
        hough_param1=p1_est,
        hough_param2=0.80,
        ed_pf_mode=False,
        ed_gradient_threshold=20,
        ed_anchor_threshold=4,
        ed_nfa_validation=True,
        ed_min_aspect_ratio=0.78,
        ws_threshold_method="sauvola",
        ws_manual_threshold=128,
        ws_sauvola_window=sauv_win,
        ws_sauvola_k=0.14,
        ws_adaptive_block_size=sauv_win,
        ws_adaptive_c=10.0,
        ws_dark_objects=diag.dark_objects,
        ws_use_h_maxima=True,
        ws_h_rel=0.25,
        ws_min_distance=ws_peak_dist,
        ws_min_circularity=0.68,
        ws_max_eccentricity=0.72,
        ws_morph_open_radius=ws_open,
        ws_use_taubin_fit=True,
        # Post-filtering (explicitly reset)
        use_radial_refinement=True,
        radial_search_px=2.5,
        min_contrast=0.0,
        nms_max_overlap=0.30,
    )


def scale_params(p: DetectionParams, scale: float) -> DetectionParams:
    """Proportionally scale ALL pixel-unit detection & preprocessing parameters.

    Includes blur kernels, bilateral spatial sigma, unsharp radius, radial search,
    morphological opening radius, background radius, and detector geometry so
    multi-resolution screening stays physically consistent with full resolution.
    """
    if abs(scale - 1.0) < 1e-4:
        return clone_params(p)

    min_r_s = max(3, int(round(p.min_radius_px * scale)))
    max_r_s = (
        max(min_r_s + 4, int(round(p.max_radius_px * scale)))
        if int(p.max_radius_px) > 0
        else 0
    )
    blur_k_s = int(p.blur_ksize)
    if p.blur_method != "none":
        blur_k_s = max(3, int(round(p.blur_ksize * scale)) | 1)
    open_r_s = int(p.ws_morph_open_radius)
    if open_r_s > 0:
        open_r_s = max(1, int(round(open_r_s * scale)))

    return clone_params(
        p,
        min_radius_px=min_r_s,
        max_radius_px=max_r_s,
        hough_min_dist=max(3.0, round(float(p.hough_min_dist) * scale, 1)),
        background_radius=max(15, int(round(p.background_radius * scale)) | 1),
        blur_ksize=blur_k_s,
        bilateral_sigma_space=max(1.5, round(float(p.bilateral_sigma_space) * scale, 1)),
        unsharp_radius=max(0.8, round(float(p.unsharp_radius) * scale, 2)),
        ws_sauvola_window=max(15, int(round(p.ws_sauvola_window * scale)) | 1),
        ws_adaptive_block_size=max(15, int(round(p.ws_adaptive_block_size * scale)) | 1),
        ws_min_distance=max(3, int(round(p.ws_min_distance * scale))),
        ws_morph_open_radius=open_r_s,
        radial_search_px=max(0.5, round(float(p.radial_search_px) * scale, 1)),
    )


def _pick_weighted(u: float, choices: list[tuple[float, Any]]) -> Any:
    """Deterministically map a uniform value u in [0, 1) onto weighted discrete choices."""
    acc = 0.0
    for w, val in choices:
        acc += w
        if u < acc:
            return val
    return choices[-1][1]


def build_sobol_candidates(
    engine: str,
    clean_base: DetectionParams,
    diag: ImageDiagnostics,
    n_sobol_pow2: int = 4,
    seed: int = 42,
) -> list[DetectionParams]:
    """Generate stratified Sobol quasi-random candidates + diagnostic anchors for one engine.

    Jointly samples preprocessing and engine thresholds so no engine is prematurely
    judged on a single hardcoded default.
    """
    rb_mode = "rolling_ball_bright" if diag.dark_objects else "rolling_ball_dark"
    hat_mode = "blackhat" if diag.dark_objects else "tophat"
    bg_rad = int(clean_base.background_radius)
    hat_rad = max(15, min(101, int(round(diag.est_max_r * 1.45)) | 1))
    bilat_sig_c = float(clean_base.bilateral_sigma_color)
    p1_est = float(clean_base.hough_param1)
    sauv_win = int(clean_base.ws_sauvola_window)

    # 1. Two clean diagnostic anchor points per engine (default clean + shading/contrast normalized)
    anchors: list[DetectionParams] = []
    p_a1 = clone_params(clean_base, detector=engine)
    p_a2 = clone_params(
        clean_base,
        detector=engine,
        background_correction="divide_gaussian" if diag.shading_ratio > 0.22 else rb_mode,
        use_clahe=True,
        clahe_clip_limit=2.0,
    )
    anchors.extend([p_a1, p_a2])
    if engine == "edcircles":
        anchors.append(clone_params(clean_base, detector="edcircles", ed_pf_mode=True))
    elif engine == "watershed":
        anchors.append(
            clone_params(
                clean_base,
                detector="watershed",
                ws_threshold_method="otsu",
                blur_method="gaussian",
                blur_ksize=5,
            )
        )

    # 2. Stratified Sobol points across coupled (shared-cache preprocessing, engine) space.
    # Quantizing preprocessing choices onto a compact shared canonical grid gives ~85% LRU
    # cache hit rate across all 3 engines while preserving full joint exploration!
    dim = 11 if engine == "watershed" else 9
    sampler = qmc.Sobol(d=dim, scramble=True, seed=seed + {"hough": 0, "edcircles": 17, "watershed": 31}.get(engine, 0))
    samples = sampler.random_base2(m=max(2, int(n_sobol_pow2)))

    noisy = diag.raw_noise_sigma >= 12.0
    if noisy:
        blur_choices = [
            (0.45, ("bilateral", 7)),
            (0.30, ("median", 5)),
            (0.25, ("gaussian", 5)),
        ]
    else:
        blur_choices = [
            (0.40, ("median", 3)),
            (0.35, ("gaussian", 5)),
            (0.15, ("bilateral", 7)),
            (0.10, ("none", 3)),
        ]

    bg_choices = [
        (0.50, ("none", bg_rad)),
        (0.22, ("divide_gaussian", bg_rad)),
        (0.16, (rb_mode, bg_rad)),
        (0.12, (hat_mode, hat_rad)),
    ]

    candidates: list[DetectionParams] = list(anchors)
    seen = {c.to_dict().__repr__() for c in candidates}

    for row in samples:
        u = [float(x) for x in row]

        # Shared preprocessing dimensions u[0..4] (canonical quantized values for high cache reuse)
        bg_corr, bg_r = _pick_weighted(u[0], bg_choices)
        ov: dict[str, Any] = {
            "detector": engine,
            "background_correction": bg_corr,
            "background_radius": bg_r,
        }

        # u[1]: contrast & gamma (shared discrete levels for cross-engine LRU cache hits)
        if u[1] < 0.40:
            ov.update(use_contrast_stretch=False, use_clahe=False, gamma=1.0)
        elif u[1] < 0.62:
            g_val = 0.80 if u[1] < 0.51 else 1.30
            ov.update(use_contrast_stretch=False, use_clahe=False, gamma=g_val)
        elif u[1] < 0.82:
            ov.update(use_contrast_stretch=False, use_clahe=True, clahe_clip_limit=2.0, gamma=1.0)
        else:
            ov.update(use_contrast_stretch=True, use_clahe=False, gamma=1.0)

        # u[2]: denoising
        b_meth, b_k = _pick_weighted(u[2], blur_choices)
        ov.update(blur_method=b_meth, blur_ksize=b_k, bilateral_sigma_color=bilat_sig_c)

        # u[3]: unsharp mask
        if u[3] >= 0.80:
            ov.update(use_unsharp_mask=True, unsharp_radius=2.0, unsharp_amount=1.0)
        else:
            ov.update(use_unsharp_mask=False)

        # u[4]: radial refinement
        if u[4] >= 0.35:
            sr = round(1.5 + ((u[4] - 0.35) / 0.65) * 2.0, 1)
            ov.update(use_radial_refinement=True, radial_search_px=sr)
        else:
            ov.update(use_radial_refinement=False)

        # Engine-specific coupled dimensions u[5..]
        if engine == "hough":
            p2 = round(0.66 + u[5] * 0.25, 2)
            p1 = max(35.0, min(420.0, round(p1_est * (0.55 + u[6] * 1.00), 1)))
            md = max(3.0, round(diag.est_min_r * (1.15 + u[7] * 0.95), 1))
            # Avoid dp=1.0 during broad Sobol sweep when radii >= 9 px (5-8x slower on multi-MP images)
            dp_opts = (1.0, 1.25, 1.5, 2.0) if diag.est_median_r <= 8.5 else (1.25, 1.5, 2.0)
            dp = dp_opts[min(len(dp_opts) - 1, int(u[8] * len(dp_opts)))]
            ov.update(hough_param2=p2, hough_param1=p1, hough_min_dist=md, hough_dp=dp)

        elif engine == "edcircles":
            pf = u[5] < 0.25
            g_thr = int(round(8 + u[6] * 38))
            a_thr = int(round(1 + u[7] * 9))
            asp = round(0.68 + u[8] * 0.20, 2)
            ov.update(
                ed_pf_mode=pf,
                ed_gradient_threshold=g_thr,
                ed_anchor_threshold=a_thr,
                ed_min_aspect_ratio=asp,
            )

        else:  # watershed
            ws_meth = _pick_weighted(u[5], [(0.50, "sauvola"), (0.25, "otsu"), (0.25, "adaptive")])
            s_k = round(0.05 + u[6] * 0.19, 2)
            ad_c = round(6.0 + u[6] * 10.0, 1)
            use_h = u[7] < 0.80
            h_rel = round(0.15 + (u[7] / 0.80) * 0.27, 2) if use_h else 0.25
            peak_d = max(4, int(round(diag.est_median_r * (0.75 + ((u[7] - 0.80) / 0.20) * 0.50)))) if not use_h else int(clean_base.ws_min_distance)
            open_opts = (0, 1, 2) if diag.est_median_r < 6.0 else (1, 2)
            open_r = open_opts[min(len(open_opts) - 1, int(u[8] * len(open_opts)))]
            min_circ = round(0.64 + u[9] * 0.18, 2)
            max_ecc = round(0.76 - u[9] * 0.20, 2)
            if bg_corr == "blackhat":
                dark_flag = False
            elif diag.polarity_ambiguous:
                dark_flag = u[10] < 0.50
            else:
                dark_flag = diag.dark_objects

            ov.update(
                ws_threshold_method=ws_meth,
                ws_sauvola_window=sauv_win,
                ws_sauvola_k=s_k,
                ws_adaptive_block_size=sauv_win,
                ws_adaptive_c=ad_c,
                ws_use_h_maxima=use_h,
                ws_h_rel=h_rel,
                ws_min_distance=peak_d,
                ws_morph_open_radius=open_r,
                ws_min_circularity=min_circ,
                ws_max_eccentricity=max_ecc,
                ws_dark_objects=dark_flag,
            )

        cand_p = clone_params(clean_base, **ov)
        sig = cand_p.to_dict().__repr__()
        if sig not in seen:
            seen.add(sig)
            candidates.append(cand_p)

    return candidates


def build_coupled_2d_variants(
    engine: str, cur: DetectionParams, diag: ImageDiagnostics
) -> list[dict[str, Any]]:
    """Build a compact 3x3 coupled 2D grid around the engine's primary correlated pair."""
    variants: list[dict[str, Any]] = []
    if engine == "hough":
        p1 = float(cur.hough_param1)
        p2 = float(cur.hough_param2)
        for f1 in (0.75, 1.0, 1.30):
            for dp2 in (-0.06, 0.0, 0.06):
                variants.append(
                    {
                        "hough_param1": max(35.0, min(420.0, round(p1 * f1, 1))),
                        "hough_param2": round(max(0.55, min(0.95, p2 + dp2)), 2),
                    }
                )
    elif engine == "edcircles":
        variants.append({"ed_pf_mode": True})
        g0 = int(cur.ed_gradient_threshold)
        a0 = int(cur.ed_anchor_threshold)
        for dg in (-8, 0, 10):
            for da in (-2, 0, 3):
                variants.append(
                    {
                        "ed_pf_mode": False,
                        "ed_gradient_threshold": max(4, min(80, g0 + dg)),
                        "ed_anchor_threshold": max(1, min(20, a0 + da)),
                    }
                )
    else:  # watershed
        h0 = float(cur.ws_h_rel)
        if cur.ws_threshold_method == "adaptive":
            c0 = float(cur.ws_adaptive_c)
            for dc in (-3.0, 0.0, 4.0):
                for dh in (-0.08, 0.0, 0.09):
                    variants.append(
                        {
                            "ws_threshold_method": "adaptive",
                            "ws_adaptive_c": round(max(2.0, min(24.0, c0 + dc)), 1),
                            "ws_use_h_maxima": True,
                            "ws_h_rel": round(max(0.10, min(0.55, h0 + dh)), 2),
                        }
                    )
        else:
            k0 = float(cur.ws_sauvola_k)
            for dk in (-0.05, 0.0, 0.06):
                for dh in (-0.08, 0.0, 0.09):
                    variants.append(
                        {
                            "ws_threshold_method": "sauvola",
                            "ws_sauvola_k": round(max(0.03, min(0.35, k0 + dk)), 2),
                            "ws_use_h_maxima": True,
                            "ws_h_rel": round(max(0.10, min(0.55, h0 + dh)), 2),
                        }
                    )
    return variants


def build_engine_refinement_axes(
    engine: str, cur: DetectionParams, diag: ImageDiagnostics
) -> list[tuple[str, bool, list[dict[str, Any]]]]:
    """Return ``(axis_name, post_only, variants)`` schedule for one engine."""
    base_min_dist = max(4.0, round(1.5 * cur.min_radius_px, 1))
    sauv_base_win = max(21, min(181, int(round(diag.est_median_r * 4.5)) | 1))
    ws_peak_dist = max(5, int(round(0.95 * diag.est_median_r)))

    if engine == "hough":
        p1_mid = max(60.0, min(320.0, round(diag.grad_p90 * 3.5, -1)))
        dp_vals = (1.0, 1.25, 1.5, 2.0) if diag.est_median_r <= 8.5 else (1.25, 1.5, 2.0)
        return [
            ("param2", False, [{"hough_param2": v} for v in (0.66, 0.74, 0.80, 0.86, 0.92)]),
            (
                "param1",
                False,
                [{"hough_param1": max(35.0, min(420.0, round(p1_mid * f, 1)))} for f in (0.60, 0.90, 1.20, 1.55)],
            ),
            (
                "minDist",
                False,
                [{"hough_min_dist": max(3.0, round(base_min_dist * f, 1))} for f in (0.75, 1.0, 1.30)],
            ),
            ("dp", False, [{"hough_dp": v} for v in dp_vals]),
        ]

    if engine == "edcircles":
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
        ]

    # Watershed v2
    open_opts = (0, 1, 2) if diag.est_median_r < 6.0 else (1, 2)
    return [
        (
            "thresholding",
            False,
            [
                {"ws_threshold_method": "otsu"},
                {"ws_threshold_method": "sauvola", "ws_sauvola_window": sauv_base_win, "ws_sauvola_k": 0.08},
                {"ws_threshold_method": "sauvola", "ws_sauvola_window": sauv_base_win, "ws_sauvola_k": 0.16},
                {"ws_threshold_method": "adaptive", "ws_adaptive_block_size": sauv_base_win, "ws_adaptive_c": 10.0},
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
            [{"ws_sauvola_window": max(15, int(round(sauv_base_win * f)) | 1)} for f in (0.7, 1.0, 1.4)],
        ),
        ("morph opening", False, [{"ws_morph_open_radius": v} for v in open_opts]),
        ("Taubin fit", False, [{"ws_use_taubin_fit": True}, {"ws_use_taubin_fit": False}]),
        ("min circularity", True, [{"ws_min_circularity": v} for v in (0.62, 0.70, 0.76, 0.82)]),
        ("max eccentricity", True, [{"ws_max_eccentricity": v} for v in (0.55, 0.65, 0.72, 0.78)]),
    ]


def build_post_filter_axes() -> list[tuple[str, bool, list[dict[str, Any]]]]:
    """Instant post-only sweep over radial refinement, unified contrast, and NMS overlap."""
    return [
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
        ("min contrast", True, [{"min_contrast": v} for v in (0.0, 10.0, 20.0, 35.0, 50.0)]),
        ("NMS overlap", True, [{"nms_max_overlap": v} for v in (0.15, 0.25, 0.35)]),
    ]


def build_preproc_refinement_axes(
    cur: DetectionParams, diag: ImageDiagnostics
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Return preprocessing fine-tuning axes (allowing CLAHE + Stretch combinations cleanly)."""
    bg_rad = max(25, min(151, int(round(diag.est_max_r * 2.4)) | 1))
    hat_rad = max(15, min(101, int(round(diag.est_max_r * 1.45)) | 1))
    rb_mode = "rolling_ball_bright" if diag.dark_objects else "rolling_ball_dark"
    hat_mode = "blackhat" if diag.dark_objects else "tophat"
    bilat_sig_c = round(max(25.0, min(80.0, diag.raw_noise_sigma * 2.2)), 1)

    bg_variants: list[dict[str, Any]] = [
        {"background_correction": "none"},
        {"background_correction": "divide_gaussian", "background_radius": bg_rad},
        {"background_correction": rb_mode, "background_radius": bg_rad},
        {"background_correction": hat_mode, "background_radius": hat_rad},
    ]
    if cur.detector == "watershed" and hat_mode == "blackhat":
        bg_variants[-1]["ws_dark_objects"] = False

    return [
        ("background", bg_variants),
        ("gamma", [{"gamma": g} for g in (0.80, 1.0, 1.30)]),
        (
            "CLAHE",
            [
                {"use_clahe": False},
                {"use_clahe": True, "clahe_clip_limit": 2.0, "clahe_tile_size": 8},
                {"use_clahe": True, "clahe_clip_limit": 3.0, "clahe_tile_size": 8},
            ],
        ),
        (
            "contrast stretch",
            [
                {"use_contrast_stretch": False},
                {"use_contrast_stretch": True, "stretch_low_pct": 1.0, "stretch_high_pct": 99.0},
            ],
        ),
        (
            "denoising",
            [
                {"blur_method": "none"},
                {"blur_method": "median", "blur_ksize": 3},
                {"blur_method": "median", "blur_ksize": 5},
                {"blur_method": "gaussian", "blur_ksize": 5},
                {"blur_method": "bilateral", "blur_ksize": 7, "bilateral_sigma_color": bilat_sig_c},
            ],
        ),
        (
            "unsharp mask",
            [
                {"use_unsharp_mask": False},
                {"use_unsharp_mask": True, "unsharp_radius": 2.0, "unsharp_amount": 1.0},
            ],
        ),
    ]


def build_radius_bounds_variants(
    cur: DetectionParams,
    detected_radii: list[float],
    max_allowed_r: int,
) -> list[dict[str, Any]]:
    """Build BIDIRECTIONAL radius-bounds candidates (both widening AND tightening!).

    Tightening ``min_radius_px`` upwards eliminates spurious small-speck tails while
    tightening ``max_radius_px`` downwards suppresses large aggregate circles;
    widening captures bimodal tails missed by the initial diagnostic probe.
    """
    cur_min = int(cur.min_radius_px)
    cur_max = int(cur.max_radius_px) if int(cur.max_radius_px) > 0 else max_allowed_r
    variants: list[dict[str, Any]] = []

    def _min_variant(new_min: int) -> dict[str, Any]:
        ov: dict[str, Any] = {"min_radius_px": new_min}
        if cur.detector == "hough":
            # Keep hough_min_dist consistent when min_radius changes
            ratio = float(cur.hough_min_dist) / max(1.0, float(cur_min))
            ov["hough_min_dist"] = max(3.0, round(new_min * max(1.1, min(2.2, ratio)), 1))
        return ov

    # 1. Widen min_r downward (bimodal small-sphere tail)
    lo_down = max(3, int(round(cur_min * 0.65)))
    if lo_down < cur_min:
        variants.append(_min_variant(lo_down))

    # 2. Tighten min_r upward (cut off small noise specks!)
    lo_up_cand = min(cur_max - 4, max(cur_min + 2, int(round(cur_min * 1.45))))
    if lo_up_cand > cur_min and lo_up_cand < cur_max - 3:
        variants.append(_min_variant(lo_up_cand))
    if len(detected_radii) >= 15:
        r15 = float(np.percentile(detected_radii, 15.0))
        lo_tail = min(cur_max - 4, max(cur_min + 2, int(round(r15 * 0.92))))
        if lo_tail > cur_min and lo_tail != lo_up_cand and lo_tail < cur_max - 3:
            variants.append(_min_variant(lo_tail))

    # 3. Widen max_r upward (bimodal large-sphere tail)
    hi_up = min(max_allowed_r, max(cur_max + 6, int(round(cur_max * 1.35))))
    if hi_up > cur_max:
        variants.append({"max_radius_px": hi_up})

    # 4. Tighten max_r downward (cut off large aggregate circles!)
    hi_down = max(cur_min + 6, int(round(cur_max * 0.78)))
    if hi_down < cur_max:
        variants.append({"max_radius_px": hi_down})

    return variants


def build_local_polish_axes(cur: DetectionParams) -> list[tuple[str, bool, list[dict[str, Any]]]]:
    """Fine +/- half-step continuous polish around the winning configuration."""
    det = cur.detector
    axes: list[tuple[str, bool, list[dict[str, Any]]]] = []
    if det == "hough":
        p2 = float(cur.hough_param2)
        p1 = float(cur.hough_param1)
        md = float(cur.hough_min_dist)
        axes.extend(
            [
                (
                    "param2 fine",
                    False,
                    [
                        {"hough_param2": round(max(0.50, min(0.96, p2 - 0.03)), 2)},
                        {"hough_param2": round(max(0.50, min(0.96, p2 + 0.03)), 2)},
                    ],
                ),
                (
                    "param1 fine",
                    False,
                    [
                        {"hough_param1": max(25.0, round(p1 * 0.88, 1))},
                        {"hough_param1": min(500.0, round(p1 * 1.12, 1))},
                    ],
                ),
                (
                    "minDist fine",
                    False,
                    [
                        {"hough_min_dist": max(2.5, round(md * 0.88, 1))},
                        {"hough_min_dist": round(md * 1.12, 1)},
                    ],
                ),
            ]
        )
    elif det == "edcircles" and not cur.ed_pf_mode:
        g_t = int(cur.ed_gradient_threshold)
        a_t = int(cur.ed_anchor_threshold)
        axes.extend(
            [
                (
                    "gradient fine",
                    False,
                    [
                        {"ed_gradient_threshold": max(3, g_t - 3)},
                        {"ed_gradient_threshold": min(120, g_t + 3)},
                    ],
                ),
                (
                    "anchor fine",
                    False,
                    [
                        {"ed_anchor_threshold": max(0, a_t - 1)},
                        {"ed_anchor_threshold": min(50, a_t + 1)},
                    ],
                ),
            ]
        )
    elif det == "watershed":
        if cur.ws_threshold_method == "sauvola":
            kv = float(cur.ws_sauvola_k)
            axes.append(
                (
                    "Sauvola k fine",
                    False,
                    [
                        {"ws_sauvola_k": round(max(0.02, kv - 0.03), 2)},
                        {"ws_sauvola_k": round(min(0.50, kv + 0.03), 2)},
                    ],
                )
            )
        elif cur.ws_threshold_method == "adaptive":
            cv_w = float(cur.ws_adaptive_c)
            axes.append(
                (
                    "adaptive C fine",
                    False,
                    [
                        {"ws_adaptive_c": round(max(1.0, cv_w - 2.0), 1)},
                        {"ws_adaptive_c": round(min(30.0, cv_w + 2.0), 1)},
                    ],
                )
            )
        if cur.ws_use_h_maxima:
            hv = float(cur.ws_h_rel)
            axes.append(
                (
                    "H-maxima fine",
                    False,
                    [
                        {"ws_h_rel": round(max(0.08, hv - 0.05), 2)},
                        {"ws_h_rel": round(min(0.80, hv + 0.05), 2)},
                    ],
                )
            )
        else:
            dv = int(cur.ws_min_distance)
            axes.append(
                (
                    "peak distance fine",
                    False,
                    [
                        {"ws_min_distance": max(2, dv - 2)},
                        {"ws_min_distance": dv + 2},
                    ],
                )
            )

    rad_p = float(cur.radial_search_px)
    axes.append(
        (
            "radial fine",
            True,
            [
                {"use_radial_refinement": True, "radial_search_px": round(max(0.5, rad_p - 0.5), 1)},
                {"use_radial_refinement": True, "radial_search_px": round(min(6.0, rad_p + 0.5), 1)},
            ]
            if cur.use_radial_refinement
            else [{"use_radial_refinement": True, "radial_search_px": 2.0}],
        )
    )
    axes.append(("NMS fine", True, [{"nms_max_overlap": v} for v in (0.15, 0.25, 0.35)]))
    return axes
