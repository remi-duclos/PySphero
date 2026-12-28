"""Microscopy image preprocessing and sphere detection engines (Hough ALT, EDCircles NFA & Watershed v2)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max
from skimage.filters import threshold_sauvola
from skimage.measure import regionprops
from skimage.morphology import disk, h_maxima, opening
from skimage.restoration import rolling_ball
from skimage.segmentation import find_boundaries, watershed

from .image_io import crop_image, extract_scale_from_metadata, load_image_rgb
from .metrology import compute_metrics
from .models import DetectedParticle, DetectionParams, ImageAnalysisResult
from .quality import (
    _circle_overlap_ratio,
    compute_circles_contrast_batch,
    compute_detection_quality,
)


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


def taubin_circle_fit(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float] | None:
    """Non-iterative algebraic Taubin circle fit (accurate even on partially occluded arcs)."""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if x.size < 5:
        return None
    mx, my = float(np.mean(x)), float(np.mean(y))
    u = x - mx
    v = y - my
    z = u * u + v * v

    m_xx = float(np.mean(u * u))
    m_yy = float(np.mean(v * v))
    m_xy = float(np.mean(u * v))
    m_xz = float(np.mean(u * z))
    m_yz = float(np.mean(v * z))
    m_zz = float(np.mean(z * z))
    m_z = m_xx + m_yy
    if m_z < 1e-10:
        return None

    cov_xy = m_xx * m_yy - m_xy * m_xy
    var_z = m_zz - m_z * m_z
    a3 = 4.0 * m_z
    a2 = -3.0 * m_z * m_z - m_zz
    a1 = var_z * m_z + 4.0 * cov_xy * m_z - m_xz * m_xz - m_yz * m_yz
    a0 = (
        m_xz * (m_xz * m_yy - m_yz * m_xy)
        + m_yz * (m_yz * m_xx - m_xz * m_xy)
        - var_z * cov_xy
    )
    a22 = a2 + a2
    a33 = a3 + a3 + a3

    eta = 0.0
    y_val = a0
    for _ in range(25):
        dy = a1 + eta * (a22 + a33 * eta)
        if abs(dy) < 1e-14:
            break
        eta_new = eta - y_val / dy
        if not math.isfinite(eta_new) or abs(eta_new - eta) < 1e-11:
            eta = eta_new
            break
        eta = eta_new
        y_val = a0 + eta * (a1 + eta * (a2 + eta * a3))

    det = eta * eta - eta * m_z + cov_xy
    if abs(det) < 1e-12:
        return None
    uc = (m_xz * (m_yy - eta) - m_yz * m_xy) / (2.0 * det)
    vc = (m_yz * (m_xx - eta) - m_xz * m_xy) / (2.0 * det)
    r2 = uc * uc + vc * vc + m_z + 2.0 * eta
    if r2 <= 0 or not math.isfinite(r2):
        return None
    return float(uc + mx), float(vc + my), float(math.sqrt(r2))


def refine_radii_subpixel(
    gray: np.ndarray,
    detections: list[dict[str, Any]],
    min_r: float,
    max_r: float,
    search_px: float = 2.5,
    n_angles: int = 36,
) -> list[dict[str, Any]]:
    """Snap each detected radius to the sub-pixel peak of the outward radial gradient profile.

    Fully vectorized in NumPy across all detections (~50x faster than per-circle loops).
    """
    if not detections:
        return detections
    search = max(0.5, float(search_px))
    h, w = gray.shape[:2]
    if h < 4 or w < 4:
        return detections

    g_f = gray.astype(np.float32)
    gx = cv.Scharr(g_f, cv.CV_32F, 1, 0) / 16.0
    gy = cv.Scharr(g_f, cv.CV_32F, 0, 1) / 16.0

    angles = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)
    cos_a = np.cos(angles)[None, :]  # (1, A)
    sin_a = np.sin(angles)[None, :]  # (1, A)
    # Fine ~0.33 px radial grid plus 1 extra probe step on each side so true local peaks
    # at the trust-region edge can be distinguished from monotonically rising wall clamps.
    n_core = max(9, int(round(search * 6.0)) | 1)
    step_dr = (2.0 * search) / float(n_core - 1)
    deltas = np.linspace(-search - step_dr, search + step_dr, n_core + 2)

    n_det = len(detections)
    cx = np.array([float(d["x_px"]) for d in detections], dtype=np.float64)[:, None]
    cy = np.array([float(d["y_px"]) for d in detections], dtype=np.float64)[:, None]
    r0 = np.array([float(d["radius_px"]) for d in detections], dtype=np.float64)[:, None]

    prof_signed = np.zeros((n_det, deltas.size), dtype=np.float64)
    sampled = np.zeros((n_det, deltas.size), dtype=bool)
    min_valid_angles = n_angles // 2
    # Proportional per-particle trust region: never jump more than 35% of initial radius (at least +-1 px)
    max_dr = np.minimum(search, np.maximum(1.0, 0.35 * r0[:, 0]))

    for idx, dr in enumerate(deltas):
        rr = r0 + float(dr)
        fx = cx + rr * cos_a
        fy = cy + rr * sin_a
        valid = (rr >= 1.5) & (fx >= 0.0) & (fx < w - 1.0) & (fy >= 0.0) & (fy < h - 1.0)
        cnt = np.sum(valid, axis=1)
        # Sample 1 extra step beyond max_dr so local-maximum verification never aliases onto a wall
        ok = (cnt >= min_valid_angles) & (abs(float(dr)) <= max_dr + step_dr + 1e-9)
        if not np.any(ok):
            continue
        sampled[ok, idx] = True

        fx_c = np.clip(fx[ok], 0.0, w - 1.001)
        fy_c = np.clip(fy[ok], 0.0, h - 1.001)
        v_ok = valid[ok]
        x0 = np.floor(fx_c).astype(np.int32)
        y0 = np.floor(fy_c).astype(np.int32)
        dx = fx_c - x0
        dy = fy_c - y0
        w00 = (1.0 - dx) * (1.0 - dy)
        w10 = dx * (1.0 - dy)
        w01 = (1.0 - dx) * dy
        w11 = dx * dy

        gxv = (
            w00 * gx[y0, x0]
            + w10 * gx[y0, x0 + 1]
            + w01 * gx[y0 + 1, x0]
            + w11 * gx[y0 + 1, x0 + 1]
        )
        gyv = (
            w00 * gy[y0, x0]
            + w10 * gy[y0, x0 + 1]
            + w01 * gy[y0 + 1, x0]
            + w11 * gy[y0 + 1, x0 + 1]
        )
        radial_grad = (gxv * cos_a + gyv * sin_a) * v_ok
        prof_signed[ok, idx] = np.sum(radial_grad, axis=1) / cnt[ok]

    # Outer-boundary polarity disambiguation (fixes Becke-ring inner-edge snapping on defocused
    # brightfield droplets and hollow SEM capsules):
    # Restrict polarity statistics to the trust region |dr| <= max_dr.
    in_trust = np.abs(deltas)[None, :] <= (max_dr[:, None] + 1e-9)
    prof_pos = np.maximum(prof_signed, 0.0)
    prof_neg = np.maximum(-prof_signed, 0.0)
    prof_pos_tr = np.where(in_trust, prof_pos, 0.0)
    prof_neg_tr = np.where(in_trust, prof_neg, 0.0)
    idx_pos = np.argmax(prof_pos_tr, axis=1)
    idx_neg = np.argmax(prof_neg_tr, axis=1)
    max_pos = prof_pos_tr[np.arange(n_det), idx_pos]
    max_neg = prof_neg_tr[np.arange(n_det), idx_neg]

    has_both = (max_pos >= 0.35 * max_neg) & (max_neg >= 0.35 * max_pos) & (np.maximum(max_pos, max_neg) > 1e-6)
    # Default to stronger polarity; when both opposite-sign peaks are strong, pick the OUTER one!
    use_pos = np.where(has_both, idx_pos >= idx_neg, max_pos >= max_neg)

    # Ensemble polarity consistency across homogeneous micrographs (>=10 spheres with >=75% agreement):
    # prevents an unusually defocused droplet from snapping to its steeper inner Becke edge even if
    # the outer rim gradient is only 20-35% as strong as the bright-core inner edge.
    valid_pol = np.maximum(max_pos, max_neg) > 1e-6
    if int(np.sum(valid_pol)) >= 10:
        frac_pos = float(np.mean(use_pos[valid_pol]))
        if frac_pos >= 0.75:
            use_pos = np.where(max_pos >= 0.20 * max_neg, True, use_pos)
        elif frac_pos <= 0.25:
            use_pos = np.where(max_neg >= 0.20 * max_pos, False, use_pos)

    prof = np.where(use_pos[:, None], prof_pos, prof_neg)

    # Require a STRICT INTERIOR LOCAL MAXIMUM within the trust region (both neighbors sampled
    # and <= center value). Prevents boundary-wall clamping at -max_dr/+max_dr that otherwise
    # creates artificial small-diameter pileup spikes on brightfield diffraction halos!
    is_local_peak = np.zeros_like(sampled)
    is_local_peak[:, 1:-1] = (
        in_trust[:, 1:-1]
        & sampled[:, 1:-1]
        & sampled[:, :-2]
        & sampled[:, 2:]
        & (prof[:, 1:-1] >= prof[:, :-2])
        & (prof[:, 1:-1] >= prof[:, 2:])
        & (prof[:, 1:-1] > 1e-6)
    )
    peak_scores = np.where(is_local_peak, prof, -1.0)
    best_i = np.argmax(peak_scores, axis=1)
    best_val = peak_scores[np.arange(n_det), best_i]
    has_peak = best_val > 0.0
    dr_best = np.where(has_peak, deltas[best_i], 0.0)

    # Parabolic sub-pixel interpolation around verified interior peaks
    interior = has_peak & (best_i > 0) & (best_i < deltas.size - 1)
    if np.any(interior):
        ii = np.nonzero(interior)[0]
        bi = best_i[ii]
        y0_p = prof[ii, bi - 1]
        y1_p = prof[ii, bi]
        y2_p = prof[ii, bi + 1]
        denom = y0_p - 2.0 * y1_p + y2_p
        good_d = (y0_p > 0.0) & (y2_p > 0.0) & (np.abs(denom) > 1e-9)
        if np.any(good_d):
            shift = np.clip(0.5 * (y0_p[good_d] - y2_p[good_d]) / denom[good_d], -0.5, 0.5)
            dr_best[ii[good_d]] += shift * step_dr

    r_new = r0[:, 0] + dr_best
    # Filter out refined detections that fall outside [min_r, max_r] instead of clamping them
    # onto the boundary (clamping creates an artificial Dirac pileup spike at d = 2 * min_r!).
    kept: list[dict[str, Any]] = []
    for det, rn in zip(detections, r_new):
        rnf = float(rn)
        if min_r <= rnf <= max_r:
            det["radius_px"] = rnf
            kept.append(det)

    return kept


def _detect_edcircles(
    gray: np.ndarray, params: DetectionParams
) -> tuple[list[dict[str, Any]], list[str]]:
    """Detect spheres via OpenCV ximgproc EdgeDrawing + a-contrario Helmholtz NFA validation."""
    warnings: list[str] = []
    if not (hasattr(cv, "ximgproc") and hasattr(cv.ximgproc, "createEdgeDrawing")):
        warnings.append(
            "EDCircles engine requires opencv-contrib-python (cv2.ximgproc not found). "
            "Install opencv-contrib-python or switch to Hough ALT / Watershed."
        )
        return [], warnings

    min_r = max(2.0, float(params.min_radius_px))
    max_r = float(params.max_radius_px) if int(params.max_radius_px) > 0 else float("inf")
    if max_r < min_r:
        warnings.append(
            f"maxRadius ({int(max_r)} px) < minRadius ({int(min_r)} px): maxRadius adjusted."
        )
        max_r = min_r + 1.0

    ed = cv.ximgproc.createEdgeDrawing()
    ep = ed.Params()
    ep.PFmode = bool(params.ed_pf_mode)
    ep.NFAValidation = bool(params.ed_nfa_validation)
    ep.MinPathLength = max(10, int(round(min_r * 2.5)))
    if not ep.PFmode:
        ep.GradientThresholdValue = max(1, int(params.ed_gradient_threshold))
        ep.AnchorThresholdValue = max(0, int(params.ed_anchor_threshold))
    ed.setParams(ep)

    ed.detectEdges(gray)
    ellipses = ed.detectEllipses()
    if ellipses is None or len(ellipses) == 0:
        return [], warnings

    min_aspect = min(1.0, max(0.1, float(params.ed_min_aspect_ratio)))
    raw: list[dict[str, Any]] = []
    for item in ellipses:
        v = np.asarray(item).flatten()
        if v.size < 5:
            continue
        cx, cy = float(v[0]), float(v[1])
        r_circ = float(v[2])
        a, b = float(v[3]), float(v[4])
        if r_circ > 0:
            r = r_circ
            aspect = 1.0
        elif a > 0 and b > 0:
            aspect = min(a, b) / max(a, b)
            if aspect < min_aspect:
                continue
            r = math.sqrt(a * b)
        else:
            continue

        if (
            min_r <= r <= max_r
            and math.isfinite(cx)
            and math.isfinite(cy)
            and math.isfinite(r)
        ):
            ecc = math.sqrt(max(0.0, 1.0 - aspect * aspect))
            raw.append(
                {
                    "x_px": cx,
                    "y_px": cy,
                    "radius_px": r,
                    "circularity": aspect,
                    "eccentricity": ecc,
                }
            )

    return raw, warnings


def _detect_watershed(
    gray: np.ndarray, params: DetectionParams
) -> tuple[list[dict[str, Any]], list[str]]:
    """Thresholding (Otsu/Sauvola/Adaptive/Manual) + H-maxima/EDT Watershed + optional Taubin arc fit."""
    warnings: list[str] = []

    thresh_mode = params.ws_threshold_method
    dark = bool(params.ws_dark_objects)

    if thresh_mode == "sauvola":
        win = _make_odd(params.ws_sauvola_window, minimum=3)
        # Exact OpenCV float64 boxFilter Sauvola (~3x faster than skimage, GIL-free C++)
        gf = gray.astype(np.float64)
        mean_l = cv.boxFilter(gf, cv.CV_64F, (win, win), borderType=cv.BORDER_REFLECT)
        mean_sq = cv.boxFilter(gf * gf, cv.CV_64F, (win, win), borderType=cv.BORDER_REFLECT)
        std_l = np.sqrt(np.maximum(0.0, mean_sq - mean_l * mean_l))
        thr = mean_l * (1.0 + float(params.ws_sauvola_k) * (std_l / 128.0 - 1.0))
        binary = (gray < thr) if dark else (gray > thr)
    elif thresh_mode == "otsu":
        flag = (cv.THRESH_BINARY_INV if dark else cv.THRESH_BINARY) + cv.THRESH_OTSU
        _, binary_u8 = cv.threshold(gray, 0, 255, flag)
        binary = binary_u8 > 0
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
        binary = binary_u8 > 0
    else:
        flag = cv.THRESH_BINARY_INV if dark else cv.THRESH_BINARY
        _, binary_u8 = cv.threshold(gray, int(params.ws_manual_threshold), 255, flag)
        binary = binary_u8 > 0

    # Light morphological opening (fast OpenCV C++) + fill internal holes (optical reflections)
    open_r = int(params.ws_morph_open_radius)
    if open_r >= 1:
        k_open = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * open_r + 1, 2 * open_r + 1))
        binary = cv.morphologyEx(binary.astype(np.uint8) * 255, cv.MORPH_OPEN, k_open) > 0
    binary = ndi.binary_fill_holes(binary)

    if not np.any(binary) or np.all(binary):
        return [], warnings

    min_r = max(1.0, float(params.min_radius_px))
    max_r = float(params.max_radius_px) if int(params.max_radius_px) > 0 else float("inf")
    if max_r < min_r:
        warnings.append(
            f"maxRadius ({int(max_r)} px) < minRadius ({int(min_r)} px): maxRadius adjusted."
        )
        max_r = min_r + 1.0

    # Fast OpenCV Euclidean Distance Transform + watershed
    binary_u8 = binary.astype(np.uint8)
    distance = cv.distanceTransform(binary_u8, cv.DIST_L2, 5)
    if not np.all(np.isfinite(distance)):
        return [], warnings
    if bool(params.ws_use_h_maxima):
        dist_smooth = cv.GaussianBlur(
            distance, (0, 0), sigmaX=min(4.0, max(1.0, min_r * 0.25))
        )
        h_val = max(1.5, min_r * max(0.05, float(params.ws_h_rel)))
        # Restrict h_maxima morphological reconstruction to tight active foreground bbox (exact, faster)
        ys_b, xs_b = np.nonzero(binary)
        y0 = max(0, int(ys_b.min()) - 2)
        y1 = min(binary.shape[0], int(ys_b.max()) + 3)
        x0 = max(0, int(xs_b.min()) - 2)
        x1 = min(binary.shape[1], int(xs_b.max()) + 3)
        sub_dist = np.ascontiguousarray(dist_smooth[y0:y1, x0:x1], dtype=np.float64)
        if sub_dist.size == 0 or not np.all(np.isfinite(sub_dist)) or float(sub_dist.max()) <= h_val:
            return [], warnings
        peaks = np.zeros(binary.shape, dtype=bool)
        peaks[y0:y1, x0:x1] = h_maxima(sub_dist, h=h_val)
        markers, _ = ndi.label(peaks)
        if markers.max() == 0:
            return [], warnings
        labels = watershed(-dist_smooth, markers, mask=binary)
    else:
        min_dist = max(1, int(params.ws_min_distance))
        coords = peak_local_max(distance, min_distance=min_dist, labels=binary.astype(np.int32))
        if coords.size == 0:
            return [], warnings
        markers_mask = np.zeros(distance.shape, dtype=bool)
        markers_mask[tuple(coords.T)] = True
        markers, _ = ndi.label(markers_mask)
        labels = watershed(-distance, markers, mask=binary)

    min_circ = float(params.ws_min_circularity)
    max_ecc = float(params.ws_max_eccentricity)
    use_taubin = bool(params.ws_use_taubin_fit)
    # Single-pass outer rim mask (pixels of foreground directly touching true background)
    # Replaces per-region find_boundaries() (~70x faster on thousands of spheres!)
    if use_taubin:
        k_cross = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
        outer_rim = binary & (cv.erode(binary_u8, k_cross, borderType=cv.BORDER_CONSTANT, borderValue=0) == 0)
    else:
        outer_rim = None

    # Vectorized exact region statistics (area, centroid, eccentricity) via np.bincount
    # Avoids skimage's slow per-region Python moment loops (~25x faster on thousands of spheres)
    flat_lbl = labels.ravel()
    nz_idx = np.flatnonzero(flat_lbl > 0)
    if nz_idx.size == 0:
        return [], warnings
    lbl_nz = flat_lbl[nz_idx]
    n_lbl = int(lbl_nz.max()) + 1
    w_img = labels.shape[1]
    yy_nz = (nz_idx // w_img).astype(np.float64)
    xx_nz = (nz_idx % w_img).astype(np.float64)

    areas_all = np.bincount(lbl_nz, minlength=n_lbl).astype(np.float64)
    safe_a = np.maximum(areas_all, 1.0)
    cy_all = np.bincount(lbl_nz, weights=yy_nz, minlength=n_lbl) / safe_a
    cx_all = np.bincount(lbl_nz, weights=xx_nz, minlength=n_lbl) / safe_a
    dy = yy_nz - cy_all[lbl_nz]
    dx = xx_nz - cx_all[lbl_nz]
    mu20 = np.bincount(lbl_nz, weights=dy * dy, minlength=n_lbl) / safe_a
    mu02 = np.bincount(lbl_nz, weights=dx * dx, minlength=n_lbl) / safe_a
    mu11 = np.bincount(lbl_nz, weights=dy * dx, minlength=n_lbl) / safe_a
    common = np.sqrt(np.maximum(0.0, (mu20 - mu02) ** 2 + 4.0 * mu11 * mu11))
    l1 = 0.5 * (mu20 + mu02 + common)
    l2 = np.maximum(0.0, 0.5 * (mu20 + mu02 - common))
    ecc_all = np.where(
        l1 > 1e-12,
        np.sqrt(np.maximum(0.0, 1.0 - l2 / np.maximum(l1, 1e-12))),
        0.0,
    )

    raw: list[dict[str, Any]] = []
    for prop in regionprops(labels):
        lid = int(prop.label)
        area = float(areas_all[lid])
        if area <= 0.0:
            continue
        r_eq = math.sqrt(area / math.pi)
        if use_taubin:
            if r_eq < min_r * 0.7 or r_eq > max_r * 1.15:
                continue
        else:
            if r_eq < min_r or r_eq > max_r:
                continue

        eccentricity = float(ecc_all[lid])
        if eccentricity > max_ecc:
            continue

        perim = float(prop.perimeter)
        if perim <= 1e-6:
            continue
        circularity = min(1.0, (4.0 * math.pi * area) / (perim * perim))
        if circularity < min_circ:
            continue

        cy, cx = float(cy_all[lid]), float(cx_all[lid])
        r_final = r_eq

        if use_taubin and outer_rim is not None:
            minr, minc, maxr, maxc = prop.bbox
            free_arc = prop.image & outer_rim[minr:maxr, minc:maxc]
            by, bx = np.nonzero(free_arc)
            if bx.size >= max(10, int(0.35 * perim)):
                ax_pts = (bx + minc).astype(np.float64)
                ay_pts = (by + minr).astype(np.float64)
                fit = taubin_circle_fit(ax_pts, ay_pts)
                if fit is None:
                    continue
                fcx, fcy, fr_inner = fit
                # Reject non-circular blobs (kidney shapes, doublets, 3-sphere clover aggregates)
                # whose substantial free outer boundary does NOT lie on a true circular arc.
                radial_err = np.hypot(ax_pts - fcx, ay_pts - fcy) - fr_inner
                rms_err = float(np.sqrt(np.mean(radial_err * radial_err)))
                # mode="inner" pixels sit 0.5 px inside the true continuous disk boundary
                fr = fr_inner + 0.5
                if (
                    min_r <= fr <= max_r
                    and fr <= r_eq * 1.45
                    and math.hypot(fcx - cx, fcy - cy) <= r_eq * 0.65
                    and rms_err <= max(1.5, 0.11 * fr)
                ):
                    cx, cy, r_final = fcx, fcy, fr
                else:
                    continue

        if min_r <= r_final <= max_r:
            raw.append(
                {
                    "x_px": cx,
                    "y_px": cy,
                    "radius_px": r_final,
                    "circularity": circularity,
                    "eccentricity": eccentricity,
                }
            )

    return raw, warnings


def _compute_circle_contrast(gray: np.ndarray, x: float, y: float, r: float) -> float:
    """Compute local intensity contrast using the unified vectorized bilinear sampler."""
    vals = compute_circles_contrast_batch(
        gray, [{"x_px": float(x), "y_px": float(y), "radius_px": float(r)}]
    )
    return float(vals[0]) if vals.size > 0 else 0.0


def _suppress_overlaps(
    detections: list[dict[str, Any]], max_overlap: float
) -> list[dict[str, Any]]:
    """Geometric non-maximum suppression accelerated via cKDTree spatial indexing.

    Produces mathematically identical output to the exhaustive O(N^2) check while
    running ~50-100x faster on dense micrographs with thousands of spheres.
    """
    n_det = len(detections)
    if max_overlap >= 0.999 or n_det <= 1:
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

    if n_det <= 48:
        kept: list[dict[str, Any]] = []
        for cand in ordered:
            cx, cy, cr = cand["x_px"], cand["y_px"], cand["radius_px"]
            is_duplicate = False
            for k in kept:
                kr = k["radius_px"]
                r_sum = cr + kr
                if abs(cx - k["x_px"]) >= r_sum or abs(cy - k["y_px"]) >= r_sum:
                    continue
                if _circle_overlap_ratio(cx, cy, cr, k["x_px"], k["y_px"], kr) > max_overlap:
                    is_duplicate = True
                    break
            if not is_duplicate:
                kept.append(cand)
        return kept

    coords = np.array([(float(d["x_px"]), float(d["y_px"])) for d in ordered], dtype=np.float64)
    radii = np.array([float(d["radius_px"]) for d in ordered], dtype=np.float64)
    max_r = float(radii.max())

    # Single vectorized C++ spatial query finds all candidate overlapping pairs (i < j)
    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=2.0 * max_r, output_type="ndarray")
    # Build adjacency list of earlier (higher-priority) neighbors for each circle j
    prev_neighbors: list[list[int]] = [[] for _ in range(n_det)]
    for i_idx, j_idx in pairs:
        ii = int(i_idx)
        jj = int(j_idx)
        if ii < jj:
            prev_neighbors[jj].append(ii)
        else:
            prev_neighbors[ii].append(jj)

    kept_flags = [False] * n_det
    kept_out: list[dict[str, Any]] = []
    for idx in range(n_det):
        cx = float(coords[idx, 0])
        cy = float(coords[idx, 1])
        cr = float(radii[idx])
        is_duplicate = False
        for prev_i in prev_neighbors[idx]:
            if not kept_flags[prev_i]:
                continue
            kr = float(radii[prev_i])
            r_sum = cr + kr
            px = float(coords[prev_i, 0])
            py = float(coords[prev_i, 1])
            if abs(cx - px) >= r_sum or abs(cy - py) >= r_sum:
                continue
            if _circle_overlap_ratio(cx, cy, cr, px, py, kr) > max_overlap:
                is_duplicate = True
                break
        if not is_duplicate:
            kept_flags[idx] = True
            kept_out.append(ordered[idx])
    return kept_out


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

    if params.detector == "edcircles":
        raw_dets, det_warnings = _detect_edcircles(gray, params)
    elif params.detector == "watershed":
        raw_dets, det_warnings = _detect_watershed(gray, params)
    else:
        raw_dets, det_warnings = _detect_hough(gray, params)
    warnings.extend(det_warnings)

    # Optional universal sub-pixel radial edge refinement (corrects Becke / halo bias)
    if params.use_radial_refinement and raw_dets:
        min_r = max(1.0, float(params.min_radius_px))
        max_r = float(params.max_radius_px) if int(params.max_radius_px) > 0 else float("inf")
        if max_r < min_r:
            max_r = min_r + 1.0
        raw_dets = refine_radii_subpixel(
            gray, raw_dets, min_r=min_r, max_r=max_r, search_px=float(params.radial_search_px)
        )

    # Compute unified vectorized local contrast (identical to Auto-Tune!)
    min_contrast = max(0.0, float(params.min_contrast))
    filtered: list[dict[str, Any]] = []
    if raw_dets:
        c_vals = compute_circles_contrast_batch(gray, raw_dets)
        for det, c_val in zip(raw_dets, c_vals):
            cv_f = float(c_val)
            det["contrast"] = cv_f
            if min_contrast > 0.0 and cv_f < min_contrast:
                continue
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
        use_miles_lantuejoul=params.use_miles_lantuejoul,
        roi_shape=(roi_h, roi_w),
        border_margin_px=params.border_margin_px,
    )

    # Unsupervised detection quality metrics (A, C, Q) evaluated on unblurred source channel
    ref_gray = _extract_channel(roi_rgb, params.color_channel)
    q_align, q_cov, q_score = compute_detection_quality(
        ref_gray, particles, exclude_border=params.exclude_border
    )
    metrics.quality_alignment = q_align
    metrics.quality_coverage = q_cov
    metrics.quality_score = q_score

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
