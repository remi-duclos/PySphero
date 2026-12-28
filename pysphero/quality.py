"""Unified physics-based detection quality scoring and vectorized contrast metrics.

Single source of truth used by BOTH the live UI metrics (``detection.py``) and
Auto-Tune (``autotune.py``), eliminating any divergence between the displayed
Quality score ``Q`` and the optimized objective function.

Key mathematical properties:
- Robust block-wise noise estimation (20th percentile of 16x16 Laplacian block
  medians) so densely packed monolayers (>50% particle area) do not inflate
  the noise estimate.
- Exact analytical noise propagation through Gaussian smoothing + Scharr
  derivative kernels (Rayleigh tail floor).
- Contrast-aware edge scale derived from the median of above-noise gradient
  pixels (invariant to image sparsity and isolated scale-bar artifacts).
- Continuous bilinear sub-pixel sampling along M = 40 perimeter angles (8
  octants x 5 samples), eliminating integer nearest-neighbor aliasing on small
  radii (r = 3..6 px).
- Magnitude-weighted radial alignment A, smooth Hill edge coverage C, and
  6-of-8 trimmed octant isotropy U (tolerates up to 90 deg of touching-neighbor
  occlusion while strongly penalizing aggregates and partial arcs).
- C-infinity smooth asymmetric per-circle utility plus sweep-line spatial
  overlap conservation penalty (zero threshold jump discontinuities).
"""

from __future__ import annotations

import math
from typing import Any

import cv2 as cv
import numpy as np

from .models import DetectedParticle


def _compute_scharr_gaussian_l2(sigma_g: float = 1.0) -> float:
    """Compute exact L2 norm of the discrete (Gaussian(sigma_g) * Scharr_x / 16) kernel."""
    impulse = np.zeros((25, 25), dtype=np.float32)
    impulse[12, 12] = 1.0
    sm = cv.GaussianBlur(impulse, (0, 0), sigmaX=sigma_g)
    gx = cv.Scharr(sm, cv.CV_32F, 1, 0) / 16.0
    return float(np.sqrt(np.sum(gx * gx)))


_SCHARR_GAUSS1_L2: float = _compute_scharr_gaussian_l2(1.0)


def _bilinear_sample(
    img: np.ndarray, fx: np.ndarray, fy: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized continuous bilinear interpolation on a 2D float32/float64 array.

    Returns ``(values, valid_mask)`` with the exact same shape as ``fx`` / ``fy``.
    Out-of-bounds samples are returned as 0.0 with ``valid_mask == False``.
    """
    h, w = img.shape[:2]
    valid = (fx >= 0.0) & (fx <= float(w - 1)) & (fy >= 0.0) & (fy <= float(h - 1))
    if h < 2 or w < 2:
        return np.zeros_like(fx, dtype=np.float64), np.zeros_like(valid, dtype=bool)

    x0 = np.clip(np.floor(fx).astype(np.int32), 0, w - 2)
    y0 = np.clip(np.floor(fy).astype(np.int32), 0, h - 2)
    tx = np.clip(fx - x0, 0.0, 1.0)
    ty = np.clip(fy - y0, 0.0, 1.0)

    v00 = img[y0, x0]
    v01 = img[y0, x0 + 1]
    v10 = img[y0 + 1, x0]
    v11 = img[y0 + 1, x0 + 1]

    vals = (1.0 - ty) * ((1.0 - tx) * v00 + tx * v01) + ty * ((1.0 - tx) * v10 + tx * v11)
    return np.where(valid, vals, 0.0), valid


def compute_circles_contrast_batch(
    gray: np.ndarray,
    detections: list[dict[str, Any]],
    n_angles: int = 24,
) -> np.ndarray:
    """Vectorized bilinear local contrast for a batch of circle detections.

    Computes ``max(|inner_disk - outer_ring|, |inner_rim - outer_ring|)`` so
    both solid particles (SEM/TEM) and hollow-core optical brightfield droplets
    (bright lens core + dark Becke rim) are measured accurately and identically
    across ``detection.py`` and ``autotune.py``.
    """
    n_det = len(detections)
    if n_det == 0:
        return np.array([], dtype=np.float64)
    h, w = gray.shape[:2]
    if h < 2 or w < 2:
        return np.zeros(n_det, dtype=np.float64)

    g_f = gray.astype(np.float32, copy=False)
    angles = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)
    cos_a = np.cos(angles)[None, :]
    sin_a = np.sin(angles)[None, :]

    cx = np.array([float(d["x_px"]) for d in detections], dtype=np.float64)[:, None]
    cy = np.array([float(d["y_px"]) for d in detections], dtype=np.float64)[:, None]
    rad = np.array([float(d["radius_px"]) for d in detections], dtype=np.float64)[:, None]

    def _ring_mean(rr: np.ndarray) -> np.ndarray:
        vals, rv = _bilinear_sample(g_f, cx + rr * cos_a, cy + rr * sin_a)
        cnt = np.maximum(1.0, np.sum(rv, axis=1, dtype=np.float64))
        return np.sum(vals, axis=1) / cnt

    in1 = _ring_mean(np.maximum(0.4, 0.28 * rad))
    in2 = _ring_mean(np.maximum(0.8, 0.58 * rad))
    rim = _ring_mean(np.maximum(0.8, 0.85 * rad))
    out1 = _ring_mean(np.maximum(rad + 1.5, 1.15 * rad))
    out2 = _ring_mean(np.maximum(rad + 3.0, 1.35 * rad))

    inner_mean = 0.5 * (in1 + in2)
    outer_mean = 0.5 * (out1 + out2)
    return np.maximum(np.abs(inner_mean - outer_mean), np.abs(rim - outer_mean))


def _circle_overlap_ratio(
    x1: float, y1: float, r1: float, x2: float, y2: float, r2: float
) -> float:
    """Intersection area ratio normalized by the smaller circle area (0..1)."""
    d = math.hypot(x1 - x2, y1 - y2)
    if d >= r1 + r2:
        return 0.0
    r_min = min(r1, r2)
    if r_min <= 0.0:
        return 0.0
    if d <= abs(r1 - r2):
        return 1.0
    cos1 = max(-1.0, min(1.0, (d * d + r1 * r1 - r2 * r2) / (2.0 * d * r1)))
    cos2 = max(-1.0, min(1.0, (d * d + r2 * r2 - r1 * r1) / (2.0 * d * r2)))
    part1 = r1 * r1 * math.acos(cos1)
    part2 = r2 * r2 * math.acos(cos2)
    radicand = max(0.0, (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))
    inter_area = part1 + part2 - 0.5 * math.sqrt(radicand)
    return min(1.0, max(0.0, inter_area / (math.pi * r_min * r_min)))


def _overlap_conservation_penalty(
    xs: np.ndarray, ys: np.ndarray, rs: np.ndarray, utilities: np.ndarray
) -> float:
    """Sweep-line spatial overlap penalty preventing double-counting of shared pixel support."""
    pos_idx = np.flatnonzero(utilities > 0.0)
    n_pos = pos_idx.size
    if n_pos <= 1:
        return 0.0

    xp = xs[pos_idx]
    yp = ys[pos_idx]
    rp = rs[pos_idx]
    up = utilities[pos_idx]

    left = xp - rp
    order = np.argsort(left, kind="mergesort")
    xp = xp[order]
    yp = yp[order]
    rp = rp[order]
    up = up[order]
    left = left[order]
    right = xp + rp

    penalty = 0.0
    for i in range(n_pos):
        xi = float(xp[i])
        yi = float(yp[i])
        ri = float(rp[i])
        ui = float(up[i])
        r_bound = float(right[i])
        j = i + 1
        while j < n_pos and float(left[j]) < r_bound:
            rj = float(rp[j])
            if abs(yi - float(yp[j])) < (ri + rj):
                ov = _circle_overlap_ratio(xi, yi, ri, float(xp[j]), float(yp[j]), rj)
                if ov > 0.0:
                    # 1.5x overlap conservation ensures heavily overlapping duplicate circles
                    # (ov > 0.67) always strictly reduce Q while mild touching stays negligible.
                    penalty += 1.5 * ov * min(ui, float(up[j]))
            j += 1
    return penalty


def estimate_robust_noise_sigma(gray_f32: np.ndarray) -> float:
    """Estimate additive white noise std robustly even on densely packed monolayers.

    Uses the 15th percentile of 8x8 block Laplacian MADs (falling back to global
    Laplacian MAD on tiny images < 32 px), so blocks sitting inside smooth particle
    interiors or interstitial background remain unaffected by dense edges.
    """
    lap_abs = np.abs(cv.Laplacian(gray_f32, cv.CV_32F))
    h, w = lap_abs.shape[:2]
    scale_factor = 1.4826 / math.sqrt(6.0)
    if min(h, w) >= 32:
        bs = 8
        nh, nw = h // bs, w // bs
        blocks = lap_abs[: nh * bs, : nw * bs].reshape(nh, bs, nw, bs)
        block_medians = np.median(blocks, axis=(1, 3)).ravel()
        # Exclude completely clipped flat blocks (e.g. black padding) if non-zero blocks exist
        nonzero = block_medians[block_medians > 1e-6]
        if nonzero.size >= max(8, block_medians.size // 5):
            raw_med = float(np.percentile(nonzero, 15.0))
        else:
            raw_med = float(np.percentile(block_medians, 15.0))
        return raw_med * scale_factor
    return float(np.median(lap_abs)) * scale_factor


class ReferenceQualityField:
    """Precomputed unblurred source-channel derivative field for fast unified A/C/Q scoring.

    The exact same ``score_q`` is displayed in Tab 1, displayed in the Auto-Tune
    Engine Podium, and maximized by the Auto-Tune optimizer.
    """

    # Smooth asymmetric utility parameters:
    # - Q_NEUTRAL: per-circle quality crossover where utility crosses zero.
    # - FP_SLOPE: false-positive penalty slope multiplier relative to true-positive slope.
    # - SOFTPLUS_BETA: C-infinity smoothing sharpness at the crossover.
    Q_NEUTRAL: float = 0.35
    FP_SLOPE: float = 2.5
    SOFTPLUS_BETA: float = 15.0

    def __init__(self, ref_gray: np.ndarray, n_angles: int = 40) -> None:
        self.h, self.w = ref_gray.shape[:2]
        # Force multiple of 8 so the perimeter decomposes cleanly into 8 equal octants
        self.n_angles = max(16, (int(n_angles) // 8) * 8)
        self.n_per_octant = self.n_angles // 8

        g_raw = ref_gray.astype(np.float32)
        self.raw_sigma = estimate_robust_noise_sigma(g_raw)

        sigma_g = 1.0
        self.g_sm = cv.GaussianBlur(g_raw, (0, 0), sigmaX=sigma_g)
        self.noise_sigma = max(1.0, self.raw_sigma / (2.0 * math.sqrt(math.pi) * sigma_g))
        self.grad_noise_sigma = self.raw_sigma * _SCHARR_GAUSS1_L2
        # Rayleigh 98.9% tail floor: P(||grad|| > 3*sigma_grad) = exp(-4.5) ~= 1.1%
        self.noise_edge_floor = max(3.5, 3.0 * self.grad_noise_sigma)

        self.gx = cv.Scharr(self.g_sm, cv.CV_32F, 1, 0) / 16.0
        self.gy = cv.Scharr(self.g_sm, cv.CV_32F, 0, 1) / 16.0
        self.gmag = np.hypot(self.gx, self.gy)

        # Robust intensity dynamic range (p01..p99 works even on sparse images with 1-2% sphere area)
        g_sub = self.g_sm[::2, ::2] if min(self.h, self.w) >= 32 else self.g_sm
        p01, p99 = [float(v) for v in np.percentile(g_sub, [1.0, 99.0])]
        self.dyn_range = max(1.0, p99 - p01)
        self.snr_scale = max(1.5 * self.noise_sigma, 0.08 * self.dyn_range)

        # Contrast-aware edge scale from median of above-noise gradient pixels (scale-free &
        # immune to both sparsity and isolated high-contrast artifacts like scale bars)
        gm_sub = self.gmag[::2, ::2] if min(self.h, self.w) >= 32 else self.gmag
        strong = gm_sub[gm_sub > self.noise_edge_floor]
        if strong.size >= 64:
            self.edge_ref = float(np.median(strong))
        else:
            self.edge_ref = self.noise_edge_floor
        self.edge_scale = max(self.noise_edge_floor, 0.30 * self.edge_ref)

        angles = np.linspace(0.0, 2.0 * np.pi, self.n_angles, endpoint=False)
        self.cos_a = np.cos(angles)[None, :]  # (1, M)
        self.sin_a = np.sin(angles)[None, :]  # (1, M)

    def score_individual_detailed(
        self, detections: list[dict[str, Any]]
    ) -> dict[str, np.ndarray]:
        """Compute full-length per-circle quality arrays (exact length == len(detections)).

        Returns dict with keys:
        - ``valid``: bool mask (True when >= 50% of perimeter lies inside image)
        - ``A``: magnitude-weighted radial alignment in [0, 1]
        - ``C``: smooth Hill edge coverage in [0, 1]
        - ``U``: 6-of-8 octant angular isotropy in [0, 1]
        - ``S``: smooth contrast SNR factor in [0, 1]
        - ``q``: combined per-circle quality sqrt(A * U) * C * S in [0, 1]
        - ``u``: smooth C-infinity signed utility contribution per circle
        - ``pol_sign``: +1.0 for dark-on-bright (outward gradient), -1.0 for bright-on-dark
        """
        n_det = len(detections)
        if n_det == 0 or self.h < 4 or self.w < 4:
            z_f = np.zeros(n_det, dtype=np.float64)
            return {
                "valid": np.zeros(n_det, dtype=bool),
                "A": z_f.copy(),
                "C": z_f.copy(),
                "U": z_f.copy(),
                "S": z_f.copy(),
                "q": z_f.copy(),
                "u": z_f.copy(),
                "pol_sign": np.ones(n_det, dtype=np.float64),
            }

        cx = np.array([float(d["x_px"]) for d in detections], dtype=np.float64)[:, None]
        cy = np.array([float(d["y_px"]) for d in detections], dtype=np.float64)[:, None]
        rad = np.array([float(d["radius_px"]) for d in detections], dtype=np.float64)[:, None]

        fx = cx + rad * self.cos_a
        fy = cy + rad * self.sin_a

        gxv, valid_m = _bilinear_sample(self.gx, fx, fy)
        gyv, _ = _bilinear_sample(self.gy, fx, fy)
        valid_f = valid_m.astype(np.float64)
        cnt = np.sum(valid_f, axis=1)
        keep = (cnt >= (self.n_angles // 2)) & (rad[:, 0] > 0.5)

        gmv = np.hypot(gxv, gyv)
        radial_dot = gxv * self.cos_a + gyv * self.sin_a

        # 1. Magnitude-weighted radial alignment A in [0, 1]
        signed_sum = np.sum(radial_dot * valid_f, axis=1)
        mag_sum = np.sum(gmv * valid_f, axis=1)
        a_arr = np.where(keep, np.abs(signed_sum) / (mag_sum + 1e-6), 0.0)
        pol_sign = np.where(signed_sum >= 0.0, 1.0, -1.0)

        # 2. Smooth Hill edge coverage C in [0, 1]
        es2 = self.edge_scale * self.edge_scale
        g2 = gmv * gmv
        c_pt = g2 / (g2 + es2)
        c_arr = np.where(keep, np.sum(c_pt * valid_f, axis=1) / np.maximum(1.0, cnt), 0.0)

        # 3. 6-of-8 trimmed octant isotropy U in [0, 1]
        unit_dot = radial_dot / (gmv + 1e-6)
        aligned_c = np.maximum(0.0, pol_sign[:, None] * unit_dot) * c_pt * valid_f
        oct_c = aligned_c.reshape(n_det, 8, self.n_per_octant)
        oct_v = valid_f.reshape(n_det, 8, self.n_per_octant)
        oct_cnt = np.sum(oct_v, axis=2)
        oct_mean = np.sum(oct_c, axis=2) / np.maximum(1.0, oct_cnt)

        # Out-of-frame octants (when exclude_border=False) inherit the circle's valid-octant median
        if np.any(oct_cnt == 0.0):
            valid_oct_med = np.where(
                np.any(oct_cnt > 0.0, axis=1),
                np.nanmedian(np.where(oct_cnt > 0.0, oct_mean, np.nan), axis=1),
                0.0,
            )
            oct_mean = np.where(oct_cnt > 0.0, oct_mean, valid_oct_med[:, None])

        oct_sorted = np.sort(oct_mean, axis=1)
        # Drop the 2 weakest octants (allows up to 90 deg neighbor occlusion in dense packings)
        u_arr = np.where(
            keep,
            np.exp(np.mean(np.log(np.maximum(0.01, oct_sorted[:, 2:])), axis=1)),
            0.0,
        )

        # 4. Bilinear inner/rim vs outer contrast SNR factor S in [0, 1]
        def _ring_mean(rr: np.ndarray) -> np.ndarray:
            vals, rv = _bilinear_sample(self.g_sm, cx + rr * self.cos_a, cy + rr * self.sin_a)
            rc = np.maximum(1.0, np.sum(rv, axis=1, dtype=np.float64))
            return np.sum(vals, axis=1) / rc

        in_mean = 0.5 * (
            _ring_mean(np.maximum(0.4, 0.30 * rad)) + _ring_mean(np.maximum(0.8, 0.60 * rad))
        )
        rim_mean = _ring_mean(np.maximum(0.8, 0.85 * rad))
        out_mean = 0.5 * (
            _ring_mean(np.maximum(rad + 1.5, 1.15 * rad))
            + _ring_mean(np.maximum(rad + 3.0, 1.35 * rad))
        )
        diff = np.maximum(np.abs(in_mean - out_mean), np.abs(rim_mean - out_mean))
        s_arr = np.where(keep, np.tanh(diff / (3.0 * self.snr_scale + 1e-6)), 0.0)

        # 5. Combined smooth per-circle quality q_i and C-infinity signed utility u_i
        q_arr = np.where(keep, np.sqrt(a_arr * u_arr) * c_arr * s_arr, 0.0)
        z = (q_arr - self.Q_NEUTRAL) / (1.0 - self.Q_NEUTRAL)
        neg_softplus = np.logaddexp(0.0, -self.SOFTPLUS_BETA * z) / self.SOFTPLUS_BETA
        u_util = np.where(keep, z - (self.FP_SLOPE - 1.0) * neg_softplus, 0.0)

        return {
            "valid": keep,
            "A": a_arr,
            "C": c_arr,
            "U": u_arr,
            "S": s_arr,
            "q": q_arr,
            "u": u_util,
            "pol_sign": pol_sign,
        }

    def score_individual(
        self, detections: list[dict[str, Any]]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return per-circle (A, C, q) arrays for the given detections."""
        d = self.score_individual_detailed(detections)
        return d["A"], d["C"], d["q"]

    def score_detections(
        self,
        detections: list[dict[str, Any]],
        exclude_border: bool = True,
        border_margin_px: int = 2,
    ) -> tuple[int, int, float, float, float, float]:
        """Return ``(valid_count, border_count, mean_A, mean_C, score_Q, objective)``.

        Note: ``objective == score_Q`` identically — single unified metric everywhere.
        """
        if not detections:
            return 0, 0, 0.0, 0.0, 0.0, -1e9

        m = max(0, int(border_margin_px))
        active: list[dict[str, Any]] = []
        border_count = 0
        for det in detections:
            x = float(det["x_px"])
            y = float(det["y_px"])
            r = float(det["radius_px"])
            is_b = (x - r) <= m or (y - r) <= m or (x + r) >= (self.w - m) or (y + r) >= (self.h - m)
            if is_b:
                border_count += 1
            if not (exclude_border and is_b):
                active.append(det)

        if not active:
            return 0, border_count, 0.0, 0.0, 0.0, -1e9

        detail = self.score_individual_detailed(active)
        keep = detail["valid"]
        if not np.any(keep):
            return len(active), border_count, 0.0, 0.0, 0.0, -1e9

        mean_a = float(np.mean(detail["A"][keep]))
        mean_c = float(np.mean(detail["C"][keep]))
        u_kept = detail["u"][keep]

        xs = np.array([float(d["x_px"]) for d in active], dtype=np.float64)[keep]
        ys = np.array([float(d["y_px"]) for d in active], dtype=np.float64)[keep]
        rs = np.array([float(d["radius_px"]) for d in active], dtype=np.float64)[keep]

        ov_pen = _overlap_conservation_penalty(xs, ys, rs, u_kept)
        score_q = float(np.sum(u_kept) - ov_pen)
        return len(active), border_count, mean_a, mean_c, score_q, score_q


def compute_detection_quality(
    ref_gray: np.ndarray,
    particles: list[DetectedParticle],
    exclude_border: bool = True,
    n_angles: int = 40,
) -> tuple[float | None, float | None, float | None]:
    """Compute unified unsupervised physics-based detection quality metrics (A, C, Q).

    Evaluated on the unblurred source channel using ``ReferenceQualityField`` so
    Tab 1 and Auto-Tune always compute the exact same numbers.
    """
    active = [
        {"x_px": float(p.x_px), "y_px": float(p.y_px), "radius_px": float(p.radius_px)}
        for p in particles
        if not (exclude_border and p.excluded_border)
        and math.isfinite(p.radius_px)
        and p.radius_px > 0.0
    ]
    if not active:
        return None, None, None

    h, w = ref_gray.shape[:2]
    if h < 4 or w < 4:
        return None, None, None

    field = ReferenceQualityField(ref_gray, n_angles=n_angles)
    # Border filtering was already applied via p.excluded_border above
    _, _, mean_a, mean_c, score_q, obj = field.score_detections(
        active, exclude_border=False, border_margin_px=0
    )
    if obj <= -1e8:
        return None, None, None
    return mean_a, mean_c, score_q
