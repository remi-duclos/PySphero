"""Particle size metrology (Number & Volume weighted), adaptive histograms, and bounded KDE."""

from __future__ import annotations

import numpy as np
from scipy import stats

from .models import DetectedParticle, SizeMetrics

try:
    from astropy.stats import bayesian_blocks as _astropy_bayesian_blocks
except Exception:
    _astropy_bayesian_blocks = None

try:
    from KDEpy import FFTKDE as _FFTKDE
    from KDEpy.bw_selection import improved_sheather_jones as _kdepy_isj
except Exception:
    _FFTKDE = None
    _kdepy_isj = None


def weighted_percentile(
    values: np.ndarray, weights: np.ndarray, percentiles: list[float]
) -> np.ndarray:
    """Compute continuous weighted percentiles (e.g., Dv10, Dv50, Dv90 weighted by d^3)."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if v.size == 0:
        return np.full(len(percentiles), np.nan)
    if v.size == 1:
        return np.full(len(percentiles), float(v[0]))

    sorter = np.argsort(v)
    v_sorted = v[sorter]
    w_sorted = w[sorter]
    total_w = float(np.sum(w_sorted))
    if total_w <= 0:
        return np.percentile(v_sorted, percentiles)

    cdf = (np.cumsum(w_sorted) - 0.5 * w_sorted) / total_w
    q = np.asarray(percentiles, dtype=np.float64) / 100.0
    return np.interp(q, cdf, v_sorted)


def miles_lantuejoul_weights(
    particles: list[DetectedParticle],
    roi_shape: tuple[int, int] | None,
    border_margin_px: int = 0,
) -> np.ndarray | None:
    """Compute ISO 13322-1 Miles-Lantuejoul border-sampling weights:
    w_i = (W_in * H_in) / ((W_in - d_px_i) * (H_in - d_px_i)),
    where W_in = W - 2*m and H_in = H - 2*m account for border_margin_px = m.

    Compensates for the higher probability that larger spheres intersect the ROI border.
    Returns None if roi_shape is unavailable.
    """
    if roi_shape is None or not particles:
        return None
    m = max(0, int(border_margin_px))
    eff_roi_h = int(roi_shape[0]) - 2 * m
    eff_roi_w = int(roi_shape[1]) - 2 * m
    if eff_roi_h <= 2 or eff_roi_w <= 2:
        return None
    d_px = np.array([2.0 * p.radius_px for p in particles], dtype=np.float64)
    eff_w = np.maximum(1.0, float(eff_roi_w) - d_px)
    eff_h = np.maximum(1.0, float(eff_roi_h) - d_px)
    return (float(eff_roi_w) * float(eff_roi_h)) / (eff_w * eff_h)


def compute_metrics(
    particles: list[DetectedParticle],
    exclude_border: bool = True,
    min_sample_warning: int = 200,
    use_miles_lantuejoul: bool = False,
    roi_shape: tuple[int, int] | None = None,
    border_margin_px: int = 0,
) -> SizeMetrics:
    """Compute complete number-weighted and volume-weighted size distribution metrics.

    When use_miles_lantuejoul=True and roi_shape=(H, W) is provided with exclude_border=True,
    applies ISO 13322-1 Miles-Lantuejoul inverse-probability weights to both Dn and Dv metrics.
    """
    border_count = sum(1 for p in particles if p.excluded_border)
    active = [p for p in particles if not (exclude_border and p.excluded_border)]
    n = len(active)

    if n == 0:
        return SizeMetrics(
            count=0,
            excluded_border_count=border_count,
            sample_size_warning=True,
            warning_message="No valid particles detected.",
        )

    valid_pairs = [p for p in active if np.isfinite(p.diameter_um) and p.diameter_um > 0]
    n = len(valid_pairs)
    if n == 0:
        return SizeMetrics(
            count=0,
            excluded_border_count=border_count,
            sample_size_warning=True,
            warning_message="No valid particles detected.",
        )

    d = np.array([p.diameter_um for p in valid_pairs], dtype=np.float64)

    apply_ml = bool(use_miles_lantuejoul and exclude_border and roi_shape is not None)
    w_num = (
        miles_lantuejoul_weights(valid_pairs, roi_shape, border_margin_px=border_margin_px)
        if apply_ml
        else None
    )

    if w_num is not None and np.all(np.isfinite(w_num)) and float(np.sum(w_num)) > 0:
        w_norm = w_num / float(np.sum(w_num))
        mean_um = float(np.sum(w_norm * d))
        if n > 1:
            # Unbiased frequency-weighted sample variance using effective sample size
            var_pop = float(np.sum(w_norm * (d - mean_um) ** 2))
            denom = 1.0 - float(np.sum(w_norm * w_norm))
            std_um = float(np.sqrt(max(0.0, var_pop / denom))) if denom > 1e-12 else 0.0
        else:
            std_um = 0.0
        dn10, dn50, dn90 = [float(x) for x in weighted_percentile(d, w_num, [10.0, 50.0, 90.0])]
    else:
        apply_ml = False
        w_num = None
        mean_um = float(np.mean(d))
        std_um = float(np.std(d, ddof=1)) if n > 1 else 0.0
        dn10, dn50, dn90 = [float(x) for x in np.percentile(d, [10, 50, 90])]

    cv_percent = (100.0 * std_um / mean_um) if mean_um > 0 else 0.0
    span_n = (dn90 - dn10) / dn50 if dn50 > 0 else None

    # Volume-weighted distribution (weighted by d^3, multiplied by w_ML when active)
    d2 = d * d
    d3 = d2 * d
    d4 = d3 * d

    if w_num is not None:
        w_vol = w_num * d3
        sum_d2 = float(np.sum(w_num * d2))
        sum_d3 = float(np.sum(w_num * d3))
        sum_d4 = float(np.sum(w_num * d4))
    else:
        w_vol = d3
        sum_d2 = float(np.sum(d2))
        sum_d3 = float(np.sum(d3))
        sum_d4 = float(np.sum(d4))

    dv10, dv50, dv90 = [float(x) for x in weighted_percentile(d, w_vol, [10.0, 50.0, 90.0])]
    span_v = (dv90 - dv10) / dv50 if dv50 > 0 else None

    d32_um = (sum_d3 / sum_d2) if sum_d2 > 0 else None
    d43_um = (sum_d4 / sum_d3) if sum_d3 > 0 else None

    low_sample = n < int(min_sample_warning)
    warn_msg = (
        f"Small sample size (N = {n} < {min_sample_warning}): "
        "upper percentiles (Dn90, Dv90) may be statistically noisy. "
        "Consider using Batch mode across multiple micrographs."
        if low_sample
        else ""
    )

    return SizeMetrics(
        count=n,
        excluded_border_count=border_count,
        mean_um=mean_um,
        std_um=std_um,
        cv_percent=cv_percent,
        dn10_um=dn10,
        dn50_um=dn50,
        dn90_um=dn90,
        span_n=span_n,
        dv10_um=dv10,
        dv50_um=dv50,
        dv90_um=dv90,
        span_v=span_v,
        d32_um=d32_um,
        d43_um=d43_um,
        min_um=float(np.min(d)),
        max_um=float(np.max(d)),
        miles_lantuejoul_applied=apply_ml,
        sample_size_warning=low_sample,
        warning_message=warn_msg,
    )


def compute_histogram_edges(diameters: np.ndarray, method: str = "blocks") -> np.ndarray:
    """Compute robust histogram bin edges (adaptive Bayesian Blocks with tie-safe grouping)."""
    d = np.asarray(diameters, dtype=np.float64)
    d = d[np.isfinite(d) & (d > 0)]
    if d.size == 0:
        return np.array([0.0, 1.0])

    d_min, d_max = float(np.min(d)), float(np.max(d))
    span = d_max - d_min
    if d.size < 3 or np.isclose(d_min, d_max):
        pad = max(1e-6, 0.1 * d_min)
        return np.linspace(max(0.0, d_min - pad), d_max + pad, 6)

    if method == "blocks" and _astropy_bayesian_blocks is not None:
        try:
            # Fine pre-grouping (<= 200 unique levels) prevents tie-induced density spikes
            # and keeps O(U^2) runtime ~10 ms even for N > 10,000 particles.
            step = span / 200.0
            quantized = np.round((d - d_min) / step) * step + d_min
            unique_vals, counts = np.unique(quantized, return_counts=True)
            if unique_vals.size >= 3:
                edges = np.asarray(
                    _astropy_bayesian_blocks(unique_vals, counts, fitness="events"),
                    dtype=np.float64,
                )
                if edges.size >= 2:
                    edges[0] = d_min
                    edges[-1] = d_max
                    # Merge only degenerate ultra-thin bins (< 1.5% of span) while preserving
                    # the true adaptive Bayesian Blocks structure.
                    min_w = 0.015 * span
                    cleaned = [float(edges[0])]
                    for e in edges[1:-1]:
                        ef = float(e)
                        if (ef - cleaned[-1]) >= min_w and (float(edges[-1]) - ef) >= min_w:
                            cleaned.append(ef)
                    cleaned.append(float(edges[-1]))
                    cleaned_arr = np.asarray(cleaned, dtype=np.float64)
                    if cleaned_arr.size >= 3 and np.all(np.diff(cleaned_arr) > 0):
                        return cleaned_arr
        except Exception:
            pass

    fallback_rule = method if method in {"fd", "auto", "sturges", "scott"} else "fd"
    try:
        edges = np.histogram_bin_edges(d, bins=fallback_rule)
        if edges.size >= 2 and np.all(np.diff(edges) > 0):
            return edges
    except Exception:
        pass

    return np.linspace(d_min, d_max, min(20, max(5, int(np.sqrt(d.size)))))


def _silverman_bandwidth(x: np.ndarray, w: np.ndarray | None = None) -> float:
    """Compute robust (weighted or unweighted) Silverman bandwidth."""
    if w is not None:
        mean_w = float(np.sum(w * x))
        std_w = float(np.sqrt(max(1e-24, float(np.sum(w * (x - mean_w) ** 2)))))
        q25, q75 = weighted_percentile(x, w, [25.0, 75.0])
        iqr_w = float(q75 - q25)
        sigma_eff = min(std_w, iqr_w / 1.349) if iqr_w > 1e-12 * max(1.0, std_w) else std_w
        n_eff = max(2.0, 1.0 / float(np.sum(w * w)))
    else:
        std_w = float(np.std(x, ddof=1)) if x.size > 1 else 0.0
        q25, q75 = [float(q) for q in np.percentile(x, [25.0, 75.0])]
        iqr_w = q75 - q25
        sigma_eff = min(std_w, iqr_w / 1.349) if iqr_w > 1e-12 * max(1.0, std_w) else std_w
        n_eff = float(max(2, x.size))
    return max(1e-9, 0.9 * sigma_eff * (n_eff ** -0.2))


def _select_bandwidth(x: np.ndarray, bw: str | float, w: np.ndarray | None = None) -> float:
    """Select a strictly scale-invariant positive numeric KDE bandwidth (Silverman or ISJ)."""
    if isinstance(bw, (int, float)) and np.isfinite(bw) and float(bw) > 0:
        return float(bw)

    h_silv = _silverman_bandwidth(x, w)
    if bw == "ISJ" and _kdepy_isj is not None and x.size >= 4:
        std_x = float(np.std(x))
        if std_x > 1e-12:
            try:
                # Standardize to std = 100.0 before calling KDEpy's ISJ to avoid its
                # small-scale numerical collapse (seen when std(x) < 10, e.g. log(d) or mm).
                scale_factor = 100.0 / std_x
                z = (x - float(np.mean(x))) * scale_factor
                h_z = float(_kdepy_isj(z[:, None], weights=w))
                h_isj = h_z / scale_factor
                if np.isfinite(h_isj) and h_isj > 1e-9:
                    return h_isj
            except Exception:
                pass
    return h_silv


def _eval_1d_kde(
    data: np.ndarray,
    grid: np.ndarray,
    bw: str | float = "silverman",
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate a 1D KDE via KDEpy.FFTKDE with scale-invariant bandwidth and scipy fallback."""
    x = np.asarray(data, dtype=np.float64)
    g = np.asarray(grid, dtype=np.float64)
    w = None
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        s = float(np.sum(w))
        if s > 0:
            w = w / s
        else:
            w = None

    if x.size < 2 or np.std(x) <= 1e-12:
        return np.zeros_like(g)

    h_val = _select_bandwidth(x, bw, w)

    # 1. Try FFTKDE with explicit numeric bandwidth h_val
    if _FFTKDE is not None and x.size >= 4:
        span = max(float(np.max(x) - np.min(x)), float(np.max(g) - np.min(g)), 1e-9)
        pad = max(0.15 * span, 4.0 * h_val)
        lo = min(float(np.min(x)), float(np.min(g))) - pad
        hi = max(float(np.max(x)), float(np.max(g))) + pad
        try:
            kde = _FFTKDE(kernel="gaussian", bw=h_val)
            if w is not None:
                kde.fit(x, weights=w)
            else:
                kde.fit(x)
            gx = np.linspace(lo, hi, 1024)
            gy = kde.evaluate(gx)
            if np.all(np.isfinite(gy)):
                return np.interp(g, gx, gy, left=0.0, right=0.0)
        except Exception:
            pass

    # 2. Fallback to scipy.stats.gaussian_kde with matching bandwidth
    try:
        std_ref = float(np.sqrt(np.sum(w * (x - np.sum(w * x)) ** 2))) if w is not None else float(np.std(x, ddof=1))
        bw_factor = h_val / std_ref if std_ref > 1e-12 else "silverman"
        gkde = stats.gaussian_kde(x, bw_method=bw_factor, weights=w)
        y = gkde(g)
        if np.all(np.isfinite(y)):
            return y
    except Exception:
        pass

    return np.zeros_like(g)


def compute_bounded_kde(
    diameters: np.ndarray,
    weights: np.ndarray | None = None,
    bw: str = "silverman",
    boundary: str = "log",
    n_points: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a KDE respecting the physical positivity constraint d > 0.

    - boundary='log'     : KDE in log(d) space with Jacobian correction f_D(d) = f_U(log d) / d.
    - boundary='reflect' : mirror reflection at 0 (2 * f_ext(d) for d >= 0) using bandwidth
                           computed on the original unreflected positive sample.
    - boundary='none'    : standard unbounded Gaussian KDE displayed for d >= 0.
    """
    d = np.asarray(diameters, dtype=np.float64)
    mask = np.isfinite(d) & (d > 0)
    d = d[mask]
    w = np.asarray(weights, dtype=np.float64)[mask] if weights is not None else None

    if d.size < 2 or np.std(d) <= 1e-12:
        return np.array([]), np.array([])

    d_min, d_max = float(np.min(d)), float(np.max(d))
    spread = max(d_max - d_min, 0.2 * d_max, 1e-9)
    w_norm = None
    if w is not None and float(np.sum(w)) > 0:
        w_norm = w / float(np.sum(w))

    if boundary == "log":
        log_d = np.log(d)
        h_log = _select_bandwidth(log_d, bw, w_norm)
        log_min, log_max = float(np.min(log_d)), float(np.max(log_d))
        x_lo_log = float(np.exp(log_min - max(3.5 * h_log, 0.05)))
        # Extend right tail only as far as the Gaussian kernel decays (~3.5*h), capped cleanly
        x_hi_log = min(d_max + 0.15 * spread, float(np.exp(log_max + max(3.5 * h_log, 0.05))))
        x_hi_log = max(x_hi_log, d_max + 0.04 * spread)
        x_grid = np.linspace(x_lo_log, x_hi_log, n_points)
        log_grid = np.log(x_grid)
        y_log = _eval_1d_kde(log_d, log_grid, bw=h_log, weights=w)
        y_grid = np.maximum(0.0, y_log / x_grid)
        return x_grid, y_grid

    h_orig = _select_bandwidth(d, bw, w_norm)
    pad_lin = min(0.18 * spread, max(3.5 * h_orig, 0.06 * spread))
    x_hi = d_max + pad_lin

    if boundary == "reflect":
        # Compute bandwidth on the ORIGINAL positive sample d (never on [-d, +d], which
        # would inflate std from sigma to sqrt(mean^2 + sigma^2) and over-smooth the KDE!).
        d_ext = np.concatenate([-d, d])
        w_ext = np.concatenate([w, w]) if w is not None else None
        x_grid_ref = np.linspace(0.0, x_hi, n_points)
        y_ext = _eval_1d_kde(d_ext, x_grid_ref, bw=h_orig, weights=w_ext)
        y_grid = np.maximum(0.0, 2.0 * y_ext)
        return x_grid_ref, y_grid

    # Standard unbounded mode
    x_grid_std = np.linspace(max(0.0, d_min - pad_lin), x_hi, n_points)
    y_grid = np.maximum(0.0, _eval_1d_kde(d, x_grid_std, bw=h_orig, weights=w))
    return x_grid_std, y_grid
