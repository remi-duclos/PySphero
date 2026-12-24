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
except Exception:
    _FFTKDE = None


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


def compute_metrics(
    particles: list[DetectedParticle],
    exclude_border: bool = True,
    min_sample_warning: int = 200,
) -> SizeMetrics:
    """Compute complete number-weighted and volume-weighted size distribution metrics."""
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

    d = np.array([p.diameter_um for p in active], dtype=np.float64)
    d = d[np.isfinite(d) & (d > 0)]
    n = int(d.size)
    if n == 0:
        return SizeMetrics(
            count=0,
            excluded_border_count=border_count,
            sample_size_warning=True,
            warning_message="No valid particles detected.",
        )

    mean_um = float(np.mean(d))
    std_um = float(np.std(d, ddof=1)) if n > 1 else 0.0
    cv_percent = (100.0 * std_um / mean_um) if mean_um > 0 else 0.0

    dn10, dn50, dn90 = [float(x) for x in np.percentile(d, [10, 50, 90])]
    span_n = (dn90 - dn10) / dn50 if dn50 > 0 else None

    # Volume-weighted distribution (weighted by d^3)
    d2 = d * d
    d3 = d2 * d
    d4 = d3 * d

    dv10, dv50, dv90 = [float(x) for x in weighted_percentile(d, d3, [10.0, 50.0, 90.0])]
    span_v = (dv90 - dv10) / dv50 if dv50 > 0 else None

    sum_d2 = float(np.sum(d2))
    sum_d3 = float(np.sum(d3))
    sum_d4 = float(np.sum(d4))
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
        pad = max(0.5, 0.1 * d_min)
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


def _eval_1d_kde(
    data: np.ndarray,
    grid: np.ndarray,
    bw: str = "silverman",
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate a 1D KDE via KDEpy.FFTKDE (Silverman/ISJ) with scipy.gaussian_kde fallback."""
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

    # 1. Try FFTKDE (fast, supports ISJ and Silverman)
    if _FFTKDE is not None and x.size >= 4 and np.std(x) > 1e-12:
        span = max(float(np.max(x) - np.min(x)), float(np.max(g) - np.min(g)), 1e-6)
        lo = min(float(np.min(x)), float(np.min(g))) - 0.15 * span
        hi = max(float(np.max(x)), float(np.max(g))) + 0.15 * span

        # Explicit weighted Silverman bandwidth (avoids unweighted KDEpy warning & bias)
        bw_candidates: list[str | float] = []
        if w is not None and bw == "silverman":
            mean_w = float(np.sum(w * x))
            std_w = float(np.sqrt(max(1e-12, float(np.sum(w * (x - mean_w) ** 2)))))
            q25, q75 = weighted_percentile(x, w, [25.0, 75.0])
            iqr_w = float(q75 - q25)
            sigma_eff = min(std_w, iqr_w / 1.349) if iqr_w > 1e-12 else std_w
            n_eff = max(2.0, 1.0 / float(np.sum(w * w)))
            h_w = max(1e-6, 0.9 * sigma_eff * (n_eff ** -0.2))
            bw_candidates.append(h_w)
        else:
            bw_candidates.append(bw)
            if bw != "silverman":
                bw_candidates.append("silverman")

        for bw_try in bw_candidates:
            try:
                kde = _FFTKDE(kernel="gaussian", bw=bw_try)
                if w is not None:
                    kde.fit(x, weights=w)
                else:
                    kde.fit(x)
                gx = np.linspace(lo, hi, 1024)
                gy = kde.evaluate(gx)
                if np.all(np.isfinite(gy)):
                    return np.interp(g, gx, gy, left=0.0, right=0.0)
            except Exception:
                continue

    # 2. Fallback to scipy.stats.gaussian_kde
    if x.size >= 2 and np.std(x) > 1e-12:
        try:
            gkde = stats.gaussian_kde(x, bw_method="silverman", weights=w)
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
    - boundary='reflect' : mirror reflection at 0 (2 * f_ext(d) for d >= 0).
    - boundary='none'    : standard unbounded Gaussian KDE displayed for d >= 0.
    """
    d = np.asarray(diameters, dtype=np.float64)
    mask = np.isfinite(d) & (d > 0)
    d = d[mask]
    w = np.asarray(weights, dtype=np.float64)[mask] if weights is not None else None

    if d.size < 2 or np.std(d) <= 1e-12:
        return np.array([]), np.array([])

    d_min, d_max = float(np.min(d)), float(np.max(d))
    spread = max(d_max - d_min, 0.2 * d_max, 1e-3)
    x_lo = max(1e-6, d_min - 0.25 * spread)
    x_hi = d_max + 0.25 * spread
    x_grid = np.linspace(x_lo, x_hi, n_points)

    if boundary == "log":
        log_d = np.log(d)
        log_grid = np.log(x_grid)
        y_log = _eval_1d_kde(log_d, log_grid, bw=bw, weights=w)
        y_grid = np.maximum(0.0, y_log / x_grid)
        return x_grid, y_grid

    if boundary == "reflect":
        d_ext = np.concatenate([-d, d])
        w_ext = np.concatenate([w, w]) if w is not None else None
        x_grid_ref = np.linspace(0.0, x_hi, n_points)
        y_ext = _eval_1d_kde(d_ext, x_grid_ref, bw=bw, weights=w_ext)
        y_grid = np.maximum(0.0, 2.0 * y_ext)
        return x_grid_ref, y_grid

    # Standard unbounded mode
    x_grid_std = np.linspace(max(0.0, d_min - 0.25 * spread), x_hi, n_points)
    y_grid = np.maximum(0.0, _eval_1d_kde(d, x_grid_std, bw=bw, weights=w))
    return x_grid_std, y_grid
