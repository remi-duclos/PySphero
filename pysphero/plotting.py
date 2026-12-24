"""Matplotlib rendering for annotated RGB micrographs and particle size distributions."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PatchCollection
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from .metrology import compute_bounded_kde, compute_histogram_edges
from .models import DetectedParticle, DetectionParams, SizeMetrics


def format_metrics_box(metrics: SizeMetrics, dist_mode: str = "both") -> str:
    """Format the summary metrics text box overlaid on the distribution plot."""
    if metrics.count == 0:
        return "No valid particles"

    lines = [f"$N = {metrics.count}$"]
    if metrics.excluded_border_count > 0:
        lines[0] += f" (border: {metrics.excluded_border_count})"

    lines.append(
        rf"$d_{{mean}} = {metrics.mean_um:.2f}\ \mu\mathrm{{m}}$  ($\sigma = {metrics.std_um:.2f}$, CV {metrics.cv_percent:.1f}%)"
    )

    if dist_mode in {"number", "both"}:
        span_n_txt = f" | Span {metrics.span_n:.2f}" if metrics.span_n is not None else ""
        lines.append(
            rf"$D_{{n10}}/D_{{n50}}/D_{{n90}} = {metrics.dn10_um:.2f} / {metrics.dn50_um:.2f} / {metrics.dn90_um:.2f}\ \mu\mathrm{{m}}${span_n_txt}"
        )

    if dist_mode in {"volume", "both"}:
        span_v_txt = f" | Span {metrics.span_v:.2f}" if metrics.span_v is not None else ""
        lines.append(
            rf"$D_{{v10}}/D_{{v50}}/D_{{v90}} = {metrics.dv10_um:.2f} / {metrics.dv50_um:.2f} / {metrics.dv90_um:.2f}\ \mu\mathrm{{m}}${span_v_txt}"
        )
        if metrics.d32_um is not None and metrics.d43_um is not None:
            lines.append(
                rf"$D[3,2] = {metrics.d32_um:.2f}\ \mu\mathrm{{m}}$ | $D[4,3] = {metrics.d43_um:.2f}\ \mu\mathrm{{m}}$"
            )

    return "\n".join(lines)


def draw_annotated_image(
    ax: Axes,
    roi_rgb: np.ndarray,
    particles: list[DetectedParticle],
    exclude_border: bool = True,
    title: str | None = None,
    calibration_points: list[tuple[float, float]] | None = None,
    show_preprocessed: np.ndarray | None = None,
    circle_color: str = "#39ff14",
    circle_border_color: str = "#ff9800",
    circle_manual_color: str = "#00e5ff",
    circle_alpha: float = 0.88,
    circle_linewidth: float = 1.5,
    show_centers: bool = True,
    preserve_view: bool = False,
) -> dict[str, object]:
    """Render the RGB (or preprocessed) image and overlay circles via PatchCollection.

    Returns artist references allowing fast in-place style updates (color, opacity, linewidth)
    without re-rendering the background image.
    """
    prev_xlim = ax.get_xlim() if preserve_view and ax.images else None
    prev_ylim = ax.get_ylim() if preserve_view and ax.images else None

    ax.clear()
    display_img = show_preprocessed if show_preprocessed is not None else roi_rgb
    h, w = display_img.shape[:2]

    # Display-only downsampling for very large images (> 1800 px), preserving exact pixel coordinates
    max_dim = max(h, w)
    if max_dim > 1800:
        step = max(2, int(np.ceil(max_dim / 1600.0)))
        img_to_show = display_img[::step, ::step]
    else:
        img_to_show = display_img

    if show_preprocessed is not None:
        ax.imshow(img_to_show, cmap="gray", extent=(0, w, h, 0), interpolation="nearest")
    else:
        ax.imshow(img_to_show, extent=(0, w, h, 0), interpolation="nearest")

    alpha_val = float(np.clip(circle_alpha, 0.05, 1.0))
    lw_val = max(0.2, float(circle_linewidth))
    center_lw = max(0.6, lw_val * 0.65)

    groups: dict[str, list[DetectedParticle]] = {"valid": [], "border": [], "manual": []}
    for p in particles:
        if p.excluded_border and exclude_border:
            groups["border"].append(p)
        elif p.source == "manual":
            groups["manual"].append(p)
        else:
            groups["valid"].append(p)

    group_styles = {
        "valid": (circle_color, "-"),
        "border": (circle_border_color, "--"),
        "manual": (circle_manual_color, "-"),
    }

    collections: dict[str, PatchCollection] = {}
    center_lines: dict[str, object] = {}

    for key, plist in groups.items():
        if not plist:
            continue
        color, linestyle = group_styles[key]
        patches = [Circle((p.x_px, p.y_px), p.radius_px) for p in plist]
        coll = PatchCollection(
            patches,
            facecolor="none",
            edgecolor=color,
            linewidth=lw_val,
            linestyle=linestyle,
            alpha=alpha_val,
        )
        ax.add_collection(coll)
        collections[key] = coll

        xs = [p.x_px for p in plist]
        ys = [p.y_px for p in plist]
        (line,) = ax.plot(
            xs,
            ys,
            linestyle="None",
            marker="+",
            color=color,
            markersize=4,
            markeredgewidth=center_lw,
            alpha=alpha_val,
            visible=bool(show_centers),
        )
        center_lines[key] = line

    # Optional 2-point interactive scale bar calibration overlay
    if calibration_points:
        xs = [pt[0] for pt in calibration_points]
        ys = [pt[1] for pt in calibration_points]
        ax.plot(xs, ys, color="#ff1744", marker="o", linewidth=2.0, markersize=6)

    valid_count = len(groups["valid"]) + len(groups["manual"])
    border_count = len(groups["border"])
    manual_count = len(groups["manual"])

    if title is None:
        parts = [f"{valid_count} valid spheres"]
        if border_count > 0:
            parts.append(f"{border_count} border excluded")
        if manual_count > 0:
            parts.append(f"{manual_count} manual")
        title = " | ".join(parts)

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("X (px)", fontsize=9)
    ax.set_ylabel("Y (px)", fontsize=9)
    ax.set_aspect("equal")

    if prev_xlim is not None and prev_ylim is not None:
        if 0 <= prev_xlim[0] < w and 0 < prev_xlim[1] <= w * 1.1 and 0 <= prev_ylim[1] < h:
            ax.set_xlim(prev_xlim)
            ax.set_ylim(prev_ylim)

    return {"collections": collections, "center_lines": center_lines}


def update_overlay_style(
    artists: dict[str, object] | None,
    circle_color: str,
    circle_border_color: str,
    circle_manual_color: str,
    circle_alpha: float,
    circle_linewidth: float,
    show_centers: bool,
) -> bool:
    """Update circle color, opacity, linewidth, and center markers in place."""
    if not artists:
        return False
    collections = artists.get("collections")
    center_lines = artists.get("center_lines")
    if not isinstance(collections, dict) or not isinstance(center_lines, dict):
        return False

    alpha_val = float(np.clip(circle_alpha, 0.05, 1.0))
    lw_val = max(0.2, float(circle_linewidth))
    center_lw = max(0.6, lw_val * 0.65)
    color_map = {
        "valid": circle_color,
        "border": circle_border_color,
        "manual": circle_manual_color,
    }

    for key, coll in collections.items():
        col = color_map.get(key, circle_color)
        coll.set_edgecolor(col)
        coll.set_linewidth(lw_val)
        coll.set_alpha(alpha_val)

    for key, line in center_lines.items():
        col = color_map.get(key, circle_color)
        line.set_color(col)
        line.set_alpha(alpha_val)
        line.set_markeredgewidth(center_lw)
        line.set_visible(bool(show_centers))

    return True


def draw_distribution(
    ax: Axes,
    particles: list[DetectedParticle],
    metrics: SizeMetrics,
    params: DetectionParams,
    title: str | None = None,
    compact_text: bool = False,
) -> None:
    """Plot adaptive histogram (Bayesian Blocks / FD) and bounded KDE for Number and/or Volume."""
    ax.clear()

    active = [p for p in particles if not (params.exclude_border and p.excluded_border)]
    diameters = np.array([p.diameter_um for p in active], dtype=np.float64)
    diameters = diameters[np.isfinite(diameters) & (diameters > 0)]

    if diameters.size == 0:
        ax.text(
            0.5,
            0.5,
            "No valid particles detected.\nAdjust detection parameters.",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=11,
            color="#666666",
        )
        ax.set_xlabel("Diameter (µm)", fontsize=10)
        ax.set_ylabel("Probability density", fontsize=10)
        ax.set_title(title or "Particle size distribution", fontsize=11, fontweight="bold")
        return

    edges = compute_histogram_edges(diameters, method=params.hist_bins)
    n_bins = max(1, int(edges.size) - 1)
    mode = params.dist_mode

    if mode in {"number", "both"}:
        ax.hist(
            diameters,
            bins=edges,
            density=True,
            histtype="stepfilled",
            color="#1f77b4",
            edgecolor="#144e78",
            alpha=0.35,
            label=f"Histogram (Number, {n_bins} bins)",
        )
        x_kde, y_kde = compute_bounded_kde(
            diameters,
            weights=None,
            bw=params.kde_bandwidth,
            boundary=params.kde_boundary,
        )
        if x_kde.size > 0:
            ax.plot(x_kde, y_kde, color="#0d47a1", linewidth=2.0, label="KDE (Number)")

    if mode in {"volume", "both"}:
        vol_weights = diameters ** 3
        ax.hist(
            diameters,
            bins=edges,
            weights=vol_weights,
            density=True,
            histtype="stepfilled",
            color="#e65100",
            edgecolor="#bf360c",
            alpha=0.28 if mode == "both" else 0.38,
            label=f"Histogram (Volume, {n_bins} bins)",
        )
        xv_kde, yv_kde = compute_bounded_kde(
            diameters,
            weights=vol_weights,
            bw=params.kde_bandwidth,
            boundary=params.kde_boundary,
        )
        if xv_kde.size > 0:
            ax.plot(
                xv_kde,
                yv_kde,
                color="#d84315",
                linewidth=2.0,
                linestyle="--" if mode == "both" else "-",
                label="KDE (Volume)",
            )

    # Vertical reference lines for median diameters
    if mode in {"number", "both"} and metrics.dn50_um is not None:
        ax.axvline(metrics.dn50_um, color="#0d47a1", linestyle=":", linewidth=1.2, alpha=0.8)
    if mode in {"volume", "both"} and metrics.dv50_um is not None:
        ax.axvline(metrics.dv50_um, color="#d84315", linestyle=":", linewidth=1.2, alpha=0.8)

    textstr = format_metrics_box(metrics, dist_mode=mode)
    props = dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#cccccc", alpha=0.9)
    ax.text(
        0.98,
        0.97,
        textstr,
        transform=ax.transAxes,
        fontsize=8.5 if compact_text else 9.5,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=props,
    )

    if metrics.sample_size_warning:
        ax.text(
            0.02,
            0.97,
            f"Warning: N={metrics.count} < {params.min_sample_warning}",
            transform=ax.transAxes,
            fontsize=8.5,
            fontweight="bold",
            color="#b71c1c",
            verticalalignment="top",
            horizontalalignment="left",
            bbox=dict(
                boxstyle="round,pad=0.3", facecolor="#ffebee", edgecolor="#ef9a9a", alpha=0.9
            ),
        )

    ax.set_xlim(left=0.0)
    ax.set_xlabel("Diameter (µm)", fontsize=10)
    ax.set_ylabel("Probability density (µm⁻¹)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.85)
    ax.set_title(title or "Diameter distribution", fontsize=11, fontweight="bold")


def create_export_figures(
    roi_rgb: np.ndarray | None,
    particles: list[DetectedParticle],
    metrics: SizeMetrics,
    params: DetectionParams,
    sample_name: str,
) -> tuple[Figure | None, Figure]:
    """Create high-resolution figures for export (combined view + standalone histogram)."""
    fig_combined: Figure | None = None
    if roi_rgb is not None:
        fig_combined = Figure(figsize=(16, 7), dpi=150)
        ax1 = fig_combined.add_subplot(1, 2, 1)
        ax2 = fig_combined.add_subplot(1, 2, 2)
        draw_annotated_image(
            ax1,
            roi_rgb,
            particles,
            exclude_border=params.exclude_border,
            title=f"{sample_name} — {metrics.count} valid spheres",
            circle_color=params.circle_color,
            circle_border_color=params.circle_border_color,
            circle_manual_color=params.circle_manual_color,
            circle_alpha=params.circle_alpha,
            circle_linewidth=params.circle_linewidth,
            show_centers=params.show_centers,
        )
        draw_distribution(
            ax2,
            particles,
            metrics,
            params,
            title=f"Distribution — {sample_name}",
        )
        fig_combined.tight_layout()

    fig_hist = Figure(figsize=(9, 5.5), dpi=150)
    ax_h = fig_hist.add_subplot(1, 1, 1)
    draw_distribution(
        ax_h,
        particles,
        metrics,
        params,
        title=f"Particle Size Distribution — {sample_name}",
    )
    fig_hist.tight_layout()
    return fig_combined, fig_hist
