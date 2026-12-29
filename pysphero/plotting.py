"""Matplotlib rendering for annotated RGB micrographs and particle size distributions."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PatchCollection
from matplotlib.colors import to_hex, to_rgb
from matplotlib.figure import Figure
from matplotlib.offsetbox import AnchoredText
from matplotlib.patches import Circle

from .metrology import compute_bounded_kde, compute_histogram_edges, miles_lantuejoul_weights
from .models import DetectedParticle, DetectionParams, SizeMetrics, get_unit_spec


def _darken_hex(color: str, factor: float = 0.72) -> str:
    """Return a slightly darker shade of a hex/named color for crisp KDE & edge strokes."""
    try:
        r, g, b = to_rgb(color)
        return to_hex((max(0.0, r * factor), max(0.0, g * factor), max(0.0, b * factor)))
    except Exception:
        return color


def format_metrics_box(
    metrics: SizeMetrics, dist_mode: str = "both", display_unit: str = "um"
) -> str:
    """Format the summary metrics text box overlaid on the distribution plot."""
    if metrics.count == 0:
        return "No valid particles"

    u = get_unit_spec(display_unit)
    f = float(u["from_um"])
    tex = str(u["latex"])
    dec = int(u["decimals"])

    lines = [f"$N = {metrics.count}$"]
    if metrics.excluded_border_count > 0:
        lines[0] += f" (border: {metrics.excluded_border_count})"
    if metrics.miles_lantuejoul_applied:
        lines[0] += " [ISO ML]"

    lines.append(
        rf"$d_{{mean}} = {metrics.mean_um * f:.{dec}f}\ {tex}$  ($\sigma = {metrics.std_um * f:.{dec}f}$, CV {metrics.cv_percent:.1f}%)"
    )

    if dist_mode in {"number", "both"}:
        span_n_txt = f" | Span {metrics.span_n:.2f}" if metrics.span_n is not None else ""
        lines.append(
            rf"$D_{{n10}}/D_{{n50}}/D_{{n90}} = {metrics.dn10_um * f:.{dec}f} / {metrics.dn50_um * f:.{dec}f} / {metrics.dn90_um * f:.{dec}f}\ {tex}${span_n_txt}"
        )

    if dist_mode in {"volume", "both"}:
        span_v_txt = f" | Span {metrics.span_v:.2f}" if metrics.span_v is not None else ""
        lines.append(
            rf"$D_{{v10}}/D_{{v50}}/D_{{v90}} = {metrics.dv10_um * f:.{dec}f} / {metrics.dv50_um * f:.{dec}f} / {metrics.dv90_um * f:.{dec}f}\ {tex}${span_v_txt}"
        )
        if metrics.d32_um is not None and metrics.d43_um is not None:
            lines.append(
                rf"$D[3,2] = {metrics.d32_um * f:.{dec}f}\ {tex}$ | $D[4,3] = {metrics.d43_um * f:.{dec}f}\ {tex}$"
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
    show_circles: bool = True,
    show_centers: bool = True,
    preserve_view: bool = False,
    dark_theme: bool = False,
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
            visible=bool(show_circles),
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

    ax.set_facecolor("#ffffff")
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("X (px)", fontsize=9)
    ax.set_ylabel("Y (px)", fontsize=9)
    ax.set_aspect("equal")

    restored = False
    if prev_xlim is not None and prev_ylim is not None:
        if (
            prev_xlim[0] < prev_xlim[1]
            and prev_xlim[1] > 0
            and prev_xlim[0] < w
            and prev_ylim[0] > prev_ylim[1]
            and prev_ylim[0] > 0
            and prev_ylim[1] < h
        ):
            ax.set_xlim(prev_xlim)
            ax.set_ylim(prev_ylim)
            restored = True
    if not restored:
        # Lock exact image extent (prevents ax.plot autoscale from adding padding margins)
        ax.set_xlim(0.0, float(w))
        ax.set_ylim(float(h), 0.0)

    return {"collections": collections, "center_lines": center_lines}


def update_overlay_style(
    artists: dict[str, object] | None,
    circle_color: str,
    circle_border_color: str,
    circle_manual_color: str,
    circle_alpha: float,
    circle_linewidth: float,
    show_centers: bool,
    show_circles: bool = True,
) -> bool:
    """Update circle visibility, color, opacity, linewidth, and center markers in place."""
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
        coll.set_visible(bool(show_circles))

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
    roi_shape: tuple[int, int] | None = None,
    dark_theme: bool = False,
) -> None:
    """Plot adaptive histogram (Bayesian Blocks / FD) and bounded KDE for Number and/or Volume."""
    ax.clear()
    ax.set_facecolor("#ffffff")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#000000")

    u = get_unit_spec(params.display_unit)
    f_unit = float(u["from_um"])
    sym = str(u["symbol"])

    base_fs = max(6.0, min(24.0, float(params.plot_font_size)))
    tick_fs = max(6.0, base_fs - 1.0)
    legend_fs = max(6.0, base_fs - 1.5)
    box_fs = max(6.0, base_fs - (1.5 if compact_text else 0.5))
    title_fs = base_fs + 1.0

    num_fill = str(params.plot_number_color or "#1f77b4")
    num_edge = _darken_hex(num_fill, 0.68)
    num_line = _darken_hex(num_fill, 0.58)
    vol_fill = str(params.plot_volume_color or "#e65100")
    vol_edge = _darken_hex(vol_fill, 0.75)
    vol_line = _darken_hex(vol_fill, 0.85)

    active = [p for p in particles if not (params.exclude_border and p.excluded_border)]
    valid_particles = [p for p in active if np.isfinite(p.diameter_um) and p.diameter_um > 0]
    diameters = np.array([p.diameter_um * f_unit for p in valid_particles], dtype=np.float64)

    if diameters.size == 0:
        ax.text(
            0.5,
            0.5,
            "No valid particles detected.\nAdjust detection parameters.",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=base_fs + 1.0,
            color="#666666",
        )
        ax.set_xlabel(f"Diameter ({sym})", fontsize=base_fs)
        ax.set_ylabel("Probability density", fontsize=base_fs)
        ax.tick_params(labelsize=tick_fs)
        if title is None:
            ax.set_title("Particle size distribution", fontsize=title_fs, fontweight="bold")
        elif title:
            ax.set_title(title, fontsize=title_fs, fontweight="bold")
        return

    w_ml = (
        miles_lantuejoul_weights(
            valid_particles, roi_shape, border_margin_px=params.border_margin_px
        )
        if (params.use_miles_lantuejoul and params.exclude_border and roi_shape is not None)
        else None
    )

    edges = compute_histogram_edges(diameters, method=params.hist_bins)
    n_bins = max(1, int(edges.size) - 1)
    mode = params.dist_mode

    if mode in {"number", "both"}:
        ax.hist(
            diameters,
            bins=edges,
            weights=w_ml,
            density=True,
            histtype="stepfilled",
            color=num_fill,
            edgecolor=num_edge,
            alpha=0.35,
            label=f"Histogram (Number, {n_bins} bins)",
        )
        x_kde, y_kde = compute_bounded_kde(
            diameters,
            weights=w_ml,
            bw=params.kde_bandwidth,
            boundary=params.kde_boundary,
        )
        if x_kde.size > 0:
            ax.plot(x_kde, y_kde, color=num_line, linewidth=2.0, label="KDE (Number)")

    if mode in {"volume", "both"}:
        vol_weights = (w_ml * (diameters ** 3)) if w_ml is not None else (diameters ** 3)
        ax.hist(
            diameters,
            bins=edges,
            weights=vol_weights,
            density=True,
            histtype="stepfilled",
            color=vol_fill,
            edgecolor=vol_edge,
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
                color=vol_line,
                linewidth=2.0,
                linestyle="--" if mode == "both" else "-",
                label="KDE (Volume)",
            )

    # Vertical reference lines for median diameters
    if mode in {"number", "both"} and metrics.dn50_um is not None:
        ax.axvline(metrics.dn50_um * f_unit, color=num_line, linestyle=":", linewidth=1.2, alpha=0.8)
    if mode in {"volume", "both"} and metrics.dv50_um is not None:
        ax.axvline(metrics.dv50_um * f_unit, color=vol_line, linestyle=":", linewidth=1.2, alpha=0.8)

    # Use identical point inset from axes borders for both Metrics box and Legend
    # so top/bottom/side edges align pixel-for-pixel across all window sizes and DPIs.
    border_pts = 0.5 * legend_fs
    metrics_loc = str(params.plot_metrics_loc or "upper right")
    valid_locs = {"upper right", "upper left", "lower right", "lower left"}
    if metrics_loc in valid_locs:
        textstr = format_metrics_box(metrics, dist_mode=mode, display_unit=params.display_unit)
        at = AnchoredText(
            textstr,
            loc=metrics_loc,
            prop=dict(size=box_fs),
            pad=0.45,
            borderpad=border_pts / max(1.0, box_fs),
            frameon=True,
        )
        at.txt._text.set_multialignment("right" if "right" in metrics_loc else "left")
        at.patch.set_boxstyle("round,pad=0.0,rounding_size=0.2")
        at.patch.set_facecolor("white")
        at.patch.set_edgecolor("#cccccc")
        at.patch.set_alpha(0.9)
        ax.add_artist(at)

    legend_loc = str(params.plot_legend_loc or "upper left")
    if metrics.sample_size_warning:
        # Pick an unoccupied corner so the warning never overlaps Metrics box or Legend
        occupied = {metrics_loc, legend_loc}
        warn_loc = next(
            (c for c in ("lower left", "lower right", "upper left", "upper right") if c not in occupied),
            "lower left",
        )
        at_warn = AnchoredText(
            f"Warning: N={metrics.count} < {params.min_sample_warning}",
            loc=warn_loc,
            prop=dict(size=legend_fs, weight="bold", color="#b71c1c"),
            pad=0.35,
            borderpad=border_pts / max(1.0, legend_fs),
            frameon=True,
        )
        at_warn.patch.set_boxstyle("round,pad=0.0,rounding_size=0.2")
        at_warn.patch.set_facecolor("#ffebee")
        at_warn.patch.set_edgecolor("#ef9a9a")
        at_warn.patch.set_alpha(0.9)
        ax.add_artist(at_warn)

    ax.set_xlim(left=0.0)
    ax.set_xlabel(f"Diameter ({sym})", fontsize=base_fs)
    ax.set_ylabel(f"Probability density ({sym}⁻¹)", fontsize=base_fs)
    ax.tick_params(labelsize=tick_fs)
    ax.grid(True, linestyle="--", alpha=0.3)

    if legend_loc != "none":
        ax.legend(
            loc=legend_loc,
            fontsize=legend_fs,
            framealpha=0.85,
            borderaxespad=border_pts / max(1.0, legend_fs),
        )
    if title is None:
        ax.set_title("Diameter distribution", fontsize=title_fs, fontweight="bold")
    elif title:
        ax.set_title(title, fontsize=title_fs, fontweight="bold")


def create_export_figures(
    roi_rgb: np.ndarray | None,
    particles: list[DetectedParticle],
    metrics: SizeMetrics,
    params: DetectionParams,
    sample_name: str,
    roi_shape: tuple[int, int] | None = None,
) -> tuple[Figure | None, Figure]:
    """Create high-resolution figures for export (combined view + standalone histogram)."""
    eff_roi = roi_shape if roi_shape is not None else (
        (roi_rgb.shape[0], roi_rgb.shape[1]) if roi_rgb is not None else None
    )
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
            show_circles=params.show_circles,
            show_centers=params.show_centers,
        )
        draw_distribution(
            ax2,
            particles,
            metrics,
            params,
            title=f"Distribution — {sample_name}",
            roi_shape=eff_roi,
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
        roi_shape=eff_roi,
    )
    fig_hist.tight_layout()
    return fig_combined, fig_hist
