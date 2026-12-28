"""Reproducible exports: raw particle CSV, metrics CSV, full JSON report, and HD PNG figures."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .models import (
    BatchAnalysisResult,
    DetectedParticle,
    ImageAnalysisResult,
    SizeMetrics,
    get_unit_spec,
)
from .plotting import create_export_figures


@dataclass
class BatchExportOptions:
    """User-selectable export items for batch processing."""

    global_distribution: bool = True
    global_particles_csv: bool = True
    global_metrics_csv: bool = True
    per_image_distribution: bool = False
    per_image_particles_csv: bool = False
    per_image_metrics_csv: bool = False
    report_json: bool = True

    def any_selected(self) -> bool:
        return any(
            (
                self.global_distribution,
                self.global_particles_csv,
                self.global_metrics_csv,
                self.per_image_distribution,
                self.per_image_particles_csv,
                self.per_image_metrics_csv,
                self.report_json,
            )
        )


def _write_particles_csv(path: Path, particles: list[DetectedParticle]) -> None:
    """Write full single-image particle CSV (canonical µm schema)."""
    fieldnames = [
        "image_name",
        "id",
        "x_px",
        "y_px",
        "radius_px",
        "diameter_um",
        "circularity",
        "eccentricity",
        "contrast",
        "excluded_border",
        "source",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in particles:
            writer.writerow(
                {
                    "image_name": p.image_name,
                    "id": p.id,
                    "x_px": f"{p.x_px:.3f}",
                    "y_px": f"{p.y_px:.3f}",
                    "radius_px": f"{p.radius_px:.3f}",
                    "diameter_um": f"{p.diameter_um:.4f}",
                    "circularity": "" if p.circularity is None else f"{p.circularity:.4f}",
                    "eccentricity": "" if p.eccentricity is None else f"{p.eccentricity:.4f}",
                    "contrast": "" if p.contrast is None else f"{p.contrast:.2f}",
                    "excluded_border": int(p.excluded_border),
                    "source": p.source,
                }
            )


def _write_batch_particles_csv(
    path: Path,
    particles: list[DetectedParticle],
    display_unit: str = "um",
    include_image: bool = True,
) -> None:
    """Write clean particle CSV with columns: (Image,) ID, X (px), Y (px), Radius (px), Diameter, Border Excl."""
    u = get_unit_spec(display_unit)
    f_unit = float(u["from_um"])
    sym = str(u["symbol"])
    dec = int(u["table_decimals"])
    diam_col = f"Diameter ({sym})"

    fieldnames = (
        ["Image", "ID", "X (px)", "Y (px)", "Radius (px)", diam_col, "Border Excl"]
        if include_image
        else ["ID", "X (px)", "Y (px)", "Radius (px)", diam_col, "Border Excl"]
    )
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in particles:
            row: dict[str, Any] = {
                "ID": p.id,
                "X (px)": f"{p.x_px:.3f}",
                "Y (px)": f"{p.y_px:.3f}",
                "Radius (px)": f"{p.radius_px:.3f}",
                diam_col: f"{p.diameter_um * f_unit:.{dec}f}",
                "Border Excl": "Yes" if p.excluded_border else "No",
            }
            if include_image:
                row["Image"] = p.image_name
            writer.writerow(row)


def _write_metrics_csv(
    path: Path,
    metrics: SizeMetrics,
    display_unit: str = "um",
) -> None:
    """Write human-readable 2-column (Metric, Value) CSV matching Tab 2's granulometry metrics."""
    u = get_unit_spec(display_unit)
    f_unit = float(u["from_um"])
    sym = str(u["symbol"])
    dec = int(u["table_decimals"])

    def _fmt_len(val_um: float | None) -> str:
        return "" if val_um is None else f"{val_um * f_unit:.{dec}f}"

    def _fmt_num(val: float | None, digits: int = 3) -> str:
        return "" if val is None else f"{val:.{digits}f}"

    rows = [
        ("Valid particle count", str(metrics.count)),
        ("Border-excluded particles", str(metrics.excluded_border_count)),
        (f"Mean diameter ({sym})", _fmt_len(metrics.mean_um)),
        (f"Standard deviation ({sym})", _fmt_len(metrics.std_um)),
        ("CV (%)", _fmt_num(metrics.cv_percent, 2)),
        (f"Min diameter ({sym})", _fmt_len(metrics.min_um)),
        (f"Max diameter ({sym})", _fmt_len(metrics.max_um)),
        (f"Dn10 ({sym})", _fmt_len(metrics.dn10_um)),
        (f"Dn50 ({sym})", _fmt_len(metrics.dn50_um)),
        (f"Dn90 ({sym})", _fmt_len(metrics.dn90_um)),
        ("Span (Number)", _fmt_num(metrics.span_n, 3)),
        (f"Dv10 ({sym})", _fmt_len(metrics.dv10_um)),
        (f"Dv50 ({sym})", _fmt_len(metrics.dv50_um)),
        (f"Dv90 ({sym})", _fmt_len(metrics.dv90_um)),
        ("Span (Volume)", _fmt_num(metrics.span_v, 3)),
        (f"Sauter mean D[3,2] ({sym})", _fmt_len(metrics.d32_um)),
        (f"De Brouckere mean D[4,3] ({sym})", _fmt_len(metrics.d43_um)),
        ("Radial alignment A", _fmt_num(metrics.quality_alignment, 3)),
        ("Edge coverage C", _fmt_num(metrics.quality_coverage, 3)),
        ("Quality score Q", _fmt_num(metrics.quality_score, 1)),
        ("ISO 13322-1 Miles-Lantuejoul", "Yes" if metrics.miles_lantuejoul_applied else "No"),
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Value"])
        writer.writerows(rows)


def export_single_result(
    result: ImageAnalysisResult,
    roi_rgb: np.ndarray,
    output_dir: str | Path,
    prefix: str | None = None,
) -> dict[str, Path]:
    """Export raw CSV, JSON report (metrics + parameters), and PNG figures (combined & 600 dpi histogram)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = prefix or result.image_name or "analysis"

    csv_path = out / f"{stem}_particles.csv"
    json_path = out / f"{stem}_report.json"
    fig_full_path = out / f"{stem}_combined_figure.png"
    fig_hist_path = out / f"{stem}_histogram_600dpi.png"

    _write_particles_csv(csv_path, result.particles)

    report: dict[str, Any] = {
        "app_version": __version__,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "single_image",
        "image_path": result.image_path,
        "image_name": result.image_name,
        "original_shape_hw": list(result.original_shape),
        "roi_bounds_y0_y1_x0_x1": list(result.roi_bounds),
        "metadata_scale_nm_per_px": result.metadata_scale_nm_per_px,
        "metadata_scale_info": result.metadata_scale_info,
        "metrics": result.metrics.to_dict(),
        "params": result.params.to_dict(),
        "warnings": result.warnings,
    }
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    fig_combined, fig_hist = create_export_figures(
        roi_rgb=roi_rgb,
        particles=result.particles,
        metrics=result.metrics,
        params=result.params,
        sample_name=stem,
    )
    if fig_combined is not None:
        fig_combined.savefig(fig_full_path, dpi=200, bbox_inches="tight")
        fig_combined.clf()
    fig_hist.savefig(fig_hist_path, dpi=600, bbox_inches="tight")
    fig_hist.clf()

    return {
        "particles_csv": csv_path,
        "report_json": json_path,
        "full_figure_png": fig_full_path,
        "histogram_png": fig_hist_path,
    }


def export_batch_result(
    batch: BatchAnalysisResult,
    output_dir: str | Path,
    sample_name: str | None = None,
    options: BatchExportOptions | None = None,
) -> dict[str, Path]:
    """Export selectable aggregated and/or per-image batch results."""
    opts = options if options is not None else BatchExportOptions()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = sample_name or Path(batch.folder_path).name or "batch_analysis"
    unit = batch.params.display_unit
    exported: dict[str, Path] = {}

    # 1. Aggregated (all images) exports
    if opts.global_particles_csv:
        csv_all_path = out / f"{stem}_batch_particles.csv"
        _write_batch_particles_csv(csv_all_path, batch.all_particles, display_unit=unit, include_image=True)
        exported["particles_csv"] = csv_all_path

    if opts.global_metrics_csv:
        csv_metrics_path = out / f"{stem}_batch_metrics.csv"
        _write_metrics_csv(csv_metrics_path, batch.global_metrics, display_unit=unit)
        exported["metrics_csv"] = csv_metrics_path

    if opts.report_json:
        json_path = out / f"{stem}_batch_report.json"
        report: dict[str, Any] = {
            "app_version": __version__,
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "mode": "batch",
            "folder_path": batch.folder_path,
            "image_count": len(batch.image_results),
            "global_metrics": batch.global_metrics.to_dict(),
            "params": batch.params.to_dict(),
            "per_image": [
                {
                    "image_name": r.image_name,
                    "image_path": r.image_path,
                    "metrics": r.metrics.to_dict(),
                    "warnings": r.warnings,
                }
                for r in batch.image_results
            ],
            "errors": [{"file": p, "error": e} for p, e in batch.errors],
        }
        json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        exported["report_json"] = json_path

    if opts.global_distribution:
        fig_hist_path = out / f"{stem}_batch_histogram_600dpi.png"
        roi_shapes = {
            (r.roi_bounds[1] - r.roi_bounds[0], r.roi_bounds[3] - r.roi_bounds[2])
            for r in batch.image_results
        }
        uniform_roi = next(iter(roi_shapes)) if len(roi_shapes) == 1 else None
        _, fig_hist = create_export_figures(
            roi_rgb=None,
            particles=batch.all_particles,
            metrics=batch.global_metrics,
            params=batch.params,
            sample_name=f"{stem} (Batch, {len(batch.image_results)} images)",
            roi_shape=uniform_roi,
        )
        fig_hist.savefig(fig_hist_path, dpi=600, bbox_inches="tight")
        fig_hist.clf()
        exported["histogram_png"] = fig_hist_path

    # 2. Per-image exports (saved inside a clean per_image/ subfolder)
    need_per_image = (
        opts.per_image_distribution or opts.per_image_particles_csv or opts.per_image_metrics_csv
    )
    if need_per_image and batch.image_results:
        per_dir = out / "per_image"
        per_dir.mkdir(parents=True, exist_ok=True)
        used_stems: dict[str, int] = {}

        for idx, res in enumerate(batch.image_results, start=1):
            base_stem = res.image_name or f"image_{idx:03d}"
            count_seen = used_stems.get(base_stem, 0)
            used_stems[base_stem] = count_seen + 1
            safe_stem = base_stem if count_seen == 0 else f"{base_stem}_{count_seen + 1}"

            if opts.per_image_particles_csv:
                p_csv = per_dir / f"{safe_stem}_particles.csv"
                _write_batch_particles_csv(
                    p_csv, res.particles, display_unit=unit, include_image=False
                )
                exported[f"per_image_particles_{safe_stem}"] = p_csv

            if opts.per_image_metrics_csv:
                m_csv = per_dir / f"{safe_stem}_metrics.csv"
                _write_metrics_csv(m_csv, res.metrics, display_unit=unit)
                exported[f"per_image_metrics_{safe_stem}"] = m_csv

            if opts.per_image_distribution:
                h_png = per_dir / f"{safe_stem}_histogram_600dpi.png"
                img_roi = (
                    res.roi_bounds[1] - res.roi_bounds[0],
                    res.roi_bounds[3] - res.roi_bounds[2],
                )
                _, fig_img = create_export_figures(
                    roi_rgb=None,
                    particles=res.particles,
                    metrics=res.metrics,
                    params=batch.params,
                    sample_name=safe_stem,
                    roi_shape=img_roi,
                )
                fig_img.savefig(h_png, dpi=600, bbox_inches="tight")
                fig_img.clf()
                exported[f"per_image_histogram_{safe_stem}"] = h_png

    return exported
