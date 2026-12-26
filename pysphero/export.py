"""Reproducible exports: raw particle CSV, full JSON report with parameters, and HD PNG figures."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .models import BatchAnalysisResult, DetectedParticle, ImageAnalysisResult
from .plotting import create_export_figures


def _write_particles_csv(path: Path, particles: list[DetectedParticle]) -> None:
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
    fig_hist.savefig(fig_hist_path, dpi=600, bbox_inches="tight")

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
) -> dict[str, Path]:
    """Export aggregated batch results (global CSV, per-image summary CSV, JSON report, 600 dpi histogram)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = sample_name or Path(batch.folder_path).name or "batch_analysis"

    csv_all_path = out / f"{stem}_batch_particles.csv"
    csv_summary_path = out / f"{stem}_per_image_summary.csv"
    json_path = out / f"{stem}_batch_report.json"
    fig_hist_path = out / f"{stem}_batch_histogram_600dpi.png"

    _write_particles_csv(csv_all_path, batch.all_particles)

    summary_fields = [
        "image_name",
        "count",
        "excluded_border_count",
        "mean_um",
        "std_um",
        "cv_percent",
        "dn10_um",
        "dn50_um",
        "dn90_um",
        "span_n",
        "dv10_um",
        "dv50_um",
        "dv90_um",
        "span_v",
        "d32_um",
        "d43_um",
    ]
    with csv_summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()

        def _row(name: str, m_dict: dict[str, Any]) -> dict[str, Any]:
            row: dict[str, Any] = {"image_name": name}
            for k in summary_fields[1:]:
                val = m_dict.get(k)
                if val is None:
                    row[k] = ""
                elif isinstance(val, int):
                    row[k] = val
                else:
                    row[k] = f"{val:.4f}"
            return row

        for r in batch.image_results:
            writer.writerow(_row(r.image_name, r.metrics.to_dict()))
        writer.writerow(_row("GLOBAL_AGGREGATED", batch.global_metrics.to_dict()))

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

    return {
        "particles_csv": csv_all_path,
        "summary_csv": csv_summary_path,
        "report_json": json_path,
        "histogram_png": fig_hist_path,
    }
