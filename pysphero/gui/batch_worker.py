"""Background QThread workers for non-blocking single-image and multi-image batch analysis."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from ..autotune import run_autotune
from ..detection import analyze_image_array, analyze_image_file
from ..metrology import compute_metrics
from ..models import BatchAnalysisResult, DetectedParticle, DetectionParams, ImageAnalysisResult


class SingleImageWorker(QThread):
    """Run preprocessing and sphere detection on a single image in a background thread."""

    finished_analysis = Signal(int, object, object, object)  # req_id, result, roi_rgb, gray
    failed = Signal(int, str)

    def __init__(
        self,
        request_id: int,
        image_rgb,
        params: DetectionParams,
        image_path: str,
        image_name: str,
        metadata_scale: float | None,
        metadata_info: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.request_id = request_id
        self.image_rgb = image_rgb
        self.params = DetectionParams.from_dict(params.to_dict())
        self.image_path = image_path
        self.image_name = image_name
        self.metadata_scale = metadata_scale
        self.metadata_info = metadata_info

    def run(self) -> None:
        try:
            result, roi_rgb, gray = analyze_image_array(
                image_rgb=self.image_rgb,
                params=self.params,
                image_path=self.image_path,
                image_name=self.image_name,
                metadata_scale=self.metadata_scale,
                metadata_info=self.metadata_info,
            )
            self.finished_analysis.emit(self.request_id, result, roi_rgb, gray)
        except Exception as exc:
            self.failed.emit(self.request_id, str(exc))


class BatchWorker(QThread):
    """Run sphere detection across a folder of images in the background."""

    progress = Signal(int, int, str)  # index, total, filename
    finished_batch = Signal(object)  # BatchAnalysisResult
    failed = Signal(str)

    def __init__(
        self,
        folder_path: str,
        image_paths: list[Path],
        params: DetectionParams,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.folder_path = folder_path
        self.image_paths = list(image_paths)
        self.params = DetectionParams.from_dict(params.to_dict())
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:
        try:
            image_results: list[ImageAnalysisResult] = []
            all_particles: list[DetectedParticle] = []
            errors: list[tuple[str, str]] = []

            total = len(self.image_paths)
            next_global_id = 1

            for idx, img_path in enumerate(self.image_paths, start=1):
                if self._cancel_requested:
                    break
                self.progress.emit(idx, total, img_path.name)
                try:
                    res, _, _ = analyze_image_file(str(img_path), self.params)
                    image_results.append(res)
                    for p in res.particles:
                        all_particles.append(
                            DetectedParticle(
                                id=next_global_id,
                                x_px=p.x_px,
                                y_px=p.y_px,
                                radius_px=p.radius_px,
                                diameter_um=p.diameter_um,
                                circularity=p.circularity,
                                eccentricity=p.eccentricity,
                                contrast=p.contrast,
                                excluded_border=p.excluded_border,
                                source=p.source,
                                image_name=res.image_name,
                            )
                        )
                        next_global_id += 1
                except Exception as exc:
                    errors.append((str(img_path), str(exc)))

            roi_shapes = {
                (r.roi_bounds[1] - r.roi_bounds[0], r.roi_bounds[3] - r.roi_bounds[2])
                for r in image_results
            }
            uniform_roi = next(iter(roi_shapes)) if len(roi_shapes) == 1 else None

            global_metrics = compute_metrics(
                particles=all_particles,
                exclude_border=self.params.exclude_border,
                min_sample_warning=self.params.min_sample_warning,
                use_miles_lantuejoul=self.params.use_miles_lantuejoul,
                roi_shape=uniform_roi,
                border_margin_px=self.params.border_margin_px,
            )

            # Aggregate per-image quality metrics (count-weighted mean for A & C, sum for Q)
            q_items = [
                (r.metrics.count, r.metrics.quality_alignment, r.metrics.quality_coverage, r.metrics.quality_score)
                for r in image_results
                if r.metrics.count > 0 and r.metrics.quality_score is not None
            ]
            if q_items:
                total_q_n = sum(n for n, _, _, _ in q_items)
                if total_q_n > 0:
                    global_metrics.quality_alignment = (
                        sum(n * a for n, a, _, _ in q_items if a is not None) / total_q_n
                    )
                    global_metrics.quality_coverage = (
                        sum(n * c for n, _, c, _ in q_items if c is not None) / total_q_n
                    )
                global_metrics.quality_score = sum(q for _, _, _, q in q_items if q is not None)

            batch = BatchAnalysisResult(
                folder_path=self.folder_path,
                image_results=image_results,
                all_particles=all_particles,
                global_metrics=global_metrics,
                params=self.params,
                errors=errors,
            )
            self.finished_batch.emit(batch)
        except Exception as exc:
            self.failed.emit(str(exc))


class AutoTuneWorker(QThread):
    """Run 3-tier Auto-Tune optimization in the background without freezing the GUI."""

    progress = Signal(int, int, str, float, float)  # done, total, stage_msg, elapsed_s, eta_s
    finished_autotune = Signal(object)  # AutoTuneResult
    failed = Signal(str)

    def __init__(
        self,
        roi_rgb,
        base_params: DetectionParams,
        mode: str = "thorough",
        scope: str = "all",
        keep_radius_bounds: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.roi_rgb = roi_rgb.copy()
        self.base_params = DetectionParams.from_dict(base_params.to_dict())
        self.mode = mode
        self.scope = scope
        self.keep_radius_bounds = keep_radius_bounds
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:
        try:
            result = run_autotune(
                roi_rgb=self.roi_rgb,
                base_params=self.base_params,
                mode=self.mode,
                scope=self.scope,
                keep_radius_bounds=self.keep_radius_bounds,
                progress_cb=lambda d, t, m, el, eta: self.progress.emit(d, t, m, el, eta),
                cancel_check=lambda: self._cancel_requested,
            )
            self.finished_autotune.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))
