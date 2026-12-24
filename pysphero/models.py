"""Typed data models for the spherical particle size analysis pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ScalePreset:
    """Spatial calibration preset for a microscope setup/magnification (nm/pixel)."""

    name: str
    nm_per_px: float
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScalePreset:
        return cls(
            name=str(data["name"]),
            nm_per_px=float(data["nm_per_px"]),
            description=str(data.get("description", "")),
        )


@dataclass
class DetectionParams:
    """Complete set of analysis parameters (JSON-serializable for reproducibility)."""

    # Scale & ROI
    scale_nm_per_px: float = 694.17
    crop_top: int = 0
    crop_bottom: int = 0
    crop_left: int = 0
    crop_right: int = 0

    # Preprocessing
    color_channel: str = "gray"  # "gray", "red", "green", "blue", "hsv_s", "hsv_v"
    invert_image: bool = False
    background_correction: str = "none"  # "none", "divide_gaussian", "rolling_ball_bright", "rolling_ball_dark", "tophat", "blackhat"
    background_radius: int = 51
    use_contrast_stretch: bool = False
    stretch_low_pct: float = 1.0
    stretch_high_pct: float = 99.0
    gamma: float = 1.0
    use_clahe: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_size: int = 8
    blur_method: str = "median"  # "none", "median", "gaussian", "bilateral"
    blur_ksize: int = 5
    bilateral_sigma_color: float = 35.0
    bilateral_sigma_space: float = 5.0
    use_unsharp_mask: bool = False
    unsharp_radius: float = 2.0
    unsharp_amount: float = 1.0

    # Detection engine
    detector: str = "hough"  # "hough" or "watershed"

    # Hough ALT parameters (OpenCV HOUGH_GRADIENT_ALT)
    hough_dp: float = 1.5
    hough_min_dist: float = 14.0  # minimum center-to-center distance in pixels
    hough_param1: float = 300.0  # Canny upper edge threshold
    hough_param2: float = 0.85  # circularity perfection score (0..1)
    min_radius_px: int = 3
    max_radius_px: int = 70

    # Watershed parameters (Thresholding + Distance Transform)
    ws_threshold_method: str = "otsu"  # "otsu", "adaptive", "manual"
    ws_manual_threshold: int = 128
    ws_adaptive_block_size: int = 51
    ws_adaptive_c: float = 5.0
    ws_dark_objects: bool = True
    ws_min_distance: int = 10
    ws_min_circularity: float = 0.65
    ws_max_eccentricity: float = 0.75
    ws_morph_open_radius: int = 1

    # Post-filtering
    exclude_border: bool = True
    border_margin_px: int = 2
    min_contrast: float = 0.0  # 0 = disabled
    nms_max_overlap: float = 0.35  # 1.0 = disabled

    # Distribution & Metrology
    dist_mode: str = "both"  # "number", "volume", "both"
    hist_bins: str = "blocks"  # "blocks", "fd", "auto", "sturges"
    kde_bandwidth: str = "silverman"  # "silverman", "ISJ"
    kde_boundary: str = "log"  # "log", "reflect", "none"
    min_sample_warning: int = 200

    # Circle overlay style (visual preview & PNG export)
    circle_color: str = "#39ff14"
    circle_border_color: str = "#ff9800"
    circle_manual_color: str = "#00e5ff"
    circle_alpha: float = 0.88
    circle_linewidth: float = 1.5
    show_centers: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DetectionParams:
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class DetectedParticle:
    """Single detected spherical particle (sub-pixel floating-point coordinates preserved)."""

    id: int
    x_px: float
    y_px: float
    radius_px: float
    diameter_um: float
    circularity: float | None = None
    eccentricity: float | None = None
    contrast: float | None = None
    excluded_border: bool = False
    source: str = "auto"  # "auto" or "manual"
    image_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SizeMetrics:
    """Number-weighted and volume-weighted particle size distribution metrics."""

    count: int = 0
    excluded_border_count: int = 0
    mean_um: float | None = None
    std_um: float | None = None
    cv_percent: float | None = None
    dn10_um: float | None = None
    dn50_um: float | None = None
    dn90_um: float | None = None
    span_n: float | None = None
    dv10_um: float | None = None
    dv50_um: float | None = None
    dv90_um: float | None = None
    span_v: float | None = None
    d32_um: float | None = None
    d43_um: float | None = None
    min_um: float | None = None
    max_um: float | None = None
    sample_size_warning: bool = False
    warning_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ImageAnalysisResult:
    """Complete analysis output for a single microscopy image."""

    image_path: str
    image_name: str
    original_shape: tuple[int, int]  # (height, width)
    roi_bounds: tuple[int, int, int, int]  # (y0, y1, x0, x1)
    particles: list[DetectedParticle] = field(default_factory=list)
    metrics: SizeMetrics = field(default_factory=SizeMetrics)
    params: DetectionParams = field(default_factory=DetectionParams)
    metadata_scale_nm_per_px: float | None = None
    metadata_scale_info: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def valid_particles(self) -> list[DetectedParticle]:
        if self.params.exclude_border:
            return [p for p in self.particles if not p.excluded_border]
        return list(self.particles)

    @property
    def border_particles(self) -> list[DetectedParticle]:
        return [p for p in self.particles if p.excluded_border]


@dataclass
class BatchAnalysisResult:
    """Aggregated result of a multi-image batch folder analysis."""

    folder_path: str
    image_results: list[ImageAnalysisResult] = field(default_factory=list)
    all_particles: list[DetectedParticle] = field(default_factory=list)
    global_metrics: SizeMetrics = field(default_factory=SizeMetrics)
    params: DetectionParams = field(default_factory=DetectionParams)
    errors: list[tuple[str, str]] = field(default_factory=list)
