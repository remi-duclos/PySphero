"""Main PySide6 desktop window for PySphero."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QColor, QIcon
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from .. import __version__, get_asset_path
from ..detection import analyze_image_array, is_touching_border
from ..export import export_batch_result, export_single_result
from ..image_io import extract_scale_from_metadata, list_images_in_folder, load_image_rgb
from ..metrology import compute_metrics
from ..models import (
    BatchAnalysisResult,
    DetectedParticle,
    DetectionParams,
    ImageAnalysisResult,
    ScalePreset,
    SizeMetrics,
)
from ..plotting import draw_annotated_image, draw_distribution, update_overlay_style
from ..presets import load_presets, save_presets
from .batch_worker import BatchWorker, SingleImageWorker
from .canvas import InteractiveImageCanvas, PlotCanvas

STYLESHEET = """
QMainWindow {
    background-color: #f4f6f9;
}
QToolBar {
    background-color: #ffffff;
    border-bottom: 1px solid #d9e0e8;
    spacing: 6px;
    padding: 4px 8px;
}
QGroupBox {
    font-weight: bold;
    color: #1f2d3d;
    border: 1px solid #d5dce4;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 8px;
    background-color: #ffffff;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QPushButton {
    background-color: #ffffff;
    border: 1px solid #c3cdd9;
    border-radius: 5px;
    padding: 5px 10px;
    color: #1f2d3d;
}
QPushButton:hover {
    background-color: #eef3f8;
    border-color: #8ea4bc;
}
QPushButton:checked {
    background-color: #1976d2;
    color: #ffffff;
    border-color: #1565c0;
}
QPushButton#primaryBtn {
    background-color: #1976d2;
    color: #ffffff;
    border: 1px solid #1565c0;
    font-weight: bold;
}
QPushButton#primaryBtn:hover {
    background-color: #1565c0;
}
QPushButton#exportBtn {
    background-color: #2e7d32;
    color: #ffffff;
    border: 1px solid #1b5e20;
    font-weight: bold;
}
QPushButton#exportBtn:hover {
    background-color: #1b5e20;
}
QLabel#warningBanner {
    background-color: #fff3e0;
    border: 1px solid #ffb74d;
    border-radius: 5px;
    color: #b25000;
    padding: 6px 10px;
    font-weight: bold;
}
QLabel#summaryBanner {
    background-color: #ffffff;
    border: 1px solid #d5dce4;
    border-radius: 5px;
    color: #1f2d3d;
    padding: 8px 12px;
    font-family: "Segoe UI", sans-serif;
}
QTabWidget::pane {
    border: 1px solid #d5dce4;
    background: #ffffff;
    border-radius: 4px;
}
QTableWidget {
    background-color: #ffffff;
    gridline-color: #e6ebf0;
    alternate-background-color: #f8fafc;
}
"""


def _fmt_val(val: float | None, decimals: int = 2, suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:.{decimals}f}{suffix}"


def _fmt_prev(
    curr: float | None, prev: float | None, decimals: int = 2, suffix: str = ""
) -> str:
    c_str = _fmt_val(curr, decimals, suffix)
    if prev is None or not math.isfinite(prev):
        return c_str
    return f"{c_str} (prev. {prev:.{decimals}f})"


class MainWindow(QMainWindow):
    """Desktop application for automated spherical particle size analysis in microscopy."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"PySphero v{__version__} — Spherical Particle Size Analysis")
        self.resize(1480, 900)
        self.setStyleSheet(STYLESHEET)

        # Application window icon (multi-size .ico on Windows, PNG fallback)
        ico_path = get_asset_path("pysphero.ico")
        png_path = get_asset_path("pysphero_logo.png")
        if ico_path.exists():
            self.setWindowIcon(QIcon(str(ico_path)))
        elif png_path.exists():
            self.setWindowIcon(QIcon(str(png_path)))

        # Circle overlay style (visual preview & PNG export)
        self._circle_color: str = "#39ff14"
        self._circle_border_color: str = "#ff9800"
        self._circle_manual_color: str = "#00e5ff"

        # Single-image state (cached in memory)
        self._image_path: Path | None = None
        self._image_rgb: np.ndarray | None = None
        self._roi_rgb: np.ndarray | None = None
        self._gray_preproc: np.ndarray | None = None
        self._metadata_scale: float | None = None
        self._metadata_info: str = ""
        self._sibling_images: list[Path] = []
        self._sibling_index: int = -1

        self._current_result: ImageAnalysisResult | None = None
        self._prev_metrics: SizeMetrics | None = None
        self._overlay_artists: dict[str, object] | None = None
        self._tables_dirty: bool = False

        # Background worker for non-blocking single-image analysis
        self._analysis_worker: SingleImageWorker | None = None
        self._analysis_req_id: int = 0
        self._pending_reanalysis: bool = False

        # Batch state
        self._batch_folder: Path | None = None
        self._batch_files: list[Path] = []
        self._batch_result: BatchAnalysisResult | None = None
        self._batch_worker: BatchWorker | None = None

        # Calibration presets (OM objectives, SEM/TEM magnifications)
        self._presets: list[ScalePreset] = load_presets()

        # Debounce timer for detection/preprocessing parameters
        self._recompute_timer = QTimer(self)
        self._recompute_timer.setSingleShot(True)
        self._recompute_timer.setInterval(260)
        self._recompute_timer.timeout.connect(self.run_analysis)

        # Short throttle (30 ms) for smooth slider updates on overlay opacity/linewidth
        self._style_timer = QTimer(self)
        self._style_timer.setSingleShot(True)
        self._style_timer.setInterval(30)
        self._style_timer.timeout.connect(self._apply_circle_style_fast)
        self._suppress_signals = False

        self._build_toolbar()
        self._build_ui()
        self.setStatusBar(QStatusBar(self))
        self.statusBar().showMessage("Ready — Open an image or folder to start.")

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_toolbar(self) -> None:
        tb = QToolBar("Main Actions", self)
        tb.setMovable(False)
        self.addToolBar(tb)

        act_open = QAction("Open Image…", self)
        act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(self.open_image_dialog)
        tb.addAction(act_open)

        self.act_prev_img = QAction("◀ Previous", self)
        self.act_prev_img.setEnabled(False)
        self.act_prev_img.triggered.connect(lambda: self._step_sibling(-1))
        tb.addAction(self.act_prev_img)

        self.act_next_img = QAction("Next ▶", self)
        self.act_next_img.setEnabled(False)
        self.act_next_img.triggered.connect(lambda: self._step_sibling(1))
        tb.addAction(self.act_next_img)

        tb.addSeparator()

        act_load_params = QAction("Load Parameters JSON…", self)
        act_load_params.triggered.connect(self.load_params_json_dialog)
        tb.addAction(act_load_params)

        act_save_params = QAction("Save Parameters JSON…", self)
        act_save_params.triggered.connect(self.save_params_json_dialog)
        tb.addAction(act_save_params)

        tb.addSeparator()

        self.chk_auto_run = QCheckBox("Auto-recompute")
        self.chk_auto_run.setChecked(True)
        self.chk_auto_run.setToolTip("Automatically re-run detection after changing a parameter.")
        tb.addWidget(self.chk_auto_run)

        self.btn_run = QPushButton("Analyze Now")
        self.btn_run.setObjectName("primaryBtn")
        self.btn_run.clicked.connect(self.run_analysis)
        tb.addWidget(self.btn_run)

        self.btn_export = QPushButton("Export Results (CSV + JSON + PNG)")
        self.btn_export.setObjectName("exportBtn")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self.export_single_dialog)
        tb.addWidget(self.btn_export)

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(8)

        main_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root_layout.addWidget(main_splitter)

        # Left panel: parameters
        left_panel = self._build_left_sidebar()
        main_splitter.addWidget(left_panel)

        # Right area: Visual / Metrics / Batch tabs
        self.main_tabs = QTabWidget(self)
        self.main_tabs.addTab(self._build_visual_tab(), "1. Visual Analysis")
        self.main_tabs.addTab(self._build_metrics_tab(), "2. Metrics & Particles")
        self.main_tabs.addTab(self._build_batch_tab(), "3. Batch Processing")
        self.main_tabs.currentChanged.connect(self._on_main_tab_changed)
        main_splitter.addWidget(self.main_tabs)

        main_splitter.setSizes([415, 1065])
        main_splitter.setStretchFactor(0, 0)
        main_splitter.setStretchFactor(1, 1)

    def _build_left_sidebar(self) -> QWidget:
        container = QWidget(self)
        container.setMinimumWidth(390)
        container.setMaximumWidth(500)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)

        self.lbl_current_file = QLabel("No image loaded")
        self.lbl_current_file.setWordWrap(True)
        self.lbl_current_file.setStyleSheet(
            "font-weight: bold; padding: 6px; background: #e8f0fe; border-radius: 4px; color: #1a237e;"
        )
        layout.addWidget(self.lbl_current_file)

        param_tabs = QTabWidget(self)
        param_tabs.addTab(self._wrap_scroll(self._build_scale_roi_panel()), "Scale")
        param_tabs.addTab(self._wrap_scroll(self._build_preproc_panel()), "Preproc.")
        param_tabs.addTab(self._wrap_scroll(self._build_detection_panel()), "Detection")
        param_tabs.addTab(self._wrap_scroll(self._build_metrology_panel()), "Stats")
        layout.addWidget(param_tabs, stretch=1)

        return container

    def _wrap_scroll(self, widget: QWidget) -> QScrollArea:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(widget)
        return scroll

    # --- Parameter Tab 1: Scale & ROI ---
    def _build_scale_roi_panel(self) -> QWidget:
        w = QWidget()
        vbox = QVBoxLayout(w)

        grp_scale = QGroupBox("Spatial Calibration (nm / pixel)")
        form = QFormLayout(grp_scale)

        self.cmb_presets = QComboBox()
        self._refresh_presets_combo()
        self.cmb_presets.currentIndexChanged.connect(self._on_preset_selected)
        form.addRow("Calibration preset:", self.cmb_presets)

        preset_btns = QHBoxLayout()
        btn_save_preset = QPushButton("+ Save Preset")
        btn_save_preset.clicked.connect(self._save_current_as_preset)
        btn_del_preset = QPushButton("Delete")
        btn_del_preset.clicked.connect(self._delete_selected_preset)
        preset_btns.addWidget(btn_save_preset)
        preset_btns.addWidget(btn_del_preset)
        form.addRow(preset_btns)

        self.spn_scale = QDoubleSpinBox()
        self.spn_scale.setRange(0.001, 100000.0)
        self.spn_scale.setDecimals(3)
        self.spn_scale.setSingleStep(1.0)
        self.spn_scale.setValue(694.17)
        self.spn_scale.setSuffix(" nm/px")
        self.spn_scale.valueChanged.connect(self._schedule_recompute)
        form.addRow("Active scale:", self.spn_scale)

        self.lbl_meta_scale = QLabel("Metadata: not detected")
        self.lbl_meta_scale.setWordWrap(True)
        self.lbl_meta_scale.setStyleSheet("color: #546e7a; font-size: 11px;")
        form.addRow(self.lbl_meta_scale)

        scale_actions = QHBoxLayout()
        self.btn_apply_meta = QPushButton("Apply Metadata")
        self.btn_apply_meta.setEnabled(False)
        self.btn_apply_meta.clicked.connect(self._apply_metadata_scale)
        btn_calib_2click = QPushButton("Calibrate (2 clicks)")
        btn_calib_2click.setToolTip("Click both ends of the scale bar directly on the image.")
        btn_calib_2click.clicked.connect(lambda: self._set_canvas_mode("calibrate"))
        scale_actions.addWidget(self.btn_apply_meta)
        scale_actions.addWidget(btn_calib_2click)
        form.addRow(scale_actions)

        vbox.addWidget(grp_scale)

        grp_roi = QGroupBox("ROI Cropping (pixels removed from edges)")
        form_roi = QFormLayout(grp_roi)

        self.spn_crop_top = self._make_int_spin(0, 10000, 0, " px")
        self.spn_crop_bottom = self._make_int_spin(0, 10000, 0, " px")
        self.spn_crop_left = self._make_int_spin(0, 10000, 0, " px")
        self.spn_crop_right = self._make_int_spin(0, 10000, 0, " px")
        self.spn_crop_bottom.setToolTip(
            "Useful for cropping out SEM/TEM data bars or microscope scale banners at the bottom."
        )

        form_roi.addRow("Crop top:", self.spn_crop_top)
        form_roi.addRow("Crop bottom:", self.spn_crop_bottom)
        form_roi.addRow("Crop left:", self.spn_crop_left)
        form_roi.addRow("Crop right:", self.spn_crop_right)

        btn_reset_roi = QPushButton("Reset ROI (Full Image)")
        btn_reset_roi.clicked.connect(self._reset_roi)
        form_roi.addRow(btn_reset_roi)

        vbox.addWidget(grp_roi)
        vbox.addStretch(1)
        return w

    # --- Parameter Tab 2: Preprocessing ---
    def _build_preproc_panel(self) -> QWidget:
        w = QWidget()
        vbox = QVBoxLayout(w)

        top_row = QHBoxLayout()
        self.chk_show_preproc = QCheckBox("Show preprocessed image (grayscale)")
        self.chk_show_preproc.setToolTip(
            "Inspect the exact preprocessed grayscale image passed to the detector."
        )
        self.chk_show_preproc.stateChanged.connect(self._redraw_image_only)
        top_row.addWidget(self.chk_show_preproc)
        top_row.addStretch(1)
        vbox.addLayout(top_row)

        # Group 1: Channel & Background
        grp_bg = QGroupBox("Channel & Background Correction")
        fb = QFormLayout(grp_bg)

        self.cmb_channel = QComboBox()
        self.cmb_channel.addItem("Grayscale (luminance)", "gray")
        self.cmb_channel.addItem("Red channel (R)", "red")
        self.cmb_channel.addItem("Green channel (G)", "green")
        self.cmb_channel.addItem("Blue channel (B)", "blue")
        self.cmb_channel.addItem("HSV Saturation (S)", "hsv_s")
        self.cmb_channel.addItem("HSV Value (V)", "hsv_v")
        self.cmb_channel.setToolTip(
            "Extract a specific color channel (useful for color OM, fluorescence, or macro images)."
        )
        self.cmb_channel.currentIndexChanged.connect(self._schedule_recompute)
        fb.addRow("Color channel:", self.cmb_channel)

        self.chk_invert = QCheckBox("Invert intensity (255 - I)")
        self.chk_invert.stateChanged.connect(self._schedule_recompute)
        fb.addRow(self.chk_invert)

        self.cmb_bg = QComboBox()
        self.cmb_bg.addItem("None", "none")
        self.cmb_bg.addItem("Gaussian flat-field division (uneven shading)", "divide_gaussian")
        self.cmb_bg.addItem("Rolling ball (bright background — OM/TEM)", "rolling_ball_bright")
        self.cmb_bg.addItem("Rolling ball (dark background — SEM/darkfield)", "rolling_ball_dark")
        self.cmb_bg.addItem("White top-hat (bright particles)", "tophat")
        self.cmb_bg.addItem("Black-hat (dark particles)", "blackhat")
        self.cmb_bg.currentIndexChanged.connect(self._schedule_recompute)
        fb.addRow("Background:", self.cmb_bg)

        self.spn_bg_radius = self._make_int_spin(5, 301, 51, " px", step=2)
        self.spn_bg_radius.setToolTip("Set larger than your largest sphere diameter (2x-3x max diameter).")
        fb.addRow("Background radius:", self.spn_bg_radius)
        vbox.addWidget(grp_bg)

        # Group 2: Contrast & Gamma
        grp_con = QGroupBox("Contrast Stretch, Gamma & CLAHE")
        fc = QFormLayout(grp_con)

        self.chk_stretch = QCheckBox("Percentile contrast stretching")
        self.chk_stretch.setToolTip(
            "Linearly stretches intensities between low and high percentiles (great for low-contrast or 16-bit images)."
        )
        self.chk_stretch.stateChanged.connect(self._schedule_recompute)
        fc.addRow(self.chk_stretch)

        self.spn_stretch_lo = QDoubleSpinBox()
        self.spn_stretch_lo.setRange(0.0, 49.0)
        self.spn_stretch_lo.setDecimals(1)
        self.spn_stretch_lo.setSingleStep(0.5)
        self.spn_stretch_lo.setValue(1.0)
        self.spn_stretch_lo.setSuffix(" %")
        self.spn_stretch_lo.valueChanged.connect(self._schedule_recompute)
        fc.addRow("Low percentile:", self.spn_stretch_lo)

        self.spn_stretch_hi = QDoubleSpinBox()
        self.spn_stretch_hi.setRange(50.0, 100.0)
        self.spn_stretch_hi.setDecimals(1)
        self.spn_stretch_hi.setSingleStep(0.5)
        self.spn_stretch_hi.setValue(99.0)
        self.spn_stretch_hi.setSuffix(" %")
        self.spn_stretch_hi.valueChanged.connect(self._schedule_recompute)
        fc.addRow("High percentile:", self.spn_stretch_hi)

        self.spn_gamma = QDoubleSpinBox()
        self.spn_gamma.setRange(0.10, 5.00)
        self.spn_gamma.setDecimals(2)
        self.spn_gamma.setSingleStep(0.10)
        self.spn_gamma.setValue(1.00)
        self.spn_gamma.setToolTip("Gamma correction (< 1 brightens midtones, > 1 darkens midtones, 1.0 = off).")
        self.spn_gamma.valueChanged.connect(self._schedule_recompute)
        fc.addRow("Gamma (γ):", self.spn_gamma)

        self.chk_clahe = QCheckBox("Enable CLAHE (local adaptive contrast)")
        self.chk_clahe.stateChanged.connect(self._schedule_recompute)
        fc.addRow(self.chk_clahe)

        self.spn_clahe_clip = QDoubleSpinBox()
        self.spn_clahe_clip.setRange(0.2, 20.0)
        self.spn_clahe_clip.setSingleStep(0.5)
        self.spn_clahe_clip.setValue(2.0)
        self.spn_clahe_clip.valueChanged.connect(self._schedule_recompute)
        fc.addRow("CLAHE clip limit:", self.spn_clahe_clip)

        self.spn_clahe_tile = self._make_int_spin(2, 32, 8)
        fc.addRow("CLAHE tile grid:", self.spn_clahe_tile)
        vbox.addWidget(grp_con)

        # Group 3: Denoising & Edge Sharpening
        grp_den = QGroupBox("Denoising & Edge Sharpening")
        fd = QFormLayout(grp_den)

        self.cmb_blur = QComboBox()
        self.cmb_blur.addItem("Median (recommended)", "median")
        self.cmb_blur.addItem("Gaussian", "gaussian")
        self.cmb_blur.addItem("Bilateral (edge-preserving, SEM/TEM)", "bilateral")
        self.cmb_blur.addItem("None (tiny particles)", "none")
        self.cmb_blur.currentIndexChanged.connect(self._schedule_recompute)
        fd.addRow("Denoising filter:", self.cmb_blur)

        self.spn_blur_k = self._make_int_spin(3, 31, 5, " px", step=2)
        fd.addRow("Kernel size:", self.spn_blur_k)

        self.spn_bilat_color = QDoubleSpinBox()
        self.spn_bilat_color.setRange(1.0, 200.0)
        self.spn_bilat_color.setDecimals(1)
        self.spn_bilat_color.setSingleStep(5.0)
        self.spn_bilat_color.setValue(35.0)
        self.spn_bilat_color.setToolTip("Bilateral intensity sigma (larger = stronger flat-region smoothing).")
        self.spn_bilat_color.valueChanged.connect(self._schedule_recompute)
        fd.addRow("Bilateral σ color:", self.spn_bilat_color)

        self.spn_bilat_space = QDoubleSpinBox()
        self.spn_bilat_space.setRange(1.0, 50.0)
        self.spn_bilat_space.setDecimals(1)
        self.spn_bilat_space.setSingleStep(1.0)
        self.spn_bilat_space.setValue(5.0)
        self.spn_bilat_space.setToolTip("Bilateral spatial sigma in pixels.")
        self.spn_bilat_space.valueChanged.connect(self._schedule_recompute)
        fd.addRow("Bilateral σ space:", self.spn_bilat_space)

        self.chk_unsharp = QCheckBox("Enable Unsharp Mask (sharpen edges)")
        self.chk_unsharp.setToolTip("Boosts edge sharpness for slightly out-of-focus spheres.")
        self.chk_unsharp.stateChanged.connect(self._schedule_recompute)
        fd.addRow(self.chk_unsharp)

        self.spn_unsharp_r = QDoubleSpinBox()
        self.spn_unsharp_r.setRange(0.3, 15.0)
        self.spn_unsharp_r.setDecimals(1)
        self.spn_unsharp_r.setSingleStep(0.5)
        self.spn_unsharp_r.setValue(2.0)
        self.spn_unsharp_r.setSuffix(" px")
        self.spn_unsharp_r.valueChanged.connect(self._schedule_recompute)
        fd.addRow("Unsharp radius (σ):", self.spn_unsharp_r)

        self.spn_unsharp_amt = QDoubleSpinBox()
        self.spn_unsharp_amt.setRange(0.1, 5.0)
        self.spn_unsharp_amt.setDecimals(2)
        self.spn_unsharp_amt.setSingleStep(0.2)
        self.spn_unsharp_amt.setValue(1.0)
        self.spn_unsharp_amt.valueChanged.connect(self._schedule_recompute)
        fd.addRow("Unsharp amount:", self.spn_unsharp_amt)
        vbox.addWidget(grp_den)

        btn_reset_pre = QPushButton("Reset Preprocessing Defaults")
        btn_reset_pre.clicked.connect(self._reset_preprocessing)
        vbox.addWidget(btn_reset_pre)
        vbox.addStretch(1)
        return w

    # --- Parameter Tab 3: Detection & Post-filtering ---
    def _build_detection_panel(self) -> QWidget:
        w = QWidget()
        vbox = QVBoxLayout(w)

        grp_engine = QGroupBox("Detection Engine & Size Bounds")
        form_e = QFormLayout(grp_engine)

        self.cmb_detector = QComboBox()
        self.cmb_detector.addItem("Circular Hough ALT (sub-pixel)", "hough")
        self.cmb_detector.addItem("Watershed (Otsu/Adaptive + Circularity)", "watershed")
        self.cmb_detector.currentIndexChanged.connect(self._on_detector_changed)
        form_e.addRow("Algorithm:", self.cmb_detector)

        self.spn_min_r = self._make_int_spin(1, 500, 3, " px")
        self.spn_max_r = self._make_int_spin(0, 1000, 70, " px")
        self.spn_max_r.setToolTip("0 = no upper radius limit.")
        form_e.addRow("Min radius:", self.spn_min_r)
        form_e.addRow("Max radius:", self.spn_max_r)
        vbox.addWidget(grp_engine)

        # Engine-specific stack: Hough vs Watershed
        self.detector_stack = QStackedWidget()

        # Page 0: Hough ALT
        grp_hough = QGroupBox("Hough ALT Parameters")
        fh = QFormLayout(grp_hough)

        self.spn_min_dist = QDoubleSpinBox()
        self.spn_min_dist.setRange(1.0, 1000.0)
        self.spn_min_dist.setDecimals(1)
        self.spn_min_dist.setValue(14.0)
        self.spn_min_dist.setSuffix(" px")
        self.spn_min_dist.setToolTip(
            "Direct minimum distance (in pixels) between centers of detected circles."
        )
        self.spn_min_dist.valueChanged.connect(self._schedule_recompute)
        fh.addRow("minDist:", self.spn_min_dist)

        self.spn_param1 = QDoubleSpinBox()
        self.spn_param1.setRange(10.0, 1000.0)
        self.spn_param1.setSingleStep(10.0)
        self.spn_param1.setValue(300.0)
        self.spn_param1.setToolTip("Upper threshold passed to the Canny edge detector.")
        self.spn_param1.valueChanged.connect(self._schedule_recompute)
        fh.addRow("param1 (Canny):", self.spn_param1)

        self.spn_param2 = QDoubleSpinBox()
        self.spn_param2.setRange(0.10, 0.99)
        self.spn_param2.setDecimals(2)
        self.spn_param2.setSingleStep(0.05)
        self.spn_param2.setValue(0.85)
        self.spn_param2.setToolTip(
            "Circle perfection measure (closer to 1 = stricter; try 0.75-0.85 for smaller spheres)."
        )
        self.spn_param2.valueChanged.connect(self._schedule_recompute)
        fh.addRow("param2 (perfection):", self.spn_param2)

        self.spn_dp = QDoubleSpinBox()
        self.spn_dp.setRange(1.0, 4.0)
        self.spn_dp.setDecimals(2)
        self.spn_dp.setSingleStep(0.25)
        self.spn_dp.setValue(1.5)
        self.spn_dp.valueChanged.connect(self._schedule_recompute)
        fh.addRow("dp (accumulator):", self.spn_dp)

        self.detector_stack.addWidget(grp_hough)

        # Page 1: Watershed
        grp_ws = QGroupBox("Watershed Parameters")
        fw = QFormLayout(grp_ws)

        self.cmb_ws_thresh = QComboBox()
        self.cmb_ws_thresh.addItem("Automatic Otsu", "otsu")
        self.cmb_ws_thresh.addItem("Adaptive Gaussian", "adaptive")
        self.cmb_ws_thresh.addItem("Manual threshold", "manual")
        self.cmb_ws_thresh.currentIndexChanged.connect(self._schedule_recompute)
        fw.addRow("Thresholding:", self.cmb_ws_thresh)

        self.chk_ws_dark = QCheckBox("Dark objects on bright background")
        self.chk_ws_dark.setChecked(True)
        self.chk_ws_dark.stateChanged.connect(self._schedule_recompute)
        fw.addRow(self.chk_ws_dark)

        self.spn_ws_manual = self._make_int_spin(0, 255, 128)
        fw.addRow("Manual threshold (0-255):", self.spn_ws_manual)

        self.spn_ws_block = self._make_int_spin(3, 251, 51, " px", step=2)
        fw.addRow("Adaptive block size:", self.spn_ws_block)

        self.spn_ws_c = QDoubleSpinBox()
        self.spn_ws_c.setRange(-50.0, 50.0)
        self.spn_ws_c.setValue(5.0)
        self.spn_ws_c.valueChanged.connect(self._schedule_recompute)
        fw.addRow("Adaptive offset C:", self.spn_ws_c)

        self.spn_ws_mindist = self._make_int_spin(1, 200, 10, " px")
        fw.addRow("Min peak distance:", self.spn_ws_mindist)

        self.spn_ws_open = self._make_int_spin(0, 15, 1, " px")
        fw.addRow("Morphological opening:", self.spn_ws_open)

        self.spn_ws_circ = QDoubleSpinBox()
        self.spn_ws_circ.setRange(0.10, 1.00)
        self.spn_ws_circ.setDecimals(2)
        self.spn_ws_circ.setSingleStep(0.05)
        self.spn_ws_circ.setValue(0.65)
        self.spn_ws_circ.setToolTip("4π·Area / Perimeter² (1.0 = perfect disk).")
        self.spn_ws_circ.valueChanged.connect(self._schedule_recompute)
        fw.addRow("Min circularity:", self.spn_ws_circ)

        self.spn_ws_ecc = QDoubleSpinBox()
        self.spn_ws_ecc.setRange(0.10, 1.00)
        self.spn_ws_ecc.setDecimals(2)
        self.spn_ws_ecc.setSingleStep(0.05)
        self.spn_ws_ecc.setValue(0.75)
        self.spn_ws_ecc.setToolTip("Max eccentricity (0 = perfect circle, close to 1 = elongated).")
        self.spn_ws_ecc.valueChanged.connect(self._schedule_recompute)
        fw.addRow("Max eccentricity:", self.spn_ws_ecc)

        self.detector_stack.addWidget(grp_ws)
        vbox.addWidget(self.detector_stack)

        # Shared post-filtering
        grp_post = QGroupBox("Post-Filtering & Artifact Rejection")
        fp = QFormLayout(grp_post)

        self.chk_exclude_border = QCheckBox("Exclude spheres touching image borders")
        self.chk_exclude_border.setChecked(True)
        self.chk_exclude_border.stateChanged.connect(self._schedule_recompute)
        fp.addRow(self.chk_exclude_border)

        self.spn_border_margin = self._make_int_spin(0, 100, 2, " px")
        fp.addRow("Border margin:", self.spn_border_margin)

        self.spn_min_contrast = QDoubleSpinBox()
        self.spn_min_contrast.setRange(0.0, 200.0)
        self.spn_min_contrast.setSingleStep(2.0)
        self.spn_min_contrast.setValue(0.0)
        self.spn_min_contrast.setToolTip(
            "Minimum intensity difference |inner disk - outer ring|. 0 = disabled."
        )
        self.spn_min_contrast.valueChanged.connect(self._schedule_recompute)
        fp.addRow("Min local contrast:", self.spn_min_contrast)

        self.spn_nms = QDoubleSpinBox()
        self.spn_nms.setRange(0.05, 1.00)
        self.spn_nms.setDecimals(2)
        self.spn_nms.setSingleStep(0.05)
        self.spn_nms.setValue(0.35)
        self.spn_nms.setToolTip(
            "Maximum allowed circle overlap ratio (removes concentric duplicates). 1.0 = disabled."
        )
        self.spn_nms.valueChanged.connect(self._schedule_recompute)
        fp.addRow("Max overlap (NMS):", self.spn_nms)

        vbox.addWidget(grp_post)
        vbox.addStretch(1)
        return w

    # --- Parameter Tab 4: Metrology ---
    def _build_metrology_panel(self) -> QWidget:
        w = QWidget()
        vbox = QVBoxLayout(w)

        grp_met = QGroupBox("Distribution & Kernel Density Estimation (KDE)")
        fm = QFormLayout(grp_met)

        self.cmb_dist_mode = QComboBox()
        self.cmb_dist_mode.addItem("Number + Volume (overlaid)", "both")
        self.cmb_dist_mode.addItem("Number only (Dn)", "number")
        self.cmb_dist_mode.addItem("Volume only (Dv, d³-weighted)", "volume")
        self.cmb_dist_mode.currentIndexChanged.connect(self._redraw_distribution_only)
        fm.addRow("Weighting:", self.cmb_dist_mode)

        self.cmb_bins = QComboBox()
        self.cmb_bins.addItem("Bayesian Blocks (adaptive)", "blocks")
        self.cmb_bins.addItem("Freedman-Diaconis", "fd")
        self.cmb_bins.addItem("Scott", "scott")
        self.cmb_bins.addItem("Auto (NumPy)", "auto")
        self.cmb_bins.addItem("Sturges", "sturges")
        self.cmb_bins.currentIndexChanged.connect(self._redraw_distribution_only)
        fm.addRow("Histogram bins:", self.cmb_bins)

        self.cmb_bw = QComboBox()
        self.cmb_bw.addItem("Silverman (unimodal)", "silverman")
        self.cmb_bw.addItem("ISJ — Improved Sheather-Jones (multimodal)", "ISJ")
        self.cmb_bw.currentIndexChanged.connect(self._redraw_distribution_only)
        fm.addRow("KDE bandwidth:", self.cmb_bw)

        self.cmb_kde_bound = QComboBox()
        self.cmb_kde_bound.addItem("Log-space (strict d > 0, recommended)", "log")
        self.cmb_kde_bound.addItem("Zero reflection (d ≥ 0)", "reflect")
        self.cmb_kde_bound.addItem("Standard (unbounded)", "none")
        self.cmb_kde_bound.currentIndexChanged.connect(self._redraw_distribution_only)
        fm.addRow("KDE boundary (d > 0):", self.cmb_kde_bound)

        self.spn_min_sample = QSpinBox()
        self.spn_min_sample.setRange(10, 5000)
        self.spn_min_sample.setValue(200)
        self.spn_min_sample.setSuffix(" obj.")
        self.spn_min_sample.setToolTip(
            "Display a statistical warning when particle count N falls below this threshold."
        )
        self.spn_min_sample.valueChanged.connect(self._redraw_distribution_only)
        fm.addRow("Min sample warning N:", self.spn_min_sample)

        vbox.addWidget(grp_met)
        vbox.addStretch(1)
        return w

    # --- Main Tab 1: Visual Analysis ---
    def _build_visual_tab(self) -> QWidget:
        w = QWidget()
        vbox = QVBoxLayout(w)
        vbox.setContentsMargins(6, 6, 6, 6)
        vbox.setSpacing(6)

        # Interactive image editing toolbar
        edit_bar = QHBoxLayout()
        self.btn_mode_view = QPushButton("Navigate (Zoom/Pan)")
        self.btn_mode_calib = QPushButton("Calibrate Scale (2 clicks)")
        self.btn_mode_del = QPushButton("Delete Particle (click)")
        self.btn_mode_add = QPushButton("Add Sphere (click+drag)")

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        for btn, mode in [
            (self.btn_mode_view, "view"),
            (self.btn_mode_calib, "calibrate"),
            (self.btn_mode_del, "delete"),
            (self.btn_mode_add, "add"),
        ]:
            btn.setCheckable(True)
            self.mode_group.addButton(btn)
            btn.clicked.connect(lambda _checked=False, m=mode: self._set_canvas_mode(m))
            edit_bar.addWidget(btn)
        self.btn_mode_view.setChecked(True)

        self.btn_reset_edits = QPushButton("Reset Edits")
        self.btn_reset_edits.clicked.connect(self.run_analysis)
        edit_bar.addWidget(self.btn_reset_edits)
        edit_bar.addStretch(1)

        self.lbl_mode_hint = QLabel("Navigate mode: use the Matplotlib toolbar to zoom or pan.")
        self.lbl_mode_hint.setStyleSheet("color: #455a64; font-style: italic;")
        edit_bar.addWidget(self.lbl_mode_hint)
        vbox.addLayout(edit_bar)

        # Circle overlay style toolbar (color, opacity, linewidth, centers)
        style_bar = QHBoxLayout()
        style_bar.setSpacing(8)
        lbl_style = QLabel("Circle style:")
        lbl_style.setStyleSheet("font-weight: bold; color: #37474f;")
        style_bar.addWidget(lbl_style)

        self.btn_color_valid = QPushButton("Valid")
        self.btn_color_valid.setToolTip("Outline color for valid detected spheres.")
        self.btn_color_valid.clicked.connect(lambda: self._pick_circle_color("valid"))
        style_bar.addWidget(self.btn_color_valid)

        self.btn_color_border = QPushButton("Border")
        self.btn_color_border.setToolTip("Dashed outline color for border-excluded spheres.")
        self.btn_color_border.clicked.connect(lambda: self._pick_circle_color("border"))
        style_bar.addWidget(self.btn_color_border)

        self.btn_color_manual = QPushButton("Manual")
        self.btn_color_manual.setToolTip("Outline color for manually added spheres.")
        self.btn_color_manual.clicked.connect(lambda: self._pick_circle_color("manual"))
        style_bar.addWidget(self.btn_color_manual)

        self._refresh_color_buttons()

        style_bar.addWidget(QLabel("Opacity:"))
        self.sld_circle_alpha = QSlider(Qt.Orientation.Horizontal)
        self.sld_circle_alpha.setRange(5, 100)
        self.sld_circle_alpha.setValue(88)
        self.sld_circle_alpha.setFixedWidth(95)
        self.sld_circle_alpha.setToolTip("Circle stroke opacity (5% to 100%).")
        self.sld_circle_alpha.valueChanged.connect(self._on_alpha_slider_changed)
        style_bar.addWidget(self.sld_circle_alpha)

        self.spn_circle_alpha = QDoubleSpinBox()
        self.spn_circle_alpha.setRange(0.05, 1.00)
        self.spn_circle_alpha.setDecimals(2)
        self.spn_circle_alpha.setSingleStep(0.05)
        self.spn_circle_alpha.setValue(0.88)
        self.spn_circle_alpha.setFixedWidth(68)
        self.spn_circle_alpha.valueChanged.connect(self._on_alpha_spin_changed)
        style_bar.addWidget(self.spn_circle_alpha)

        style_bar.addWidget(QLabel("Linewidth:"))
        self.spn_circle_lw = QDoubleSpinBox()
        self.spn_circle_lw.setRange(0.3, 8.0)
        self.spn_circle_lw.setDecimals(1)
        self.spn_circle_lw.setSingleStep(0.2)
        self.spn_circle_lw.setValue(1.5)
        self.spn_circle_lw.setSuffix(" pt")
        self.spn_circle_lw.setFixedWidth(78)
        self.spn_circle_lw.setToolTip("Circle outline thickness in points.")
        self.spn_circle_lw.valueChanged.connect(self._schedule_style_update)
        style_bar.addWidget(self.spn_circle_lw)

        self.chk_show_centers = QCheckBox("Centers (+)")
        self.chk_show_centers.setChecked(True)
        self.chk_show_centers.setToolTip("Show or hide center crosshairs on each sphere.")
        self.chk_show_centers.stateChanged.connect(self._apply_circle_style_fast)
        style_bar.addWidget(self.chk_show_centers)

        btn_reset_style = QPushButton("Default Style")
        btn_reset_style.clicked.connect(self._reset_circle_style)
        style_bar.addWidget(btn_reset_style)
        style_bar.addStretch(1)
        vbox.addLayout(style_bar)

        # Warning banner (low N or analysis warnings)
        self.lbl_warning = QLabel("")
        self.lbl_warning.setObjectName("warningBanner")
        self.lbl_warning.setWordWrap(True)
        self.lbl_warning.setVisible(False)
        vbox.addWidget(self.lbl_warning)

        # Splitter: Annotated Image | Size Distribution
        vis_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.image_canvas = InteractiveImageCanvas(self)
        self.image_canvas.calibration_point_added.connect(self._on_calib_points_changed)
        self.image_canvas.calibration_completed.connect(self._on_calibration_completed)
        self.image_canvas.delete_particle_requested.connect(self._on_delete_particle)
        self.image_canvas.add_particle_requested.connect(self._on_add_particle)

        self.dist_canvas = PlotCanvas(self)

        vis_splitter.addWidget(self.image_canvas)
        vis_splitter.addWidget(self.dist_canvas)
        vis_splitter.setSizes([560, 500])
        vbox.addWidget(vis_splitter, stretch=1)

        # Compact live summary banner (with prev. comparison)
        self.lbl_summary = QLabel("Open an image (Ctrl+O) to start the analysis.")
        self.lbl_summary.setObjectName("summaryBanner")
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        vbox.addWidget(self.lbl_summary)

        return w

    # --- Main Tab 2: Metrics & Particles ---
    def _build_metrics_tab(self) -> QWidget:
        w = QWidget()
        vbox = QVBoxLayout(w)
        vbox.setContentsMargins(8, 8, 8, 8)

        splitter = QSplitter(Qt.Orientation.Vertical)

        # Comparative metrics table
        self.tbl_metrics = QTableWidget(0, 4)
        self.tbl_metrics.setHorizontalHeaderLabels(
            ["Metric", "Current Value", "Previous Value", "Description"]
        )
        self.tbl_metrics.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_metrics.setAlternatingRowColors(True)
        self.tbl_metrics.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        splitter.addWidget(self.tbl_metrics)

        # Raw particles table
        self.tbl_particles = QTableWidget(0, 10)
        self.tbl_particles.setHorizontalHeaderLabels(
            [
                "ID",
                "X (px)",
                "Y (px)",
                "Radius (px)",
                "Diameter (µm)",
                "Circularity",
                "Eccentricity",
                "Contrast",
                "Border Excl.",
                "Source",
            ]
        )
        self.tbl_particles.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_particles.setAlternatingRowColors(True)
        self.tbl_particles.setSortingEnabled(True)
        self.tbl_particles.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        splitter.addWidget(self.tbl_particles)

        splitter.setSizes([320, 460])
        vbox.addWidget(splitter)
        return w

    # --- Main Tab 3: Batch Processing ---
    def _build_batch_tab(self) -> QWidget:
        w = QWidget()
        vbox = QVBoxLayout(w)
        vbox.setContentsMargins(8, 8, 8, 8)
        vbox.setSpacing(8)

        top_bar = QHBoxLayout()
        btn_choose_dir = QPushButton("Select Image Folder…")
        btn_choose_dir.clicked.connect(self.choose_batch_folder)
        top_bar.addWidget(btn_choose_dir)

        self.chk_batch_recursive = QCheckBox("Include subfolders")
        self.chk_batch_recursive.stateChanged.connect(self._refresh_batch_file_list)
        top_bar.addWidget(self.chk_batch_recursive)

        self.lbl_batch_folder = QLabel("No folder selected")
        self.lbl_batch_folder.setStyleSheet("color: #37474f; font-weight: bold;")
        top_bar.addWidget(self.lbl_batch_folder, stretch=1)

        self.btn_run_batch = QPushButton("Run Batch (Current Parameters)")
        self.btn_run_batch.setObjectName("primaryBtn")
        self.btn_run_batch.setEnabled(False)
        self.btn_run_batch.clicked.connect(self.start_batch_analysis)
        top_bar.addWidget(self.btn_run_batch)

        self.btn_cancel_batch = QPushButton("Cancel")
        self.btn_cancel_batch.setEnabled(False)
        self.btn_cancel_batch.clicked.connect(self.cancel_batch_analysis)
        top_bar.addWidget(self.btn_cancel_batch)

        self.btn_export_batch = QPushButton("Export Batch…")
        self.btn_export_batch.setObjectName("exportBtn")
        self.btn_export_batch.setEnabled(False)
        self.btn_export_batch.clicked.connect(self.export_batch_dialog)
        top_bar.addWidget(self.btn_export_batch)
        vbox.addLayout(top_bar)

        self.progress_batch = QProgressBar()
        self.progress_batch.setVisible(False)
        vbox.addWidget(self.progress_batch)

        batch_splitter = QSplitter(Qt.Orientation.Horizontal)

        # Per-image summary table
        left_box = QWidget()
        lv = QVBoxLayout(left_box)
        lv.setContentsMargins(0, 0, 0, 0)
        lbl_hint = QLabel("Double-click any row to inspect that image in the Visual Analysis tab:")
        lbl_hint.setStyleSheet("color: #546e7a; font-size: 11px;")
        lv.addWidget(lbl_hint)

        self.tbl_batch = QTableWidget(0, 10)
        self.tbl_batch.setHorizontalHeaderLabels(
            [
                "Image",
                "N",
                "Border",
                "d_mean (µm)",
                "σ (µm)",
                "Dn50 (µm)",
                "Dv50 (µm)",
                "D[3,2]",
                "D[4,3]",
                "Status",
            ]
        )
        self.tbl_batch.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_batch.setAlternatingRowColors(True)
        self.tbl_batch.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_batch.cellDoubleClicked.connect(self._on_batch_row_double_clicked)
        lv.addWidget(self.tbl_batch)

        batch_splitter.addWidget(left_box)

        # Global aggregated batch distribution
        self.batch_dist_canvas = PlotCanvas(self)
        batch_splitter.addWidget(self.batch_dist_canvas)
        batch_splitter.setSizes([520, 520])
        vbox.addWidget(batch_splitter, stretch=1)

        self.lbl_batch_summary = QLabel("Select a folder and run batch processing.")
        self.lbl_batch_summary.setObjectName("summaryBanner")
        self.lbl_batch_summary.setWordWrap(True)
        vbox.addWidget(self.lbl_batch_summary)

        return w

    def _make_int_spin(
        self, lo: int, hi: int, val: int, suffix: str = "", step: int = 1
    ) -> QSpinBox:
        sp = QSpinBox()
        sp.setRange(lo, hi)
        sp.setSingleStep(step)
        sp.setValue(val)
        if suffix:
            sp.setSuffix(suffix)
        sp.valueChanged.connect(self._schedule_recompute)
        return sp

    # ------------------------------------------------------------------
    # Parameter Serialization <-> Widgets
    # ------------------------------------------------------------------

    def collect_params(self) -> DetectionParams:
        return DetectionParams(
            scale_nm_per_px=float(self.spn_scale.value()),
            crop_top=int(self.spn_crop_top.value()),
            crop_bottom=int(self.spn_crop_bottom.value()),
            crop_left=int(self.spn_crop_left.value()),
            crop_right=int(self.spn_crop_right.value()),
            color_channel=str(self.cmb_channel.currentData()),
            invert_image=bool(self.chk_invert.isChecked()),
            background_correction=str(self.cmb_bg.currentData()),
            background_radius=int(self.spn_bg_radius.value()),
            use_contrast_stretch=bool(self.chk_stretch.isChecked()),
            stretch_low_pct=float(self.spn_stretch_lo.value()),
            stretch_high_pct=float(self.spn_stretch_hi.value()),
            gamma=float(self.spn_gamma.value()),
            use_clahe=bool(self.chk_clahe.isChecked()),
            clahe_clip_limit=float(self.spn_clahe_clip.value()),
            clahe_tile_size=int(self.spn_clahe_tile.value()),
            blur_method=str(self.cmb_blur.currentData()),
            blur_ksize=int(self.spn_blur_k.value()),
            bilateral_sigma_color=float(self.spn_bilat_color.value()),
            bilateral_sigma_space=float(self.spn_bilat_space.value()),
            use_unsharp_mask=bool(self.chk_unsharp.isChecked()),
            unsharp_radius=float(self.spn_unsharp_r.value()),
            unsharp_amount=float(self.spn_unsharp_amt.value()),
            detector=str(self.cmb_detector.currentData()),
            hough_dp=float(self.spn_dp.value()),
            hough_min_dist=float(self.spn_min_dist.value()),
            hough_param1=float(self.spn_param1.value()),
            hough_param2=float(self.spn_param2.value()),
            min_radius_px=int(self.spn_min_r.value()),
            max_radius_px=int(self.spn_max_r.value()),
            ws_threshold_method=str(self.cmb_ws_thresh.currentData()),
            ws_manual_threshold=int(self.spn_ws_manual.value()),
            ws_adaptive_block_size=int(self.spn_ws_block.value()),
            ws_adaptive_c=float(self.spn_ws_c.value()),
            ws_dark_objects=bool(self.chk_ws_dark.isChecked()),
            ws_min_distance=int(self.spn_ws_mindist.value()),
            ws_min_circularity=float(self.spn_ws_circ.value()),
            ws_max_eccentricity=float(self.spn_ws_ecc.value()),
            ws_morph_open_radius=int(self.spn_ws_open.value()),
            exclude_border=bool(self.chk_exclude_border.isChecked()),
            border_margin_px=int(self.spn_border_margin.value()),
            min_contrast=float(self.spn_min_contrast.value()),
            nms_max_overlap=float(self.spn_nms.value()),
            dist_mode=str(self.cmb_dist_mode.currentData()),
            hist_bins=str(self.cmb_bins.currentData()),
            kde_bandwidth=str(self.cmb_bw.currentData()),
            kde_boundary=str(self.cmb_kde_bound.currentData()),
            min_sample_warning=int(self.spn_min_sample.value()),
            circle_color=self._circle_color,
            circle_border_color=self._circle_border_color,
            circle_manual_color=self._circle_manual_color,
            circle_alpha=float(self.spn_circle_alpha.value()),
            circle_linewidth=float(self.spn_circle_lw.value()),
            show_centers=bool(self.chk_show_centers.isChecked()),
        )

    def apply_params(self, p: DetectionParams) -> None:
        self._suppress_signals = True
        try:
            self.spn_scale.setValue(p.scale_nm_per_px)
            self.spn_crop_top.setValue(p.crop_top)
            self.spn_crop_bottom.setValue(p.crop_bottom)
            self.spn_crop_left.setValue(p.crop_left)
            self.spn_crop_right.setValue(p.crop_right)
            self._set_combo_data(self.cmb_channel, p.color_channel)
            self.chk_invert.setChecked(p.invert_image)
            self._set_combo_data(self.cmb_bg, p.background_correction)
            self.spn_bg_radius.setValue(p.background_radius)
            self.chk_stretch.setChecked(p.use_contrast_stretch)
            self.spn_stretch_lo.setValue(p.stretch_low_pct)
            self.spn_stretch_hi.setValue(p.stretch_high_pct)
            self.spn_gamma.setValue(p.gamma)
            self.chk_clahe.setChecked(p.use_clahe)
            self.spn_clahe_clip.setValue(p.clahe_clip_limit)
            self.spn_clahe_tile.setValue(p.clahe_tile_size)
            self._set_combo_data(self.cmb_blur, p.blur_method)
            self.spn_blur_k.setValue(p.blur_ksize)
            self.spn_bilat_color.setValue(p.bilateral_sigma_color)
            self.spn_bilat_space.setValue(p.bilateral_sigma_space)
            self.chk_unsharp.setChecked(p.use_unsharp_mask)
            self.spn_unsharp_r.setValue(p.unsharp_radius)
            self.spn_unsharp_amt.setValue(p.unsharp_amount)
            self._set_combo_data(self.cmb_detector, p.detector)
            self.detector_stack.setCurrentIndex(1 if p.detector == "watershed" else 0)
            self.spn_dp.setValue(p.hough_dp)
            self.spn_min_dist.setValue(p.hough_min_dist)
            self.spn_param1.setValue(p.hough_param1)
            self.spn_param2.setValue(p.hough_param2)
            self.spn_min_r.setValue(p.min_radius_px)
            self.spn_max_r.setValue(p.max_radius_px)
            self._set_combo_data(self.cmb_ws_thresh, p.ws_threshold_method)
            self.spn_ws_manual.setValue(p.ws_manual_threshold)
            self.spn_ws_block.setValue(p.ws_adaptive_block_size)
            self.spn_ws_c.setValue(p.ws_adaptive_c)
            self.chk_ws_dark.setChecked(p.ws_dark_objects)
            self.spn_ws_mindist.setValue(p.ws_min_distance)
            self.spn_ws_circ.setValue(p.ws_min_circularity)
            self.spn_ws_ecc.setValue(p.ws_max_eccentricity)
            self.spn_ws_open.setValue(p.ws_morph_open_radius)
            self.chk_exclude_border.setChecked(p.exclude_border)
            self.spn_border_margin.setValue(p.border_margin_px)
            self.spn_min_contrast.setValue(p.min_contrast)
            self.spn_nms.setValue(p.nms_max_overlap)
            self._set_combo_data(self.cmb_dist_mode, p.dist_mode)
            self._set_combo_data(self.cmb_bins, p.hist_bins)
            self._set_combo_data(self.cmb_bw, p.kde_bandwidth)
            self._set_combo_data(self.cmb_kde_bound, p.kde_boundary)
            self.spn_min_sample.setValue(p.min_sample_warning)
            self._circle_color = str(p.circle_color)
            self._circle_border_color = str(p.circle_border_color)
            self._circle_manual_color = str(p.circle_manual_color)
            self._refresh_color_buttons()
            self.spn_circle_alpha.blockSignals(True)
            self.sld_circle_alpha.blockSignals(True)
            self.spn_circle_alpha.setValue(float(p.circle_alpha))
            self.sld_circle_alpha.setValue(int(round(float(p.circle_alpha) * 100)))
            self.spn_circle_alpha.blockSignals(False)
            self.sld_circle_alpha.blockSignals(False)
            self.spn_circle_lw.setValue(float(p.circle_linewidth))
            self.chk_show_centers.setChecked(bool(p.show_centers))
        finally:
            self._suppress_signals = False
        self.run_analysis()

    @staticmethod
    def _set_combo_data(combo: QComboBox, value: str) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    # ------------------------------------------------------------------
    # Objective Presets & Calibration
    # ------------------------------------------------------------------

    def _refresh_presets_combo(self) -> None:
        self.cmb_presets.blockSignals(True)
        self.cmb_presets.clear()
        self.cmb_presets.addItem("— Custom —", None)
        for preset in self._presets:
            self.cmb_presets.addItem(f"{preset.name} ({preset.nm_per_px:.2f} nm/px)", preset)
        self.cmb_presets.blockSignals(False)

    def _on_preset_selected(self, index: int) -> None:
        preset = self.cmb_presets.itemData(index)
        if isinstance(preset, ScalePreset):
            self.spn_scale.setValue(preset.nm_per_px)

    def _save_current_as_preset(self) -> None:
        name, ok = QInputDialog.getText(
            self,
            "Save Calibration Preset",
            "Preset name (e.g., OM 20x, SEM 1000x, TEM 50kx):",
        )
        if not ok or not name.strip():
            return
        nm = float(self.spn_scale.value())
        clean_name = name.strip()
        self._presets = [p for p in self._presets if p.name != clean_name]
        self._presets.append(ScalePreset(name=clean_name, nm_per_px=nm))
        save_presets(self._presets)
        self._refresh_presets_combo()
        self.cmb_presets.setCurrentIndex(self.cmb_presets.count() - 1)
        self.statusBar().showMessage(f"Saved preset '{clean_name}' ({nm:.2f} nm/px).")

    def _delete_selected_preset(self) -> None:
        idx = self.cmb_presets.currentIndex()
        preset = self.cmb_presets.itemData(idx)
        if not isinstance(preset, ScalePreset):
            return
        self._presets = [p for p in self._presets if p.name != preset.name]
        save_presets(self._presets)
        self._refresh_presets_combo()
        self.statusBar().showMessage(f"Deleted preset '{preset.name}'.")

    def _apply_metadata_scale(self) -> None:
        if self._metadata_scale is not None:
            self.spn_scale.setValue(self._metadata_scale)
            self.statusBar().showMessage(
                f"Applied metadata scale: {self._metadata_scale:.2f} nm/px."
            )

    def _reset_roi(self) -> None:
        self._suppress_signals = True
        self.spn_crop_top.setValue(0)
        self.spn_crop_bottom.setValue(0)
        self.spn_crop_left.setValue(0)
        self.spn_crop_right.setValue(0)
        self._suppress_signals = False
        self.run_analysis()

    def _reset_preprocessing(self) -> None:
        self._suppress_signals = True
        try:
            self._set_combo_data(self.cmb_channel, "gray")
            self.chk_invert.setChecked(False)
            self._set_combo_data(self.cmb_bg, "none")
            self.spn_bg_radius.setValue(51)
            self.chk_stretch.setChecked(False)
            self.spn_stretch_lo.setValue(1.0)
            self.spn_stretch_hi.setValue(99.0)
            self.spn_gamma.setValue(1.0)
            self.chk_clahe.setChecked(False)
            self.spn_clahe_clip.setValue(2.0)
            self.spn_clahe_tile.setValue(8)
            self._set_combo_data(self.cmb_blur, "median")
            self.spn_blur_k.setValue(5)
            self.spn_bilat_color.setValue(35.0)
            self.spn_bilat_space.setValue(5.0)
            self.chk_unsharp.setChecked(False)
            self.spn_unsharp_r.setValue(2.0)
            self.spn_unsharp_amt.setValue(1.0)
        finally:
            self._suppress_signals = False
        self.run_analysis()

    # ------------------------------------------------------------------
    # Image Loading & Sibling Folder Navigation
    # ------------------------------------------------------------------

    def open_image_dialog(self) -> None:
        start_dir = str(self._image_path.parent) if self._image_path else str(Path.home())
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Microscopy Image",
            start_dir,
            "Images (*.bmp *.png *.tif *.tiff *.jpg *.jpeg);;All Files (*.*)",
        )
        if file_path:
            self.load_image_from_path(Path(file_path))

    def load_image_from_path(self, path: Path) -> None:
        try:
            img_rgb = load_image_rgb(path)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Failed to open image:\n{exc}")
            return

        self._image_path = path
        self._image_rgb = img_rgb
        self._prev_metrics = None

        # Update sibling folder navigation
        siblings = list_images_in_folder(path.parent, recursive=False)
        self._sibling_images = siblings
        try:
            self._sibling_index = siblings.index(path)
        except ValueError:
            self._sibling_index = -1
        self.act_prev_img.setEnabled(self._sibling_index > 0)
        self.act_next_img.setEnabled(0 <= self._sibling_index < len(siblings) - 1)

        # Extract spatial calibration metadata if present
        meta_scale, meta_info = extract_scale_from_metadata(path)
        self._metadata_scale = meta_scale
        self._metadata_info = meta_info
        if meta_scale is not None:
            self.lbl_meta_scale.setText(f"Detected: {meta_scale:.2f} nm/px ({meta_info})")
            self.lbl_meta_scale.setStyleSheet("color: #1b5e20; font-size: 11px; font-weight: bold;")
            self.btn_apply_meta.setEnabled(True)
        else:
            self.lbl_meta_scale.setText("Metadata: no TIFF/EXIF scale found")
            self.lbl_meta_scale.setStyleSheet("color: #546e7a; font-size: 11px;")
            self.btn_apply_meta.setEnabled(False)

        h, w = img_rgb.shape[:2]
        self.lbl_current_file.setText(f"{path.name}  ({w}×{h} px)")
        self.btn_export.setEnabled(True)
        self.run_analysis()

    def _step_sibling(self, delta: int) -> None:
        new_idx = self._sibling_index + delta
        if 0 <= new_idx < len(self._sibling_images):
            self.load_image_from_path(self._sibling_images[new_idx])

    # ------------------------------------------------------------------
    # Analysis Execution & Visual Updates
    # ------------------------------------------------------------------

    def _on_detector_changed(self) -> None:
        det = str(self.cmb_detector.currentData())
        self.detector_stack.setCurrentIndex(1 if det == "watershed" else 0)
        self._schedule_recompute()

    def _schedule_recompute(self) -> None:
        if self._suppress_signals or self._image_rgb is None:
            return
        if self.chk_auto_run.isChecked():
            self._recompute_timer.start()

    def run_analysis(self, sync: bool | None = None) -> None:
        if self._image_rgb is None or self._image_path is None:
            return

        params = self.collect_params()
        run_sync = (
            bool(sync)
            if sync is not None
            else (os.environ.get("QT_QPA_PLATFORM") == "offscreen")
        )

        if run_sync:
            try:
                result, roi_rgb, gray = analyze_image_array(
                    image_rgb=self._image_rgb,
                    params=params,
                    image_path=str(self._image_path),
                    image_name=self._image_path.stem,
                    metadata_scale=self._metadata_scale,
                    metadata_info=self._metadata_info,
                )
            except Exception as exc:
                QMessageBox.warning(self, "Analysis Error", f"Detection failed:\n{exc}")
                return
            self._apply_analysis_result(result, roi_rgb, gray)
            return

        # Non-blocking background execution with request coalescing
        if self._analysis_worker is not None and self._analysis_worker.isRunning():
            self._pending_reanalysis = True
            return

        self._pending_reanalysis = False
        self._analysis_req_id += 1
        req_id = self._analysis_req_id
        self.statusBar().showMessage("Analyzing…")

        worker = SingleImageWorker(
            request_id=req_id,
            image_rgb=self._image_rgb,
            params=params,
            image_path=str(self._image_path),
            image_name=self._image_path.stem,
            metadata_scale=self._metadata_scale,
            metadata_info=self._metadata_info,
            parent=self,
        )
        worker.finished_analysis.connect(self._on_analysis_finished)
        worker.failed.connect(self._on_analysis_failed)
        self._analysis_worker = worker
        worker.start()

    def _on_analysis_finished(
        self, req_id: int, result: ImageAnalysisResult, roi_rgb: np.ndarray, gray: np.ndarray
    ) -> None:
        if req_id == self._analysis_req_id:
            self._apply_analysis_result(result, roi_rgb, gray)
        if self._pending_reanalysis:
            self._pending_reanalysis = False
            self.run_analysis(sync=False)

    def _on_analysis_failed(self, req_id: int, err: str) -> None:
        if req_id == self._analysis_req_id:
            QMessageBox.warning(self, "Analysis Error", f"Detection failed:\n{err}")
            self.statusBar().showMessage("Analysis failed.")
        if self._pending_reanalysis:
            self._pending_reanalysis = False
            self.run_analysis(sync=False)

    def _apply_analysis_result(
        self, result: ImageAnalysisResult, roi_rgb: np.ndarray, gray: np.ndarray
    ) -> None:
        if self._current_result is not None:
            self._prev_metrics = self._current_result.metrics

        same_image = (
            self._current_result is not None
            and self._current_result.image_path == result.image_path
            and self._current_result.roi_bounds == result.roi_bounds
        )
        self._current_result = result
        self._roi_rgb = roi_rgb
        self._gray_preproc = gray

        self._redraw_visuals(preserve_view=same_image)
        self._tables_dirty = True
        if self.main_tabs.currentIndex() == 1:
            self._populate_metrics_and_particles()
            self._tables_dirty = False
        self.statusBar().showMessage(
            f"Done — {result.metrics.count} valid spheres "
            f"({result.metrics.excluded_border_count} border excluded)."
        )

    def _on_main_tab_changed(self, index: int) -> None:
        if index == 1 and self._tables_dirty:
            self._populate_metrics_and_particles()
            self._tables_dirty = False

    def _sync_display_params(self) -> DetectionParams:
        params = self.collect_params()
        if self._current_result is not None:
            self._current_result.params.dist_mode = params.dist_mode
            self._current_result.params.hist_bins = params.hist_bins
            self._current_result.params.kde_bandwidth = params.kde_bandwidth
            self._current_result.params.kde_boundary = params.kde_boundary
            self._current_result.params.min_sample_warning = params.min_sample_warning
            self._current_result.params.circle_color = params.circle_color
            self._current_result.params.circle_border_color = params.circle_border_color
            self._current_result.params.circle_manual_color = params.circle_manual_color
            self._current_result.params.circle_alpha = params.circle_alpha
            self._current_result.params.circle_linewidth = params.circle_linewidth
            self._current_result.params.show_centers = params.show_centers
        return params

    def _redraw_image_only(self, preserve_view: bool = True) -> None:
        if self._current_result is None or self._roi_rgb is None:
            return
        params = self._sync_display_params()
        preproc_to_show = self._gray_preproc if self.chk_show_preproc.isChecked() else None
        self._overlay_artists = draw_annotated_image(
            self.image_canvas.ax,
            self._roi_rgb,
            self._current_result.particles,
            exclude_border=self._current_result.params.exclude_border,
            calibration_points=self.image_canvas.calib_points,
            show_preprocessed=preproc_to_show,
            circle_color=params.circle_color,
            circle_border_color=params.circle_border_color,
            circle_manual_color=params.circle_manual_color,
            circle_alpha=params.circle_alpha,
            circle_linewidth=params.circle_linewidth,
            show_centers=params.show_centers,
            preserve_view=preserve_view,
        )
        self.image_canvas.refresh()

    def _redraw_distribution_only(self) -> None:
        if self._current_result is None:
            return
        params = self._sync_display_params()
        self._current_result.metrics = compute_metrics(
            self._current_result.particles,
            exclude_border=self._current_result.params.exclude_border,
            min_sample_warning=params.min_sample_warning,
        )
        draw_distribution(
            self.dist_canvas.ax,
            self._current_result.particles,
            self._current_result.metrics,
            self._current_result.params,
            title=f"Distribution — {self._current_result.image_name}",
            compact_text=True,
        )
        self.dist_canvas.refresh()
        self._update_summary_and_warnings()

    def _redraw_visuals(self, preserve_view: bool = True) -> None:
        if self._current_result is None or self._roi_rgb is None:
            return
        self._redraw_image_only(preserve_view=preserve_view)
        self._redraw_distribution_only()

    def _update_summary_and_warnings(self) -> None:
        if self._current_result is None:
            return
        m = self._current_result.metrics
        prev = self._prev_metrics

        warn_lines = list(self._current_result.warnings)
        if m.sample_size_warning and m.warning_message:
            warn_lines.append(m.warning_message)
        if warn_lines:
            self.lbl_warning.setText("⚠ " + " | ".join(warn_lines))
            self.lbl_warning.setVisible(True)
        else:
            self.lbl_warning.setVisible(False)

        if m.count == 0:
            self.lbl_summary.setText(
                f"Valid objects: 0 (border excluded: {m.excluded_border_count}). "
                "Try lowering param2 / min contrast or switching to Watershed."
            )
            return

        prev_n = f" (prev. {prev.count})" if prev is not None else ""
        line1 = (
            f"<b>N = {m.count}{prev_n}</b> (border excluded: {m.excluded_border_count})  |  "
            f"<b>d<sub>mean</sub></b> = {_fmt_prev(m.mean_um, prev.mean_um if prev else None, 2, ' µm')}  |  "
            f"<b>σ</b> = {_fmt_prev(m.std_um, prev.std_um if prev else None, 2, ' µm')}  "
            f"(CV = {_fmt_val(m.cv_percent, 1, '%')})"
        )
        line2 = (
            f"<b>Number:</b> Dn10 = {_fmt_val(m.dn10_um, 2)} | Dn50 = {_fmt_val(m.dn50_um, 2)} | "
            f"Dn90 = {_fmt_val(m.dn90_um, 2)} µm (Span = {_fmt_val(m.span_n, 2)})   ||   "
            f"<b>Volume:</b> Dv10 = {_fmt_val(m.dv10_um, 2)} | Dv50 = {_fmt_val(m.dv50_um, 2)} | "
            f"Dv90 = {_fmt_val(m.dv90_um, 2)} µm (Span = {_fmt_val(m.span_v, 2)})  |  "
            f"<b>D[3,2]</b> = {_fmt_val(m.d32_um, 2)} µm  |  <b>D[4,3]</b> = {_fmt_val(m.d43_um, 2)} µm"
        )
        self.lbl_summary.setText(f"{line1}<br>{line2}")

    def _populate_metrics_and_particles(self) -> None:
        if self._current_result is None:
            return
        m = self._current_result.metrics
        prev = self._prev_metrics

        rows = [
            ("Valid particle count (N)", str(m.count), str(prev.count) if prev else "—", "Particles included in statistics"),
            ("Border-excluded particles", str(m.excluded_border_count), str(prev.excluded_border_count) if prev else "—", "Spheres clipped by ROI frame"),
            ("Mean diameter d_mean (µm)", _fmt_val(m.mean_um, 3), _fmt_val(prev.mean_um, 3) if prev else "—", "Arithmetic number mean"),
            ("Standard deviation σ (µm, ddof=1)", _fmt_val(m.std_um, 3), _fmt_val(prev.std_um, 3) if prev else "—", "Sample standard deviation"),
            ("Coefficient of variation CV (%)", _fmt_val(m.cv_percent, 2), _fmt_val(prev.cv_percent, 2) if prev else "—", "σ / d_mean × 100"),
            ("Dn10 (µm)", _fmt_val(m.dn10_um, 3), _fmt_val(prev.dn10_um, 3) if prev else "—", "10th percentile by number"),
            ("Dn50 (µm — Median)", _fmt_val(m.dn50_um, 3), _fmt_val(prev.dn50_um, 3) if prev else "—", "50th percentile by number"),
            ("Dn90 (µm)", _fmt_val(m.dn90_um, 3), _fmt_val(prev.dn90_um, 3) if prev else "—", "90th percentile by number"),
            ("Number Span", _fmt_val(m.span_n, 3), _fmt_val(prev.span_n, 3) if prev else "—", "(Dn90 - Dn10) / Dn50"),
            ("Dv10 (µm)", _fmt_val(m.dv10_um, 3), _fmt_val(prev.dv10_um, 3) if prev else "—", "10th percentile by volume (d³)"),
            ("Dv50 (µm)", _fmt_val(m.dv50_um, 3), _fmt_val(prev.dv50_um, 3) if prev else "—", "Volume median (comparable to laser diffraction)"),
            ("Dv90 (µm)", _fmt_val(m.dv90_um, 3), _fmt_val(prev.dv90_um, 3) if prev else "—", "90th percentile by volume (d³)"),
            ("Volume Span", _fmt_val(m.span_v, 3), _fmt_val(prev.span_v, 3) if prev else "—", "(Dv90 - Dv10) / Dv50"),
            ("Sauter mean D[3,2] (µm)", _fmt_val(m.d32_um, 3), _fmt_val(prev.d32_um, 3) if prev else "—", "Σd³ / Σd² (surface-volume mean)"),
            ("De Brouckere mean D[4,3] (µm)", _fmt_val(m.d43_um, 3), _fmt_val(prev.d43_um, 3) if prev else "—", "Σd⁴ / Σd³ (volume-weighted mean)"),
            ("Min / Max (µm)", f"{_fmt_val(m.min_um, 2)} / {_fmt_val(m.max_um, 2)}", "—", "Observed diameter bounds"),
        ]
        self.tbl_metrics.setRowCount(len(rows))
        for r_idx, (k, v, pv, desc) in enumerate(rows):
            for c_idx, txt in enumerate((k, v, pv, desc)):
                self.tbl_metrics.setItem(r_idx, c_idx, QTableWidgetItem(txt))

        # Raw particles table
        self.tbl_particles.setSortingEnabled(False)
        particles = self._current_result.particles
        self.tbl_particles.setRowCount(len(particles))
        for r_idx, p in enumerate(particles):
            vals = [
                str(p.id),
                f"{p.x_px:.2f}",
                f"{p.y_px:.2f}",
                f"{p.radius_px:.2f}",
                f"{p.diameter_um:.3f}",
                _fmt_val(p.circularity, 3),
                _fmt_val(p.eccentricity, 3),
                _fmt_val(p.contrast, 1),
                "Yes" if p.excluded_border else "No",
                p.source,
            ]
            for c_idx, txt in enumerate(vals):
                self.tbl_particles.setItem(r_idx, c_idx, QTableWidgetItem(txt))
        self.tbl_particles.setSortingEnabled(True)

    # ------------------------------------------------------------------
    # Circle Overlay Style (Color, Opacity, Linewidth)
    # ------------------------------------------------------------------

    @staticmethod
    def _style_color_button(btn: QPushButton, hex_color: str) -> None:
        qcol = QColor(hex_color)
        luminance = 0.299 * qcol.red() + 0.587 * qcol.green() + 0.114 * qcol.blue()
        text_color = "#111111" if luminance > 150 else "#ffffff"
        btn.setStyleSheet(
            f"QPushButton {{ background-color: {hex_color}; color: {text_color}; "
            "border: 1px solid #607d8b; border-radius: 5px; padding: 4px 10px; font-weight: bold; }}"
        )

    def _refresh_color_buttons(self) -> None:
        self._style_color_button(self.btn_color_valid, self._circle_color)
        self._style_color_button(self.btn_color_border, self._circle_border_color)
        self._style_color_button(self.btn_color_manual, self._circle_manual_color)

    def _pick_circle_color(self, target: str) -> None:
        current_map = {
            "valid": (self._circle_color, "Valid Sphere Color"),
            "border": (self._circle_border_color, "Border-Excluded Sphere Color"),
            "manual": (self._circle_manual_color, "Manually Added Sphere Color"),
        }
        cur_hex, title = current_map[target]
        chosen = QColorDialog.getColor(QColor(cur_hex), self, title)
        if not chosen.isValid():
            return
        new_hex = chosen.name()
        if target == "valid":
            self._circle_color = new_hex
        elif target == "border":
            self._circle_border_color = new_hex
        else:
            self._circle_manual_color = new_hex
        self._refresh_color_buttons()
        self._apply_circle_style_fast()

    def _schedule_style_update(self) -> None:
        if self._suppress_signals or self._current_result is None:
            return
        self._style_timer.start()

    def _apply_circle_style_fast(self) -> None:
        """Update circle style in place without redrawing background image or histogram."""
        if self._current_result is None:
            return
        params = self._sync_display_params()
        updated = update_overlay_style(
            self._overlay_artists,
            circle_color=params.circle_color,
            circle_border_color=params.circle_border_color,
            circle_manual_color=params.circle_manual_color,
            circle_alpha=params.circle_alpha,
            circle_linewidth=params.circle_linewidth,
            show_centers=params.show_centers,
        )
        if updated:
            self.image_canvas.refresh()
        else:
            self._redraw_image_only(preserve_view=True)

    def _on_alpha_slider_changed(self, value: int) -> None:
        self.spn_circle_alpha.blockSignals(True)
        self.spn_circle_alpha.setValue(value / 100.0)
        self.spn_circle_alpha.blockSignals(False)
        self._schedule_style_update()

    def _on_alpha_spin_changed(self, value: float) -> None:
        self.sld_circle_alpha.blockSignals(True)
        self.sld_circle_alpha.setValue(int(round(value * 100)))
        self.sld_circle_alpha.blockSignals(False)
        self._schedule_style_update()

    def _reset_circle_style(self) -> None:
        self._circle_color = "#39ff14"
        self._circle_border_color = "#ff9800"
        self._circle_manual_color = "#00e5ff"
        self._refresh_color_buttons()
        self.spn_circle_alpha.blockSignals(True)
        self.sld_circle_alpha.blockSignals(True)
        self.spn_circle_alpha.setValue(0.88)
        self.sld_circle_alpha.setValue(88)
        self.spn_circle_alpha.blockSignals(False)
        self.sld_circle_alpha.blockSignals(False)
        self.spn_circle_lw.setValue(1.5)
        self.chk_show_centers.setChecked(True)
        self._apply_circle_style_fast()

    # ------------------------------------------------------------------
    # Interactive Canvas Modes (Calibration, Delete, Add)
    # ------------------------------------------------------------------

    def _set_canvas_mode(self, mode: str) -> None:
        self.image_canvas.set_mode(mode)
        btn_map = {
            "view": self.btn_mode_view,
            "calibrate": self.btn_mode_calib,
            "delete": self.btn_mode_del,
            "add": self.btn_mode_add,
        }
        if mode in btn_map:
            btn_map[mode].setChecked(True)

        hints = {
            "view": "Navigate mode: use the Matplotlib toolbar to zoom or pan.",
            "calibrate": "Calibration mode: click both ends of the scale bar on the image.",
            "delete": "Delete mode: click a false positive to remove it from statistics.",
            "add": "Add mode: click the center of a missed sphere and drag to its edge.",
        }
        self.lbl_mode_hint.setText(hints.get(mode, ""))
        if mode != "view":
            self.main_tabs.setCurrentIndex(0)
        self._redraw_image_only(preserve_view=True)

    def _on_calib_points_changed(self, _points: list) -> None:
        self._redraw_image_only(preserve_view=True)

    def _on_calibration_completed(self, dist_px: float, _p1: tuple, _p2: tuple) -> None:
        if dist_px < 2.0:
            QMessageBox.warning(self, "Calibration", "Measured distance is too short (< 2 px).")
            self._set_canvas_mode("view")
            return

        length_um, ok = QInputDialog.getDouble(
            self,
            "Scale Bar Calibration",
            f"Measured distance: {dist_px:.2f} pixels.\nKnown physical length (in µm):",
            100.0,
            0.01,
            1_000_000.0,
            3,
        )
        if ok and length_um > 0:
            nm_per_px = (length_um * 1000.0) / dist_px
            self.spn_scale.setValue(nm_per_px)
            self.statusBar().showMessage(
                f"Calibration applied: {length_um:.3g} µm / {dist_px:.2f} px = {nm_per_px:.2f} nm/px."
            )
        self._set_canvas_mode("view")

    def _on_delete_particle(self, x_px: float, y_px: float) -> None:
        if self._current_result is None or not self._current_result.particles:
            return

        best_idx = -1
        best_dist = float("inf")
        for idx, p in enumerate(self._current_result.particles):
            dist = math.hypot(p.x_px - x_px, p.y_px - y_px)
            threshold = max(p.radius_px * 1.15, 14.0)
            if dist <= threshold and dist < best_dist:
                best_dist = dist
                best_idx = idx

        if best_idx >= 0:
            self._prev_metrics = self._current_result.metrics
            removed = self._current_result.particles.pop(best_idx)
            self._recompute_after_manual_edit(f"Removed particle #{removed.id}.")

    def _on_add_particle(self, cx: float, cy: float, radius_px: float) -> None:
        if self._current_result is None or self._roi_rgb is None:
            return
        roi_h, roi_w = self._roi_rgb.shape[:2]
        params = self._current_result.params
        next_id = max((p.id for p in self._current_result.particles), default=0) + 1
        d_um = 2.0 * radius_px * params.scale_nm_per_px / 1000.0
        border = is_touching_border(cx, cy, radius_px, roi_w, roi_h, params.border_margin_px)

        self._prev_metrics = self._current_result.metrics
        self._current_result.particles.append(
            DetectedParticle(
                id=next_id,
                x_px=cx,
                y_px=cy,
                radius_px=radius_px,
                diameter_um=d_um,
                circularity=1.0,
                eccentricity=0.0,
                contrast=None,
                excluded_border=border,
                source="manual",
                image_name=self._current_result.image_name,
            )
        )
        self._recompute_after_manual_edit(
            f"Added manual sphere #{next_id} (d = {d_um:.2f} µm)."
        )

    def _recompute_after_manual_edit(self, status_msg: str) -> None:
        if self._current_result is None:
            return
        self._current_result.metrics = compute_metrics(
            self._current_result.particles,
            exclude_border=self._current_result.params.exclude_border,
            min_sample_warning=self._current_result.params.min_sample_warning,
        )
        self._redraw_visuals(preserve_view=True)
        self._tables_dirty = True
        if self.main_tabs.currentIndex() == 1:
            self._populate_metrics_and_particles()
            self._tables_dirty = False
        self.statusBar().showMessage(status_msg)

    # ------------------------------------------------------------------
    # Save / Load JSON Parameters & Single-Image Export
    # ------------------------------------------------------------------

    def save_params_json_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Analysis Parameters",
            str(Path.home() / "analysis_parameters.json"),
            "JSON Files (*.json)",
        )
        if not path:
            return
        params = self.collect_params()
        Path(path).write_text(
            json.dumps(params.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.statusBar().showMessage(f"Saved parameters to: {path}")

    def load_params_json_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Parameters JSON",
            str(Path.home()),
            "JSON Files (*.json)",
        )
        if not path:
            return
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            # Also supports loading directly from full *_report.json exports
            param_dict = raw.get("params", raw) if isinstance(raw, dict) else {}
            params = DetectionParams.from_dict(param_dict)
            self.apply_params(params)
            self.statusBar().showMessage(f"Loaded parameters from {Path(path).name}")
        except Exception as exc:
            QMessageBox.critical(self, "JSON Error", f"Failed to load parameters:\n{exc}")

    def export_single_dialog(self) -> None:
        if self._current_result is None or self._roi_rgb is None:
            return
        default_dir = str(self._image_path.parent) if self._image_path else str(Path.home())
        out_dir = QFileDialog.getExistingDirectory(
            self, "Select Output Folder for Results", default_dir
        )
        if not out_dir:
            return
        try:
            self._current_result.params = self.collect_params()
            paths = export_single_result(self._current_result, self._roi_rgb, out_dir)
            self._show_export_success(Path(out_dir), paths)
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", f"Export failed:\n{exc}")

    def _show_export_success(self, out_dir: Path, paths: dict[str, Path]) -> None:
        files_list = "\n".join(f"• {p.name}" for p in paths.values())
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Icon.Information)
        msg.setWindowTitle("Export Complete")
        msg.setText(f"Files saved to:\n{out_dir}\n\n{files_list}")
        btn_open = msg.addButton("Open Folder", QMessageBox.ButtonRole.ActionRole)
        msg.addButton(QMessageBox.StandardButton.Ok)
        msg.exec()
        if msg.clickedButton() == btn_open:
            try:
                os.startfile(str(out_dir))
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Batch Processing
    # ------------------------------------------------------------------

    def choose_batch_folder(self) -> None:
        start_dir = (
            str(self._batch_folder)
            if self._batch_folder
            else (str(self._image_path.parent) if self._image_path else str(Path.home()))
        )
        folder = QFileDialog.getExistingDirectory(
            self, "Select Folder for Batch Processing", start_dir
        )
        if folder:
            self._batch_folder = Path(folder)
            self._refresh_batch_file_list()

    def _refresh_batch_file_list(self) -> None:
        if self._batch_folder is None:
            return
        self._batch_files = list_images_in_folder(
            self._batch_folder, recursive=self.chk_batch_recursive.isChecked()
        )
        n = len(self._batch_files)
        self.lbl_batch_folder.setText(f"{self._batch_folder}  ({n} image{'s' if n != 1 else ''})")
        self.btn_run_batch.setEnabled(n > 0)

    def start_batch_analysis(self) -> None:
        if not self._batch_files or self._batch_folder is None:
            return
        params = self.collect_params()
        self.btn_run_batch.setEnabled(False)
        self.btn_cancel_batch.setEnabled(True)
        self.btn_export_batch.setEnabled(False)
        self.progress_batch.setVisible(True)
        self.progress_batch.setRange(0, len(self._batch_files))
        self.progress_batch.setValue(0)

        self._batch_worker = BatchWorker(
            folder_path=str(self._batch_folder),
            image_paths=self._batch_files,
            params=params,
            parent=self,
        )
        self._batch_worker.progress.connect(self._on_batch_progress)
        self._batch_worker.finished_batch.connect(self._on_batch_finished)
        self._batch_worker.failed.connect(self._on_batch_failed)
        self._batch_worker.start()

    def cancel_batch_analysis(self) -> None:
        if self._batch_worker is not None:
            self._batch_worker.request_cancel()
            self.statusBar().showMessage("Canceling batch…")

    def _on_batch_progress(self, idx: int, total: int, filename: str) -> None:
        self.progress_batch.setValue(idx)
        self.progress_batch.setFormat(f"{idx}/{total} — {filename}")
        self.statusBar().showMessage(f"Batch: analyzing {filename} ({idx}/{total})…")

    def _on_batch_failed(self, err: str) -> None:
        self.progress_batch.setVisible(False)
        self.btn_run_batch.setEnabled(True)
        self.btn_cancel_batch.setEnabled(False)
        QMessageBox.critical(self, "Batch Error", f"Batch processing failed:\n{err}")

    def _on_batch_finished(self, batch: BatchAnalysisResult) -> None:
        self._batch_result = batch
        self.progress_batch.setVisible(False)
        self.btn_run_batch.setEnabled(True)
        self.btn_cancel_batch.setEnabled(False)
        self.btn_export_batch.setEnabled(len(batch.image_results) > 0)

        n_rows = len(batch.image_results) + len(batch.errors) + 1
        self.tbl_batch.setRowCount(n_rows)

        row_i = 0
        for res in batch.image_results:
            m = res.metrics
            vals = [
                res.image_name,
                str(m.count),
                str(m.excluded_border_count),
                _fmt_val(m.mean_um, 2),
                _fmt_val(m.std_um, 2),
                _fmt_val(m.dn50_um, 2),
                _fmt_val(m.dv50_um, 2),
                _fmt_val(m.d32_um, 2),
                _fmt_val(m.d43_um, 2),
                "OK" if m.count > 0 else "0 detected",
            ]
            for c_idx, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if c_idx == 0:
                    item.setData(Qt.ItemDataRole.UserRole, res.image_path)
                self.tbl_batch.setItem(row_i, c_idx, item)
            row_i += 1

        for err_path, err_msg in batch.errors:
            self.tbl_batch.setItem(row_i, 0, QTableWidgetItem(Path(err_path).name))
            self.tbl_batch.setItem(row_i, 9, QTableWidgetItem(f"Error: {err_msg}"))
            row_i += 1

        gm = batch.global_metrics
        global_vals = [
            "GLOBAL AGGREGATED",
            str(gm.count),
            str(gm.excluded_border_count),
            _fmt_val(gm.mean_um, 2),
            _fmt_val(gm.std_um, 2),
            _fmt_val(gm.dn50_um, 2),
            _fmt_val(gm.dv50_um, 2),
            _fmt_val(gm.d32_um, 2),
            _fmt_val(gm.d43_um, 2),
            f"{len(batch.image_results)} images",
        ]
        for c_idx, txt in enumerate(global_vals):
            item = QTableWidgetItem(txt)
            font = item.font()
            font.setBold(True)
            item.setFont(font)
            self.tbl_batch.setItem(row_i, c_idx, item)

        draw_distribution(
            self.batch_dist_canvas.ax,
            batch.all_particles,
            gm,
            batch.params,
            title=f"Global Aggregated Distribution ({len(batch.image_results)} images)",
            compact_text=True,
        )
        self.batch_dist_canvas.refresh()

        self.lbl_batch_summary.setText(
            f"<b>Batch complete: {len(batch.image_results)} images processed</b> "
            f"({len(batch.errors)} errors)  |  <b>Total N = {gm.count}</b>  |  "
            f"d<sub>mean</sub> = {_fmt_val(gm.mean_um, 2, ' µm')}  |  "
            f"Dn50 = {_fmt_val(gm.dn50_um, 2, ' µm')}  |  "
            f"Dv50 = {_fmt_val(gm.dv50_um, 2, ' µm')}  |  "
            f"D[3,2] = {_fmt_val(gm.d32_um, 2, ' µm')}  |  "
            f"D[4,3] = {_fmt_val(gm.d43_um, 2, ' µm')}"
        )
        self.statusBar().showMessage(
            f"Batch complete: {len(batch.image_results)} images, {gm.count} valid spheres aggregated."
        )

    def _on_batch_row_double_clicked(self, row: int, _col: int) -> None:
        item = self.tbl_batch.item(row, 0)
        if item is None:
            return
        img_path = item.data(Qt.ItemDataRole.UserRole)
        if img_path:
            self.load_image_from_path(Path(img_path))
            self.main_tabs.setCurrentIndex(0)

    def export_batch_dialog(self) -> None:
        if self._batch_result is None:
            return
        default_dir = str(self._batch_folder) if self._batch_folder else str(Path.home())
        out_dir = QFileDialog.getExistingDirectory(
            self, "Select Output Folder for Batch Results", default_dir
        )
        if not out_dir:
            return
        try:
            paths = export_batch_result(self._batch_result, out_dir)
            self._show_export_success(Path(out_dir), paths)
        except Exception as exc:
            QMessageBox.critical(self, "Batch Export Error", f"Export failed:\n{exc}")
