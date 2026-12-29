"""Main PySide6 desktop window for PySphero."""

from __future__ import annotations

import ctypes
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QDragEnterEvent, QDropEvent, QIcon, QKeyEvent, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSizePolicy,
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

from .. import __version__, get_asset_path, get_parameters_dir
from ..autotune import AutoTuneResult, run_autotune
from ..detection import (
    _extract_channel,
    analyze_image_array,
    compute_detection_quality,
    is_touching_border,
)
from ..export import BatchExportOptions, export_batch_result, export_single_result
from ..image_io import (
    crop_image,
    extract_scale_from_metadata,
    list_images_in_folder,
    load_image_rgb,
)
from ..metrology import compute_metrics
from ..models import (
    BatchAnalysisResult,
    DetectedParticle,
    DetectionParams,
    ImageAnalysisResult,
    ScalePreset,
    SizeMetrics,
    get_unit_spec,
)
from ..plotting import draw_annotated_image, draw_distribution, update_overlay_style
from ..presets import load_presets, save_presets
from .autotune_dialog import AutoTuneConfigDialog, AutoTuneResultDialog
from .batch_export_dialog import BatchExportDialog
from .batch_worker import AutoTuneWorker, BatchWorker, SingleImageWorker
from .canvas import InteractiveImageCanvas, PlotCanvas
from .theme import build_qt_palette, build_stylesheet, color_swatch_icon, get_palette, svg_icon

STYLESHEET = build_stylesheet(dark=False)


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


def _fmt_len(
    val_um: float | None,
    unit: str,
    decimals: int | None = None,
    with_suffix: bool = False,
) -> str:
    if val_um is None or not math.isfinite(val_um):
        return "—"
    u = get_unit_spec(unit)
    dec = int(u["decimals"]) if decimals is None else decimals
    val_u = val_um * float(u["from_um"])
    suffix = f" {u['symbol']}" if with_suffix else ""
    return f"{val_u:.{dec}f}{suffix}"


def load_app_icon() -> QIcon:
    """Build a crisp multi-size QIcon for title bar, taskbar, Alt-Tab, and dialogs."""
    icon = QIcon()
    png_path = get_asset_path("pysphero_logo.png")
    if png_path.exists():
        base = QPixmap(str(png_path))
        if not base.isNull():
            for sz in (16, 24, 32, 48, 64, 128, 256):
                scaled = base.scaled(
                    sz,
                    sz,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                icon.addPixmap(scaled)
            return icon
    ico_path = get_asset_path("pysphero.ico")
    if ico_path.exists():
        return QIcon(str(ico_path))
    return icon


class _NumericTableWidgetItem(QTableWidgetItem):
    """QTableWidgetItem that sorts numerically rather than lexicographically."""

    def __init__(self, text: str, sort_value: float | None) -> None:
        super().__init__(text)
        self._sort_value = sort_value

    def __lt__(self, other: QTableWidgetItem) -> bool:
        if isinstance(other, _NumericTableWidgetItem):
            a, b = self._sort_value, other._sort_value
            if a is None and b is None:
                return False
            if a is None:
                return False  # keep empty/missing values at the end
            if b is None:
                return True
            return a < b
        return super().__lt__(other)


class MainWindow(QMainWindow):
    """Desktop application for automated spherical particle size analysis in microscopy."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"PySphero v{__version__} — Spherical Particle Size Analysis")
        self.resize(1500, 920)
        self.setAcceptDrops(True)
        self._dark_mode: bool = False
        self.setStyleSheet(build_stylesheet(dark=False))

        # Application window icon (multi-size crisp QIcon + native Win32 HICON in showEvent)
        self._win_hicons: list[int] = []
        self._win_icon_applied: bool = False
        app_icon = load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)

        # Circle overlay style (visual preview & PNG export)
        self._circle_color: str = "#39ff14"
        self._circle_border_color: str = "#ff9800"
        self._circle_manual_color: str = "#00e5ff"
        # Distribution plot curve colors
        self._plot_number_color: str = "#1f77b4"
        self._plot_volume_color: str = "#e65100"
        self._active_unit: str = "um"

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
        self._pre_crop_margins: tuple[int, int, int, int] | None = None

        # Background worker for non-blocking single-image analysis
        self._analysis_worker: SingleImageWorker | None = None
        self._analysis_req_id: int = 0
        self._pending_reanalysis: bool = False

        # Auto-Tune state
        self._autotune_worker: AutoTuneWorker | None = None
        self._autotune_progress: QProgressDialog | None = None
        self._autotune_result_dlg: AutoTuneResultDialog | None = None
        self._pre_autotune_params: DetectionParams | None = None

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
        self.apply_theme(dark=False)
        self.setStatusBar(QStatusBar(self))
        self.statusBar().showMessage(
            "Ready — Drop an image/JSON anywhere, or press Ctrl+O to open a micrograph."
        )

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_toolbar(self) -> None:
        tb = QToolBar("Main Actions", self)
        tb.setMovable(False)
        tb.setIconSize(QSize(16, 16))
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(tb)

        self.act_open = QAction("Open", self)
        self.act_open.setShortcut("Ctrl+O")
        self.act_open.setToolTip("Open a microscopy image (Ctrl+O)")
        self.act_open.triggered.connect(self.open_image_dialog)
        tb.addAction(self.act_open)

        self.act_prev_img = QAction("Prev", self)
        self.act_prev_img.setToolTip("Previous image in folder (Left arrow)")
        self.act_prev_img.setEnabled(False)
        self.act_prev_img.triggered.connect(lambda: self._step_sibling(-1))
        tb.addAction(self.act_prev_img)

        self.act_next_img = QAction("Next", self)
        self.act_next_img.setToolTip("Next image in folder (Right arrow)")
        self.act_next_img.setEnabled(False)
        self.act_next_img.triggered.connect(lambda: self._step_sibling(1))
        tb.addAction(self.act_next_img)

        tb.addSeparator()

        self.act_load_params = QAction("Load parameters", self)
        self.act_load_params.setToolTip("Load saved parameters JSON profile")
        self.act_load_params.triggered.connect(self.load_params_json_dialog)
        tb.addAction(self.act_load_params)

        self.act_save_params = QAction("Save parameters", self)
        self.act_save_params.setShortcut("Ctrl+S")
        self.act_save_params.setToolTip("Save current parameters as JSON (Ctrl+S)")
        self.act_save_params.triggered.connect(self.save_params_json_dialog)
        tb.addAction(self.act_save_params)

        # Expanding spacer pushes primary action cluster cleanly to the right
        spacer = QWidget(self)
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)

        self.chk_auto_run = QCheckBox("Auto-recompute")
        self.chk_auto_run.setChecked(True)
        self.chk_auto_run.setToolTip("Automatically re-run detection after changing a parameter.")
        tb.addWidget(self.chk_auto_run)

        auto_gap = QWidget(self)
        auto_gap.setFixedWidth(14)
        tb.addWidget(auto_gap)

        self.btn_run = QPushButton("Analyze")
        self.btn_run.setObjectName("primaryBtn")
        self.btn_run.setToolTip("Run detection immediately with current parameters")
        self.btn_run.clicked.connect(self.run_analysis)
        tb.addWidget(self.btn_run)

        self.btn_autotune = QPushButton("Auto-Tune…")
        self.btn_autotune.setObjectName("autotuneBtn")
        self.btn_autotune.setEnabled(False)
        self.btn_autotune.setToolTip(
            "Automatically optimize preprocessing, detection engine, and parameters (Ctrl+T)"
        )
        self.btn_autotune.clicked.connect(self.open_autotune_dialog)
        tb.addWidget(self.btn_autotune)

        self.btn_export = QPushButton("Export…")
        self.btn_export.setObjectName("exportBtn")
        self.btn_export.setEnabled(False)
        self.btn_export.setToolTip("Export CSV, JSON report, and 600 dpi PNG figures (Ctrl+E)")
        self.btn_export.clicked.connect(self.export_single_dialog)
        tb.addWidget(self.btn_export)

        tb.addSeparator()

        self.btn_theme = QPushButton("")
        self.btn_theme.setObjectName("ghostBtn")
        self.btn_theme.setFixedWidth(34)
        self.btn_theme.setToolTip("Toggle Light / Dark theme")
        self.btn_theme.clicked.connect(self.toggle_theme)
        tb.addWidget(self.btn_theme)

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
        self.main_tabs.addTab(self._build_metrics_tab(), "2. Metrics && Particles")
        self.main_tabs.addTab(self._build_batch_tab(), "3. Batch Processing")
        self.main_tabs.currentChanged.connect(self._on_main_tab_changed)
        main_splitter.addWidget(self.main_tabs)

        main_splitter.setSizes([415, 1065])
        main_splitter.setStretchFactor(0, 0)
        main_splitter.setStretchFactor(1, 1)
        self._refresh_conditional_controls()

    def _build_left_sidebar(self) -> QWidget:
        container = QWidget(self)
        container.setMinimumWidth(390)
        container.setMaximumWidth(500)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)

        self.lbl_current_file = QLabel("No image loaded")
        self.lbl_current_file.setObjectName("filePill")
        self.lbl_current_file.setWordWrap(True)
        layout.addWidget(self.lbl_current_file)

        param_tabs = QTabWidget(self)
        param_tabs.setObjectName("sidebarTabs")
        param_tabs.addTab(self._wrap_scroll(self._build_scale_roi_panel()), "Scale")
        param_tabs.addTab(self._wrap_scroll(self._build_preproc_panel()), "Preproc.")
        param_tabs.addTab(self._wrap_scroll(self._build_detection_panel()), "Detection")
        param_tabs.addTab(self._wrap_scroll(self._build_metrology_panel()), "Stats")
        layout.addWidget(param_tabs, stretch=1)

        return container

    def _wrap_scroll(self, widget: QWidget) -> QScrollArea:
        # Prevent long QComboBox items from stretching sidebar panels wider than the column
        for cmb in widget.findChildren(QComboBox):
            cmb.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            cmb.setMinimumContentsLength(8)
            cmb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(widget)
        return scroll

    # --- Parameter Tab 1: Scale & ROI ---
    def _build_scale_roi_panel(self) -> QWidget:
        w = QWidget()
        vbox = QVBoxLayout(w)

        grp_scale = QGroupBox("Spatial Calibration")
        form = QFormLayout(grp_scale)

        self.cmb_unit = QComboBox()
        self.cmb_unit.addItem("Nanometers (nm)", "nm")
        self.cmb_unit.addItem("Micrometers (µm)", "um")
        self.cmb_unit.addItem("Millimeters (mm)", "mm")
        self.cmb_unit.setCurrentIndex(1)  # default: µm
        self.cmb_unit.setToolTip(
            "Length unit used for spatial scale, 2-click calibration, plots, and metric tables."
        )
        self.cmb_unit.currentIndexChanged.connect(self._on_unit_changed)
        form.addRow("Scale unit:", self.cmb_unit)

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
        self._configure_scale_spin_for_unit("um", scale_nm_per_px=694.17)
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
        for spn_c in (self.spn_crop_top, self.spn_crop_bottom, self.spn_crop_left, self.spn_crop_right):
            spn_c.valueChanged.disconnect(self._schedule_recompute)
            spn_c.valueChanged.connect(self._on_crop_spin_changed)
        self.spn_crop_bottom.setToolTip(
            "Useful for cropping out SEM/TEM data bars or microscope scale banners at the bottom."
        )

        form_roi.addRow("Crop top:", self.spn_crop_top)
        form_roi.addRow("Crop bottom:", self.spn_crop_bottom)
        form_roi.addRow("Crop left:", self.spn_crop_left)
        form_roi.addRow("Crop right:", self.spn_crop_right)

        roi_btns = QHBoxLayout()
        self.btn_select_roi = QPushButton("Crop on Image")
        self.btn_select_roi.setToolTip(
            "Drag the 4 side bars directly on the full image to adjust the cropped ROI."
        )
        self.btn_select_roi.clicked.connect(lambda: self._set_canvas_mode("crop"))
        btn_reset_roi = QPushButton("Reset ROI")
        btn_reset_roi.setToolTip("Restore the full uncropped image.")
        btn_reset_roi.clicked.connect(self._reset_roi)
        roi_btns.addWidget(self.btn_select_roi)
        roi_btns.addWidget(btn_reset_roi)
        form_roi.addRow(roi_btns)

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
        grp_bg = QGroupBox("Channel && Background Correction")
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
        self.cmb_bg.currentIndexChanged.connect(self._on_conditional_param_changed)
        fb.addRow("Background:", self.cmb_bg)

        self.spn_bg_radius = self._make_int_spin(5, 301, 51, " px", step=2)
        self.spn_bg_radius.setToolTip("Set larger than your largest sphere diameter (2x-3x max diameter).")
        fb.addRow("Background radius:", self.spn_bg_radius)
        vbox.addWidget(grp_bg)

        # Group 2: Contrast & Gamma
        grp_con = QGroupBox("Contrast Stretch, Gamma && CLAHE")
        fc = QFormLayout(grp_con)

        self.chk_stretch = QCheckBox("Percentile contrast stretching")
        self.chk_stretch.setToolTip(
            "Linearly stretches intensities between low and high percentiles (great for low-contrast or 16-bit images)."
        )
        self.chk_stretch.stateChanged.connect(self._on_conditional_param_changed)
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
        self.chk_clahe.stateChanged.connect(self._on_conditional_param_changed)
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
        grp_den = QGroupBox("Denoising && Edge Sharpening")
        fd = QFormLayout(grp_den)

        self.cmb_blur = QComboBox()
        self.cmb_blur.addItem("Median (recommended)", "median")
        self.cmb_blur.addItem("Gaussian", "gaussian")
        self.cmb_blur.addItem("Bilateral (edge-preserving, SEM/TEM)", "bilateral")
        self.cmb_blur.addItem("None (tiny particles)", "none")
        self.cmb_blur.currentIndexChanged.connect(self._on_conditional_param_changed)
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
        self.chk_unsharp.stateChanged.connect(self._on_conditional_param_changed)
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

        grp_engine = QGroupBox("Detection Engine && Size Bounds")
        form_e = QFormLayout(grp_engine)

        self.cmb_detector = QComboBox()
        self.cmb_detector.addItem("Circular Hough ALT (sub-pixel)", "hough")
        self.cmb_detector.addItem("EDCircles (a-contrario NFA — SEM/OM)", "edcircles")
        self.cmb_detector.addItem("Watershed v2 (Otsu/Sauvola + H-maxima + Taubin)", "watershed")
        self.cmb_detector.currentIndexChanged.connect(self._on_detector_changed)
        form_e.addRow("Algorithm:", self.cmb_detector)

        self.spn_min_r = self._make_int_spin(1, 500, 3, " px")
        self.spn_max_r = self._make_int_spin(0, 1000, 70, " px")
        self.spn_max_r.setToolTip("0 = no upper radius limit.")
        form_e.addRow("Min radius:", self.spn_min_r)
        form_e.addRow("Max radius:", self.spn_max_r)
        vbox.addWidget(grp_engine)

        # Engine-specific stack: Hough ALT / EDCircles / Watershed v2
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

        # Page 1: EDCircles (OpenCV ximgproc EdgeDrawing + NFA)
        grp_ed = QGroupBox("EDCircles (NFA) Parameters")
        fed = QFormLayout(grp_ed)

        self.chk_ed_pf = QCheckBox("Parameter-Free mode (auto gradient thresholds)")
        self.chk_ed_pf.setChecked(False)
        self.chk_ed_pf.setToolTip(
            "Automatically estimates EdgeDrawing gradient & anchor thresholds (may be stricter on noisy SEM images)."
        )
        self.chk_ed_pf.stateChanged.connect(self._on_ed_pf_toggled)
        fed.addRow(self.chk_ed_pf)

        self.spn_ed_grad = self._make_int_spin(1, 200, 20)
        self.spn_ed_grad.setToolTip(
            "EdgeDrawing gradient magnitude threshold (lower = more sensitive to faint edges)."
        )
        fed.addRow("Gradient threshold:", self.spn_ed_grad)

        self.spn_ed_anchor = self._make_int_spin(0, 100, 4)
        self.spn_ed_anchor.setToolTip(
            "EdgeDrawing anchor peak threshold (controls edge chain starting points)."
        )
        fed.addRow("Anchor threshold:", self.spn_ed_anchor)

        self.chk_ed_nfa = QCheckBox("Helmholtz NFA validation (reject false alarms)")
        self.chk_ed_nfa.setChecked(True)
        self.chk_ed_nfa.setToolTip(
            "Statistically validates each candidate arc against background noise using the Helmholtz principle."
        )
        self.chk_ed_nfa.stateChanged.connect(self._schedule_recompute)
        fed.addRow(self.chk_ed_nfa)

        self.spn_ed_aspect = QDoubleSpinBox()
        self.spn_ed_aspect.setRange(0.30, 1.00)
        self.spn_ed_aspect.setDecimals(2)
        self.spn_ed_aspect.setSingleStep(0.02)
        self.spn_ed_aspect.setValue(0.78)
        self.spn_ed_aspect.setToolTip(
            "Minimum minor/major axis ratio (b/a) to accept near-circular ellipses as spheres."
        )
        self.spn_ed_aspect.valueChanged.connect(self._schedule_recompute)
        fed.addRow("Min aspect ratio (b/a):", self.spn_ed_aspect)

        self.detector_stack.addWidget(grp_ed)

        # Page 2: Watershed v2
        grp_ws = QGroupBox("Watershed v2 Parameters")
        fw = QFormLayout(grp_ws)

        self.cmb_ws_thresh = QComboBox()
        self.cmb_ws_thresh.addItem("Automatic Otsu", "otsu")
        self.cmb_ws_thresh.addItem("Sauvola local (handles shading)", "sauvola")
        self.cmb_ws_thresh.addItem("Adaptive Gaussian", "adaptive")
        self.cmb_ws_thresh.addItem("Manual threshold", "manual")
        self.cmb_ws_thresh.currentIndexChanged.connect(self._on_conditional_param_changed)
        fw.addRow("Thresholding:", self.cmb_ws_thresh)

        self.chk_ws_dark = QCheckBox("Dark objects on bright background")
        self.chk_ws_dark.setChecked(True)
        self.chk_ws_dark.stateChanged.connect(self._schedule_recompute)
        fw.addRow(self.chk_ws_dark)

        self.spn_ws_sauvola_win = self._make_int_spin(3, 251, 51, " px", step=2)
        self.spn_ws_sauvola_win.setToolTip(
            "Local window size for Sauvola thresholding (set ~2x-3x typical sphere diameter)."
        )
        fw.addRow("Sauvola window:", self.spn_ws_sauvola_win)

        self.spn_ws_sauvola_k = QDoubleSpinBox()
        self.spn_ws_sauvola_k.setRange(0.01, 1.00)
        self.spn_ws_sauvola_k.setDecimals(2)
        self.spn_ws_sauvola_k.setSingleStep(0.02)
        self.spn_ws_sauvola_k.setValue(0.15)
        self.spn_ws_sauvola_k.setToolTip(
            "Sauvola sensitivity parameter k (typical: 0.10-0.25)."
        )
        self.spn_ws_sauvola_k.valueChanged.connect(self._schedule_recompute)
        fw.addRow("Sauvola k:", self.spn_ws_sauvola_k)

        self.spn_ws_manual = self._make_int_spin(0, 255, 128)
        fw.addRow("Manual threshold (0-255):", self.spn_ws_manual)

        self.spn_ws_block = self._make_int_spin(3, 251, 51, " px", step=2)
        fw.addRow("Adaptive block size:", self.spn_ws_block)

        self.spn_ws_c = QDoubleSpinBox()
        self.spn_ws_c.setRange(-50.0, 50.0)
        self.spn_ws_c.setValue(5.0)
        self.spn_ws_c.valueChanged.connect(self._schedule_recompute)
        fw.addRow("Adaptive offset C:", self.spn_ws_c)

        self.chk_ws_hmax = QCheckBox("H-maxima prominence seeds (anti-oversegmentation)")
        self.chk_ws_hmax.setChecked(True)
        self.chk_ws_hmax.setToolTip(
            "Uses smoothed EDT + H-maxima prominence instead of fixed pixel peak distance."
        )
        self.chk_ws_hmax.stateChanged.connect(self._on_conditional_param_changed)
        fw.addRow(self.chk_ws_hmax)

        self.spn_ws_hrel = QDoubleSpinBox()
        self.spn_ws_hrel.setRange(0.05, 1.50)
        self.spn_ws_hrel.setDecimals(2)
        self.spn_ws_hrel.setSingleStep(0.05)
        self.spn_ws_hrel.setValue(0.25)
        self.spn_ws_hrel.setToolTip(
            "Relative H-maxima height h = max(1.5, min_radius * h_rel). Higher = fewer splits."
        )
        self.spn_ws_hrel.valueChanged.connect(self._schedule_recompute)
        fw.addRow("H-maxima prominence:", self.spn_ws_hrel)

        self.spn_ws_mindist = self._make_int_spin(1, 200, 10, " px")
        self.spn_ws_mindist.setToolTip("Used when H-maxima is unchecked.")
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

        self.chk_ws_taubin = QCheckBox("Taubin algebraic arc fit (occluded spheres)")
        self.chk_ws_taubin.setChecked(True)
        self.chk_ws_taubin.setToolTip(
            "Fits an exact circle on each particle's un-occluded outer boundary arc to avoid underestimation on touching spheres."
        )
        self.chk_ws_taubin.stateChanged.connect(self._schedule_recompute)
        fw.addRow(self.chk_ws_taubin)

        self.detector_stack.addWidget(grp_ws)
        vbox.addWidget(self.detector_stack)

        # Shared post-filtering & sub-pixel refinement
        grp_post = QGroupBox("Post-Filtering && Sub-Pixel Refinement")
        fp = QFormLayout(grp_post)

        self.chk_radial_ref = QCheckBox("Sub-pixel radial edge refinement")
        self.chk_radial_ref.setChecked(False)
        self.chk_radial_ref.setToolTip(
            "Snaps each detected radius to the sub-pixel outward radial gradient peak (recommended for brightfield OM droplets with dark halo/Becke rings)."
        )
        self.chk_radial_ref.stateChanged.connect(self._on_conditional_param_changed)
        fp.addRow(self.chk_radial_ref)

        self.spn_radial_search = QDoubleSpinBox()
        self.spn_radial_search.setRange(0.5, 8.0)
        self.spn_radial_search.setDecimals(1)
        self.spn_radial_search.setSingleStep(0.5)
        self.spn_radial_search.setValue(2.5)
        self.spn_radial_search.setSuffix(" px")
        self.spn_radial_search.setToolTip("Radial search half-window (±px) around initial radius.")
        self.spn_radial_search.valueChanged.connect(self._schedule_recompute)
        fp.addRow("Refinement window (±):", self.spn_radial_search)

        self.chk_exclude_border = QCheckBox("Exclude spheres touching image borders")
        self.chk_exclude_border.setChecked(True)
        self.chk_exclude_border.stateChanged.connect(self._on_conditional_param_changed)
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

        grp_met = QGroupBox("Distribution && KDE")
        fm = QFormLayout(grp_met)
        fm.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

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
        self.cmb_bw.addItem("ISJ — Sheather-Jones (multimodal)", "ISJ")
        self.cmb_bw.currentIndexChanged.connect(self._redraw_distribution_only)
        fm.addRow("KDE bandwidth:", self.cmb_bw)

        self.cmb_kde_bound = QComboBox()
        self.cmb_kde_bound.addItem("Log-space (d > 0, rec.)", "log")
        self.cmb_kde_bound.addItem("Zero reflection (d ≥ 0)", "reflect")
        self.cmb_kde_bound.addItem("Standard (unbounded)", "none")
        self.cmb_kde_bound.currentIndexChanged.connect(self._redraw_distribution_only)
        fm.addRow("KDE boundary:", self.cmb_kde_bound)

        self.chk_miles_lantuejoul = QCheckBox("ISO 13322-1 Miles-Lantuéjoul")
        self.chk_miles_lantuejoul.setChecked(False)
        self.chk_miles_lantuejoul.setToolTip(
            "ISO 13322-1 Miles-Lantuéjoul border correction: weights each valid sphere by "
            "W·H / ((W - d)(H - d)) to correct border-exclusion sampling bias against large spheres "
            "(active when border exclusion is enabled)."
        )
        self.chk_miles_lantuejoul.stateChanged.connect(self._redraw_distribution_only)
        fm.addRow(self.chk_miles_lantuejoul)

        self.spn_min_sample = QSpinBox()
        self.spn_min_sample.setRange(10, 5000)
        self.spn_min_sample.setValue(200)
        self.spn_min_sample.setSuffix(" obj.")
        self.spn_min_sample.setToolTip(
            "Display a statistical warning when particle count N falls below this threshold."
        )
        self.spn_min_sample.valueChanged.connect(self._redraw_distribution_only)
        fm.addRow("Min sample N:", self.spn_min_sample)

        vbox.addWidget(grp_met)

        # Distribution plot visual styling (font size, curve colors, legend & metrics box placement)
        grp_pstyle = QGroupBox("Distribution Plot Style")
        fps = QFormLayout(grp_pstyle)
        fps.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.spn_plot_font = QDoubleSpinBox()
        self.spn_plot_font.setRange(6.0, 20.0)
        self.spn_plot_font.setDecimals(1)
        self.spn_plot_font.setSingleStep(0.5)
        self.spn_plot_font.setValue(10.0)
        self.spn_plot_font.setSuffix(" pt")
        self.spn_plot_font.setToolTip(
            "Base font size for distribution axes, ticks, legend, and metrics box."
        )
        self.spn_plot_font.valueChanged.connect(self._redraw_distribution_only)
        fps.addRow("Text size:", self.spn_plot_font)

        color_row = QHBoxLayout()
        self.btn_color_num = QPushButton("Number")
        self.btn_color_num.setProperty("swatch", True)
        self.btn_color_num.setToolTip("Histogram and KDE color for the Number distribution.")
        self.btn_color_num.clicked.connect(lambda: self._pick_plot_color("number"))
        self.btn_color_vol = QPushButton("Volume")
        self.btn_color_vol.setProperty("swatch", True)
        self.btn_color_vol.setToolTip("Histogram and KDE color for the Volume (d³) distribution.")
        self.btn_color_vol.clicked.connect(lambda: self._pick_plot_color("volume"))
        self._refresh_plot_color_buttons()
        color_row.addWidget(self.btn_color_num)
        color_row.addWidget(self.btn_color_vol)
        fps.addRow("Curve colors:", color_row)

        self.cmb_legend_loc = QComboBox()
        self.cmb_legend_loc.addItem("Upper left", "upper left")
        self.cmb_legend_loc.addItem("Upper right", "upper right")
        self.cmb_legend_loc.addItem("Lower right", "lower right")
        self.cmb_legend_loc.addItem("Lower left", "lower left")
        self.cmb_legend_loc.addItem("Best (auto)", "best")
        self.cmb_legend_loc.addItem("Hidden", "none")
        self.cmb_legend_loc.currentIndexChanged.connect(self._redraw_distribution_only)
        fps.addRow("Legend position:", self.cmb_legend_loc)

        self.cmb_metrics_loc = QComboBox()
        self.cmb_metrics_loc.addItem("Upper right", "upper right")
        self.cmb_metrics_loc.addItem("Upper left", "upper left")
        self.cmb_metrics_loc.addItem("Lower right", "lower right")
        self.cmb_metrics_loc.addItem("Lower left", "lower left")
        self.cmb_metrics_loc.addItem("Hidden", "none")
        self.cmb_metrics_loc.currentIndexChanged.connect(self._redraw_distribution_only)
        fps.addRow("Metrics box:", self.cmb_metrics_loc)

        btn_reset_pstyle = QPushButton("Reset Plot Style")
        btn_reset_pstyle.clicked.connect(self._reset_plot_style)
        fps.addRow(btn_reset_pstyle)

        vbox.addWidget(grp_pstyle)
        vbox.addStretch(1)
        return w

    # --- Main Tab 1: Visual Analysis ---
    def _build_visual_tab(self) -> QWidget:
        w = QWidget()
        vbox = QVBoxLayout(w)
        vbox.setContentsMargins(6, 6, 6, 6)
        vbox.setSpacing(6)

        # Interactive image editing toolbar (segmented pill group)
        edit_bar = QHBoxLayout()
        edit_bar.setSpacing(8)
        pill_frame = QFrame(self)
        pill_frame.setObjectName("modePillContainer")
        pill_layout = QHBoxLayout(pill_frame)
        pill_layout.setContentsMargins(3, 3, 3, 3)
        pill_layout.setSpacing(3)

        self.btn_mode_view = QPushButton("Navigate")
        self.btn_mode_view.setToolTip("Navigate mode: zoom or pan the micrograph.")
        self.btn_mode_calib = QPushButton("Calibrate")
        self.btn_mode_calib.setToolTip("Calibrate spatial scale by clicking 2 endpoints of a scale bar.")
        self.btn_mode_crop = QPushButton("Crop ROI")
        self.btn_mode_crop.setToolTip("Drag the 4 side bars on the full image to crop the active ROI.")
        self.btn_mode_del = QPushButton("Delete")
        self.btn_mode_del.setToolTip("Click near any false positive circle to remove it.")
        self.btn_mode_add = QPushButton("Add Sphere")
        self.btn_mode_add.setToolTip("Click at a sphere center and drag outward to add it manually.")

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        for btn, mode in [
            (self.btn_mode_view, "view"),
            (self.btn_mode_calib, "calibrate"),
            (self.btn_mode_crop, "crop"),
            (self.btn_mode_del, "delete"),
            (self.btn_mode_add, "add"),
        ]:
            btn.setCheckable(True)
            btn.setProperty("segmented", True)
            self.mode_group.addButton(btn)
            btn.clicked.connect(lambda _checked=False, m=mode: self._set_canvas_mode(m))
            pill_layout.addWidget(btn)
        self.btn_mode_view.setChecked(True)
        edit_bar.addWidget(pill_frame)

        self.btn_reset_edits = QPushButton("Reset Edits")
        self.btn_reset_edits.setObjectName("ghostBtn")
        self.btn_reset_edits.setToolTip("Discard manual additions/deletions and re-run detection.")
        self.btn_reset_edits.clicked.connect(self.run_analysis)
        edit_bar.addWidget(self.btn_reset_edits)

        self.btn_apply_crop = QPushButton("Apply Crop")
        self.btn_apply_crop.setObjectName("primaryBtn")
        self.btn_apply_crop.setToolTip("Apply the 4 crop bars and re-run detection (Enter).")
        self.btn_apply_crop.setVisible(False)
        self.btn_apply_crop.clicked.connect(self._apply_crop_mode)
        edit_bar.addWidget(self.btn_apply_crop)

        self.btn_cancel_crop = QPushButton("Cancel")
        self.btn_cancel_crop.setObjectName("ghostBtn")
        self.btn_cancel_crop.setToolTip("Discard crop bar changes and restore previous ROI (Esc).")
        self.btn_cancel_crop.setVisible(False)
        self.btn_cancel_crop.clicked.connect(self._cancel_crop_mode)
        edit_bar.addWidget(self.btn_cancel_crop)
        edit_bar.addStretch(1)

        self.lbl_mode_hint = QLabel("Navigate mode  •  Press Space to toggle circles")
        self.lbl_mode_hint.setObjectName("modeHint")
        edit_bar.addWidget(self.lbl_mode_hint)
        vbox.addLayout(edit_bar)

        # Circle overlay style strip (neutral swatch buttons + sleek slider)
        style_frame = QFrame(self)
        style_frame.setObjectName("styleStrip")
        style_bar = QHBoxLayout(style_frame)
        style_bar.setContentsMargins(8, 3, 8, 3)
        style_bar.setSpacing(8)
        lbl_style = QLabel("Overlay:")
        lbl_style.setStyleSheet("font-weight: 600;")
        style_bar.addWidget(lbl_style)

        self.btn_color_valid = QPushButton("Valid")
        self.btn_color_valid.setProperty("swatch", True)
        self.btn_color_valid.setToolTip("Outline color for valid detected spheres.")
        self.btn_color_valid.clicked.connect(lambda: self._pick_circle_color("valid"))
        style_bar.addWidget(self.btn_color_valid)

        self.btn_color_border = QPushButton("Border")
        self.btn_color_border.setProperty("swatch", True)
        self.btn_color_border.setToolTip("Dashed outline color for border-excluded spheres.")
        self.btn_color_border.clicked.connect(lambda: self._pick_circle_color("border"))
        style_bar.addWidget(self.btn_color_border)

        self.btn_color_manual = QPushButton("Manual")
        self.btn_color_manual.setProperty("swatch", True)
        self.btn_color_manual.setToolTip("Outline color for manually added spheres.")
        self.btn_color_manual.clicked.connect(lambda: self._pick_circle_color("manual"))
        style_bar.addWidget(self.btn_color_manual)

        self._refresh_color_buttons()

        style_bar.addWidget(QLabel("Opacity:"))
        self.sld_circle_alpha = QSlider(Qt.Orientation.Horizontal)
        self.sld_circle_alpha.setRange(5, 100)
        self.sld_circle_alpha.setValue(88)
        self.sld_circle_alpha.setFixedWidth(90)
        self.sld_circle_alpha.setToolTip("Circle stroke opacity (5% to 100%).")
        self.sld_circle_alpha.valueChanged.connect(self._on_alpha_slider_changed)
        style_bar.addWidget(self.sld_circle_alpha)

        self.spn_circle_alpha = QDoubleSpinBox()
        self.spn_circle_alpha.setRange(0.05, 1.00)
        self.spn_circle_alpha.setDecimals(2)
        self.spn_circle_alpha.setSingleStep(0.05)
        self.spn_circle_alpha.setValue(0.88)
        self.spn_circle_alpha.setFixedWidth(74)
        self.spn_circle_alpha.valueChanged.connect(self._on_alpha_spin_changed)
        style_bar.addWidget(self.spn_circle_alpha)

        style_bar.addWidget(QLabel("Width:"))
        self.spn_circle_lw = QDoubleSpinBox()
        self.spn_circle_lw.setRange(0.3, 8.0)
        self.spn_circle_lw.setDecimals(1)
        self.spn_circle_lw.setSingleStep(0.2)
        self.spn_circle_lw.setValue(1.5)
        self.spn_circle_lw.setSuffix(" pt")
        self.spn_circle_lw.setFixedWidth(82)
        self.spn_circle_lw.setToolTip("Circle outline thickness in points.")
        self.spn_circle_lw.valueChanged.connect(self._schedule_style_update)
        style_bar.addWidget(self.spn_circle_lw)

        self.chk_show_circles = QCheckBox("Circles")
        self.chk_show_circles.setChecked(True)
        self.chk_show_circles.setToolTip("Show or hide detected sphere circle outlines (shortcut: Space).")
        self.chk_show_circles.stateChanged.connect(self._apply_circle_style_fast)
        style_bar.addWidget(self.chk_show_circles)

        self.chk_show_centers = QCheckBox("Centers (+)")
        self.chk_show_centers.setChecked(True)
        self.chk_show_centers.setToolTip("Show or hide center crosshairs on each sphere.")
        self.chk_show_centers.stateChanged.connect(self._apply_circle_style_fast)
        style_bar.addWidget(self.chk_show_centers)

        self.btn_reset_style = QPushButton("Reset")
        self.btn_reset_style.setObjectName("ghostBtn")
        self.btn_reset_style.setToolTip("Restore default circle colors, opacity, and linewidth.")
        self.btn_reset_style.clicked.connect(self._reset_circle_style)
        style_bar.addWidget(self.btn_reset_style)
        style_bar.addStretch(1)
        vbox.addWidget(style_frame)

        # Warning banner (low N or analysis warnings)
        self.lbl_warning = QLabel("")
        self.lbl_warning.setObjectName("warningBanner")
        self.lbl_warning.setWordWrap(True)
        self.lbl_warning.setVisible(False)
        vbox.addWidget(self.lbl_warning)

        # Centered filename header above both plots
        self.lbl_visual_filename = QLabel("No image loaded")
        self.lbl_visual_filename.setObjectName("visualFilename")
        self.lbl_visual_filename.setAlignment(Qt.AlignmentFlag.AlignCenter)
        vbox.addWidget(self.lbl_visual_filename)

        # Stacked view: Page 0 = Welcome / Dropzone Empty State, Page 1 = Live Analysis Splitter
        self.visual_stack = QStackedWidget(self)
        self.visual_stack.addWidget(self._build_welcome_panel())

        # Splitter: Annotated Image + QC Table | Size Distribution (top-aligned)
        self._vis_splitter = QSplitter(Qt.Orientation.Horizontal)

        self._left_vis = QWidget(self)
        self._left_vis.installEventFilter(self)
        left_vis_layout = QVBoxLayout(self._left_vis)
        left_vis_layout.setContentsMargins(0, 0, 0, 0)
        left_vis_layout.setSpacing(0)

        self.image_canvas = InteractiveImageCanvas(self)
        self.image_canvas.calibration_point_added.connect(self._on_calib_points_changed)
        self.image_canvas.calibration_completed.connect(self._on_calibration_completed)
        self.image_canvas.crop_margins_changed.connect(self._on_crop_margins_changed)
        self.image_canvas.delete_particle_requested.connect(self._on_delete_particle)
        self.image_canvas.add_particle_requested.connect(self._on_add_particle)
        left_vis_layout.addWidget(self.image_canvas, stretch=0)

        # Compact Detection & Quality Control table snapped directly below & centered with the image
        self._qc_row_widget = QWidget(self)
        self._qc_row_layout = QHBoxLayout(self._qc_row_widget)
        self._qc_row_layout.setContentsMargins(0, 0, 0, 0)
        self._qc_row_layout.setSpacing(0)

        self.tbl_visual_qc = QTableWidget(2, 5, self)
        qc_headers = [
            ("Valid Spheres (N)", "Spheres included in size distribution statistics."),
            ("Border Excluded", "Spheres clipped by the ROI border and excluded from statistics."),
            ("Alignment (A)", "Mean radial gradient alignment along circle perimeters (0 to 1; higher = better edge fit)."),
            ("Coverage (C)", "Mean fraction of circle perimeter supported by real edges above noise (0 to 1)."),
            ("Quality Score (Q)", "Composite quality score combining count, A, C, and SNR while penalizing false positives."),
        ]
        for col_i, (label, tip) in enumerate(qc_headers):
            h_item = QTableWidgetItem(label)
            h_item.setToolTip(tip)
            self.tbl_visual_qc.setHorizontalHeaderItem(col_i, h_item)
        self.tbl_visual_qc.setVerticalHeaderLabels(["Current", "Previous"])
        self.tbl_visual_qc.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_visual_qc.horizontalHeader().setFixedHeight(26)
        self.tbl_visual_qc.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.tbl_visual_qc.verticalHeader().setDefaultSectionSize(26)
        self.tbl_visual_qc.verticalHeader().setFixedWidth(68)
        self.tbl_visual_qc.setFixedHeight(84)
        self.tbl_visual_qc.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tbl_visual_qc.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tbl_visual_qc.setAlternatingRowColors(True)
        self.tbl_visual_qc.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_visual_qc.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._set_visual_qc_rows(["—"] * 5, ["—"] * 5)
        self._qc_row_layout.addWidget(self.tbl_visual_qc)
        left_vis_layout.addWidget(self._qc_row_widget, stretch=0)
        left_vis_layout.addStretch(1)

        self.dist_canvas = PlotCanvas(self, top_margin=0.98)

        self._vis_splitter.addWidget(self._left_vis)
        self._vis_splitter.addWidget(self.dist_canvas)
        self._vis_splitter.setSizes([560, 500])
        self._vis_splitter.splitterMoved.connect(lambda *_: self._update_image_canvas_height())
        self.visual_stack.addWidget(self._vis_splitter)
        self.visual_stack.setCurrentIndex(0)
        vbox.addWidget(self.visual_stack, stretch=1)

        # Compact live summary banner
        self.lbl_summary = QLabel("Open an image (Ctrl+O) or drop a micrograph to start the analysis.")
        self.lbl_summary.setObjectName("summaryBanner")
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        vbox.addWidget(self.lbl_summary)

        return w

    def _build_welcome_panel(self) -> QWidget:
        """Polished empty-state welcome & drag-and-drop card shown before opening an image."""
        page = QWidget(self)
        outer = QVBoxLayout(page)
        outer.addStretch(1)

        row = QHBoxLayout()
        row.addStretch(1)

        card = QFrame(page)
        card.setObjectName("welcomeCard")
        card.setMaximumWidth(520)
        cv_l = QVBoxLayout(card)
        cv_l.setSpacing(12)
        cv_l.setAlignment(Qt.AlignmentFlag.AlignCenter)

        logo_path = get_asset_path("pysphero_logo.png")
        if logo_path.exists():
            pm = QPixmap(str(logo_path)).scaled(
                84, 84, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            lbl_logo = QLabel()
            lbl_logo.setPixmap(pm)
            lbl_logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cv_l.addWidget(lbl_logo)

        lbl_title = QLabel(f"PySphero v{__version__}")
        lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_title.setStyleSheet("font-size: 16pt; font-weight: 700;")
        cv_l.addWidget(lbl_title)

        lbl_sub = QLabel(
            "Drag & drop any optical, SEM, or TEM micrograph (or a saved JSON profile) "
            "anywhere in this window, or open an image to begin."
        )
        lbl_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_sub.setWordWrap(True)
        lbl_sub.setObjectName("modeHint")
        cv_l.addWidget(lbl_sub)

        btn_open_big = QPushButton("Open Micrograph…  (Ctrl+O)")
        btn_open_big.setObjectName("primaryBtn")
        btn_open_big.setMinimumHeight(34)
        btn_open_big.clicked.connect(self.open_image_dialog)
        cv_l.addWidget(btn_open_big)

        # Quick-launch buttons for bundled real example micrographs (if present)
        examples_dir = Path(__file__).resolve().parent.parent.parent / "examples"
        om_ex = examples_dir / "OM_emulsion_droplets.bmp"
        sem_ex = examples_dir / "SEM_capsules.png"
        if om_ex.exists() or sem_ex.exists():
            ex_row = QHBoxLayout()
            ex_row.setSpacing(8)
            if om_ex.exists():
                b_om = QPushButton("Try OM Example")
                b_om.setToolTip("Load examples/OM_emulsion_droplets.bmp")
                b_om.clicked.connect(lambda: self.load_image_from_path(om_ex))
                ex_row.addWidget(b_om)
            if sem_ex.exists():
                b_sem = QPushButton("Try SEM Example")
                b_sem.setToolTip("Load examples/SEM_capsules.png")
                b_sem.clicked.connect(lambda: self.load_image_from_path(sem_ex))
                ex_row.addWidget(b_sem)
            cv_l.addLayout(ex_row)

        lbl_keys = QLabel(
            "Shortcuts:  Ctrl+O Open  •  Ctrl+T Auto-Tune  •  Space Toggle Circles  •  ← / → Navigate"
        )
        lbl_keys.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_keys.setStyleSheet("font-size: 8pt; opacity: 0.8;")
        cv_l.addWidget(lbl_keys)

        row.addWidget(card)
        row.addStretch(1)
        outer.addLayout(row)
        outer.addStretch(1)
        return page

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
        self.btn_choose_batch_dir = QPushButton("Select Image Folder…")
        self.btn_choose_batch_dir.clicked.connect(self.choose_batch_folder)
        top_bar.addWidget(self.btn_choose_batch_dir)

        self.chk_batch_recursive = QCheckBox("Include subfolders")
        self.chk_batch_recursive.stateChanged.connect(self._refresh_batch_file_list)
        top_bar.addWidget(self.chk_batch_recursive)

        self.lbl_batch_folder = QLabel("No folder selected")
        self.lbl_batch_folder.setStyleSheet("font-weight: 600;")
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
        lbl_hint.setObjectName("modeHint")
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

    def _current_scale_nm_per_px(self) -> float:
        u = get_unit_spec(self._active_unit)
        return float(self.spn_scale.value()) * float(u["nm_per_unit"])

    def _configure_scale_spin_for_unit(
        self, unit: str, scale_nm_per_px: float | None = None
    ) -> None:
        u = get_unit_spec(unit)
        nm_val = (
            float(scale_nm_per_px)
            if scale_nm_per_px is not None
            else self._current_scale_nm_per_px()
        )
        self.spn_scale.blockSignals(True)
        self.spn_scale.setDecimals(int(u["scale_decimals"]))
        self.spn_scale.setRange(10.0 ** (-int(u["scale_decimals"])), float(u["scale_max"]))
        self.spn_scale.setSingleStep(float(u["scale_step"]))
        self.spn_scale.setSuffix(f" {u['symbol']}/px")
        self.spn_scale.setValue(nm_val / float(u["nm_per_unit"]))
        self.spn_scale.blockSignals(False)

    def _on_unit_changed(self) -> None:
        new_unit = str(self.cmb_unit.currentData() or "um")
        if new_unit == self._active_unit:
            return
        nm_val = self._current_scale_nm_per_px()
        self._active_unit = new_unit
        self._configure_scale_spin_for_unit(new_unit, scale_nm_per_px=nm_val)
        self._refresh_presets_combo()
        self._refresh_metadata_scale_label()
        if not self._suppress_signals and self._current_result is not None:
            self._redraw_distribution_only()

    def _refresh_metadata_scale_label(self) -> None:
        if self._metadata_scale is not None:
            u = get_unit_spec(self._active_unit)
            val_u = self._metadata_scale / float(u["nm_per_unit"])
            dec = int(u["scale_decimals"])
            self.lbl_meta_scale.setText(
                f"Detected: {val_u:.{dec}f} {u['symbol']}/px ({self._metadata_info})"
            )
            self.lbl_meta_scale.setStyleSheet("color: #1b5e20; font-size: 11px; font-weight: bold;")
            self.btn_apply_meta.setEnabled(True)
        elif self._image_path is not None:
            self.lbl_meta_scale.setText("Metadata: no TIFF/EXIF scale found")
            self.lbl_meta_scale.setStyleSheet("color: #546e7a; font-size: 11px;")
            self.btn_apply_meta.setEnabled(False)

    def collect_params(self) -> DetectionParams:
        return DetectionParams(
            scale_nm_per_px=self._current_scale_nm_per_px(),
            display_unit=self._active_unit,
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
            ed_pf_mode=bool(self.chk_ed_pf.isChecked()),
            ed_gradient_threshold=int(self.spn_ed_grad.value()),
            ed_anchor_threshold=int(self.spn_ed_anchor.value()),
            ed_nfa_validation=bool(self.chk_ed_nfa.isChecked()),
            ed_min_aspect_ratio=float(self.spn_ed_aspect.value()),
            ws_threshold_method=str(self.cmb_ws_thresh.currentData()),
            ws_manual_threshold=int(self.spn_ws_manual.value()),
            ws_sauvola_window=int(self.spn_ws_sauvola_win.value()),
            ws_sauvola_k=float(self.spn_ws_sauvola_k.value()),
            ws_adaptive_block_size=int(self.spn_ws_block.value()),
            ws_adaptive_c=float(self.spn_ws_c.value()),
            ws_dark_objects=bool(self.chk_ws_dark.isChecked()),
            ws_use_h_maxima=bool(self.chk_ws_hmax.isChecked()),
            ws_h_rel=float(self.spn_ws_hrel.value()),
            ws_min_distance=int(self.spn_ws_mindist.value()),
            ws_min_circularity=float(self.spn_ws_circ.value()),
            ws_max_eccentricity=float(self.spn_ws_ecc.value()),
            ws_morph_open_radius=int(self.spn_ws_open.value()),
            ws_use_taubin_fit=bool(self.chk_ws_taubin.isChecked()),
            use_radial_refinement=bool(self.chk_radial_ref.isChecked()),
            radial_search_px=float(self.spn_radial_search.value()),
            exclude_border=bool(self.chk_exclude_border.isChecked()),
            border_margin_px=int(self.spn_border_margin.value()),
            min_contrast=float(self.spn_min_contrast.value()),
            nms_max_overlap=float(self.spn_nms.value()),
            dist_mode=str(self.cmb_dist_mode.currentData()),
            hist_bins=str(self.cmb_bins.currentData()),
            kde_bandwidth=str(self.cmb_bw.currentData()),
            kde_boundary=str(self.cmb_kde_bound.currentData()),
            use_miles_lantuejoul=bool(self.chk_miles_lantuejoul.isChecked()),
            min_sample_warning=int(self.spn_min_sample.value()),
            plot_font_size=float(self.spn_plot_font.value()),
            plot_number_color=self._plot_number_color,
            plot_volume_color=self._plot_volume_color,
            plot_legend_loc=str(self.cmb_legend_loc.currentData()),
            plot_metrics_loc=str(self.cmb_metrics_loc.currentData()),
            circle_color=self._circle_color,
            circle_border_color=self._circle_border_color,
            circle_manual_color=self._circle_manual_color,
            circle_alpha=float(self.spn_circle_alpha.value()),
            circle_linewidth=float(self.spn_circle_lw.value()),
            show_circles=bool(self.chk_show_circles.isChecked()),
            show_centers=bool(self.chk_show_centers.isChecked()),
        )

    def apply_params(self, p: DetectionParams) -> None:
        self._suppress_signals = True
        try:
            self._active_unit = p.display_unit if p.display_unit in {"nm", "um", "mm"} else "um"
            self._set_combo_data(self.cmb_unit, self._active_unit)
            self._configure_scale_spin_for_unit(self._active_unit, scale_nm_per_px=p.scale_nm_per_px)
            self._refresh_presets_combo()
            self._refresh_metadata_scale_label()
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
            det_idx = {"hough": 0, "edcircles": 1, "watershed": 2}.get(p.detector, 0)
            self.detector_stack.setCurrentIndex(det_idx)
            self.spn_dp.setValue(p.hough_dp)
            self.spn_min_dist.setValue(p.hough_min_dist)
            self.spn_param1.setValue(p.hough_param1)
            self.spn_param2.setValue(p.hough_param2)
            self.spn_min_r.setValue(p.min_radius_px)
            self.spn_max_r.setValue(p.max_radius_px)
            self.chk_ed_pf.setChecked(p.ed_pf_mode)
            self.spn_ed_grad.setValue(p.ed_gradient_threshold)
            self.spn_ed_anchor.setValue(p.ed_anchor_threshold)
            self.chk_ed_nfa.setChecked(p.ed_nfa_validation)
            self.spn_ed_aspect.setValue(p.ed_min_aspect_ratio)
            self._set_combo_data(self.cmb_ws_thresh, p.ws_threshold_method)
            self.spn_ws_manual.setValue(p.ws_manual_threshold)
            self.spn_ws_sauvola_win.setValue(p.ws_sauvola_window)
            self.spn_ws_sauvola_k.setValue(p.ws_sauvola_k)
            self.spn_ws_block.setValue(p.ws_adaptive_block_size)
            self.spn_ws_c.setValue(p.ws_adaptive_c)
            self.chk_ws_dark.setChecked(p.ws_dark_objects)
            self.chk_ws_hmax.setChecked(p.ws_use_h_maxima)
            self.spn_ws_hrel.setValue(p.ws_h_rel)
            self.spn_ws_mindist.setValue(p.ws_min_distance)
            self.spn_ws_circ.setValue(p.ws_min_circularity)
            self.spn_ws_ecc.setValue(p.ws_max_eccentricity)
            self.spn_ws_open.setValue(p.ws_morph_open_radius)
            self.chk_ws_taubin.setChecked(p.ws_use_taubin_fit)
            self.chk_radial_ref.setChecked(p.use_radial_refinement)
            self.spn_radial_search.setValue(p.radial_search_px)
            self.chk_exclude_border.setChecked(p.exclude_border)
            self.spn_border_margin.setValue(p.border_margin_px)
            self.spn_min_contrast.setValue(p.min_contrast)
            self.spn_nms.setValue(p.nms_max_overlap)
            self._set_combo_data(self.cmb_dist_mode, p.dist_mode)
            self._set_combo_data(self.cmb_bins, p.hist_bins)
            self._set_combo_data(self.cmb_bw, p.kde_bandwidth)
            self._set_combo_data(self.cmb_kde_bound, p.kde_boundary)
            self.chk_miles_lantuejoul.setChecked(p.use_miles_lantuejoul)
            self.spn_min_sample.setValue(p.min_sample_warning)
            self.spn_plot_font.setValue(float(p.plot_font_size))
            self._plot_number_color = str(p.plot_number_color)
            self._plot_volume_color = str(p.plot_volume_color)
            self._refresh_plot_color_buttons()
            self._set_combo_data(self.cmb_legend_loc, p.plot_legend_loc)
            self._set_combo_data(self.cmb_metrics_loc, p.plot_metrics_loc)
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
            self.chk_show_circles.setChecked(bool(p.show_circles))
            self.chk_show_centers.setChecked(bool(p.show_centers))
            self._refresh_conditional_controls()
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
        u = get_unit_spec(self._active_unit)
        sym = str(u["symbol"])
        nm_per_u = float(u["nm_per_unit"])
        dec = min(4, int(u["scale_decimals"]))
        self.cmb_presets.blockSignals(True)
        self.cmb_presets.clear()
        self.cmb_presets.addItem("— Custom —", None)
        for preset in self._presets:
            val_u = preset.nm_per_px / nm_per_u
            self.cmb_presets.addItem(f"{preset.name} ({val_u:.{dec}f} {sym}/px)", preset)
        self.cmb_presets.blockSignals(False)

    def _on_preset_selected(self, index: int) -> None:
        preset = self.cmb_presets.itemData(index)
        if isinstance(preset, ScalePreset):
            u = get_unit_spec(self._active_unit)
            self.spn_scale.setValue(preset.nm_per_px / float(u["nm_per_unit"]))

    def _save_current_as_preset(self) -> None:
        name, ok = QInputDialog.getText(
            self,
            "Save Calibration Preset",
            "Preset name (e.g., OM 20x, SEM 1000x, TEM 50kx):",
        )
        if not ok or not name.strip():
            return
        nm = self._current_scale_nm_per_px()
        u = get_unit_spec(self._active_unit)
        val_u = nm / float(u["nm_per_unit"])
        dec = min(4, int(u["scale_decimals"]))
        clean_name = name.strip()
        self._presets = [p for p in self._presets if p.name != clean_name]
        self._presets.append(ScalePreset(name=clean_name, nm_per_px=nm))
        save_presets(self._presets)
        self._refresh_presets_combo()
        self.cmb_presets.setCurrentIndex(self.cmb_presets.count() - 1)
        self.statusBar().showMessage(
            f"Saved preset '{clean_name}' ({val_u:.{dec}f} {u['symbol']}/px)."
        )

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
            u = get_unit_spec(self._active_unit)
            val_u = self._metadata_scale / float(u["nm_per_unit"])
            dec = int(u["scale_decimals"])
            self.spn_scale.setValue(val_u)
            self.statusBar().showMessage(
                f"Applied metadata scale: {val_u:.{dec}f} {u['symbol']}/px."
            )

    def _reset_roi(self) -> None:
        self._suppress_signals = True
        self.spn_crop_top.setValue(0)
        self.spn_crop_bottom.setValue(0)
        self.spn_crop_left.setValue(0)
        self.spn_crop_right.setValue(0)
        self._suppress_signals = False
        if self.image_canvas.mode == "crop" and self._image_rgb is not None:
            fh, fw = self._image_rgb.shape[:2]
            self.image_canvas.set_crop_overlay(fh, fw, 0, 0, 0, 0)
            self.statusBar().showMessage(f"Crop ROI reset to full image ({fw}×{fh} px).")
            return
        self.run_analysis()

    def _on_crop_spin_changed(self) -> None:
        if self._suppress_signals or self._image_rgb is None:
            return
        if self.image_canvas.mode == "crop":
            fh, fw = self._image_rgb.shape[:2]
            self.image_canvas.set_crop_overlay(
                fh,
                fw,
                int(self.spn_crop_top.value()),
                int(self.spn_crop_bottom.value()),
                int(self.spn_crop_left.value()),
                int(self.spn_crop_right.value()),
            )
            return
        self._schedule_recompute()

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
            self._refresh_conditional_controls()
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
        self._refresh_metadata_scale_label()

        h, w = img_rgb.shape[:2]
        self.lbl_current_file.setText(f"{path.name}  ({w}×{h} px)")
        self.lbl_visual_filename.setText(path.name)
        self.visual_stack.setCurrentIndex(1)
        self.btn_export.setEnabled(True)
        self.btn_autotune.setEnabled(True)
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
        det_idx = {"hough": 0, "edcircles": 1, "watershed": 2}.get(det, 0)
        self.detector_stack.setCurrentIndex(det_idx)
        self._schedule_recompute()

    @staticmethod
    def _set_field_enabled(widget: QWidget, enabled: bool) -> None:
        """Enable/disable a control along with its QFormLayout label (if any)."""
        widget.setEnabled(enabled)
        parent = widget.parentWidget()
        if parent is not None and isinstance(parent.layout(), QFormLayout):
            lbl = parent.layout().labelForField(widget)
            if lbl is not None:
                lbl.setEnabled(enabled)

    def _refresh_conditional_controls(self) -> None:
        """Automatically grey out conditional sub-parameters whose parent feature is inactive."""
        # Tab 2: Preprocessing
        bg_active = str(self.cmb_bg.currentData() or "none") != "none"
        self._set_field_enabled(self.spn_bg_radius, bg_active)

        stretch_active = bool(self.chk_stretch.isChecked())
        self._set_field_enabled(self.spn_stretch_lo, stretch_active)
        self._set_field_enabled(self.spn_stretch_hi, stretch_active)

        clahe_active = bool(self.chk_clahe.isChecked())
        self._set_field_enabled(self.spn_clahe_clip, clahe_active)
        self._set_field_enabled(self.spn_clahe_tile, clahe_active)

        blur_method = str(self.cmb_blur.currentData() or "none")
        self._set_field_enabled(self.spn_blur_k, blur_method != "none")
        bilat_active = blur_method == "bilateral"
        self._set_field_enabled(self.spn_bilat_color, bilat_active)
        self._set_field_enabled(self.spn_bilat_space, bilat_active)

        unsharp_active = bool(self.chk_unsharp.isChecked())
        self._set_field_enabled(self.spn_unsharp_r, unsharp_active)
        self._set_field_enabled(self.spn_unsharp_amt, unsharp_active)

        # Tab 3: Detection (EDCircles & Watershed v2)
        ed_manual = not bool(self.chk_ed_pf.isChecked())
        self._set_field_enabled(self.spn_ed_grad, ed_manual)
        self._set_field_enabled(self.spn_ed_anchor, ed_manual)

        ws_method = str(self.cmb_ws_thresh.currentData() or "otsu")
        self._set_field_enabled(self.spn_ws_sauvola_win, ws_method == "sauvola")
        self._set_field_enabled(self.spn_ws_sauvola_k, ws_method == "sauvola")
        self._set_field_enabled(self.spn_ws_manual, ws_method == "manual")
        self._set_field_enabled(self.spn_ws_block, ws_method == "adaptive")
        self._set_field_enabled(self.spn_ws_c, ws_method == "adaptive")

        ws_hmax = bool(self.chk_ws_hmax.isChecked())
        self._set_field_enabled(self.spn_ws_hrel, ws_hmax)
        self._set_field_enabled(self.spn_ws_mindist, not ws_hmax)

        # Tab 3: Post-filtering & Tab 4: Miles-Lantuéjoul border correction
        radial_active = bool(self.chk_radial_ref.isChecked())
        self._set_field_enabled(self.spn_radial_search, radial_active)

        border_active = bool(self.chk_exclude_border.isChecked())
        self._set_field_enabled(self.spn_border_margin, border_active)
        self._set_field_enabled(self.chk_miles_lantuejoul, border_active)

    def _on_conditional_param_changed(self) -> None:
        self._refresh_conditional_controls()
        self._schedule_recompute()

    def _on_ed_pf_toggled(self) -> None:
        self._on_conditional_param_changed()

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
            self._current_result.params.display_unit = params.display_unit
            self._current_result.params.dist_mode = params.dist_mode
            self._current_result.params.hist_bins = params.hist_bins
            self._current_result.params.kde_bandwidth = params.kde_bandwidth
            self._current_result.params.kde_boundary = params.kde_boundary
            self._current_result.params.use_miles_lantuejoul = params.use_miles_lantuejoul
            self._current_result.params.min_sample_warning = params.min_sample_warning
            self._current_result.params.plot_font_size = params.plot_font_size
            self._current_result.params.plot_number_color = params.plot_number_color
            self._current_result.params.plot_volume_color = params.plot_volume_color
            self._current_result.params.plot_legend_loc = params.plot_legend_loc
            self._current_result.params.plot_metrics_loc = params.plot_metrics_loc
            self._current_result.params.circle_color = params.circle_color
            self._current_result.params.circle_border_color = params.circle_border_color
            self._current_result.params.circle_manual_color = params.circle_manual_color
            self._current_result.params.circle_alpha = params.circle_alpha
            self._current_result.params.circle_linewidth = params.circle_linewidth
            self._current_result.params.show_circles = params.show_circles
            self._current_result.params.show_centers = params.show_centers
        return params

    def _redraw_image_only(self, preserve_view: bool = True) -> None:
        if self.image_canvas.mode == "crop" and self._image_rgb is not None:
            fh, fw = self._image_rgb.shape[:2]
            self._overlay_artists = draw_annotated_image(
                self.image_canvas.ax,
                self._image_rgb,
                [],
                exclude_border=False,
                title="",
                preserve_view=preserve_view,
            )
            self.image_canvas.ax.set_anchor("N")
            self.image_canvas.set_home_bounds(fw, fh, reset_history=not preserve_view)
            self.image_canvas.set_crop_overlay(
                fh,
                fw,
                int(self.spn_crop_top.value()),
                int(self.spn_crop_bottom.value()),
                int(self.spn_crop_left.value()),
                int(self.spn_crop_right.value()),
            )
            self._update_image_canvas_height()
            QTimer.singleShot(0, self._update_image_canvas_height)
            self.image_canvas.refresh()
            return

        if self._current_result is None or self._roi_rgb is None:
            return
        params = self._sync_display_params()
        preproc_to_show = self._gray_preproc if self.chk_show_preproc.isChecked() else None
        self._overlay_artists = draw_annotated_image(
            self.image_canvas.ax,
            self._roi_rgb,
            self._current_result.particles,
            exclude_border=self._current_result.params.exclude_border,
            title="",
            calibration_points=self.image_canvas.calib_points,
            show_preprocessed=preproc_to_show,
            circle_color=params.circle_color,
            circle_border_color=params.circle_border_color,
            circle_manual_color=params.circle_manual_color,
            circle_alpha=params.circle_alpha,
            circle_linewidth=params.circle_linewidth,
            show_circles=params.show_circles,
            show_centers=params.show_centers,
            preserve_view=preserve_view,
            dark_theme=self._dark_mode,
        )
        # Pin image top flush with distribution plot top & snap QC table directly below image
        self.image_canvas.ax.set_anchor("N")
        roi_h, roi_w = self._roi_rgb.shape[:2]
        self.image_canvas.set_home_bounds(roi_w, roi_h, reset_history=not preserve_view)
        self._update_image_canvas_height()
        QTimer.singleShot(0, self._update_image_canvas_height)
        self.image_canvas.refresh()

    def _update_image_canvas_height(self) -> None:
        """Size image_canvas tightly to the micrograph's aspect ratio and center the QC table directly below it."""
        display_img = (
            self._image_rgb
            if (self.image_canvas.mode == "crop" and self._image_rgb is not None)
            else self._roi_rgb
        )
        if display_img is None or not hasattr(self, "_left_vis"):
            return
        avail_w = self._left_vis.width()
        avail_h = self._left_vis.height()
        if avail_w < 80 or avail_h < 180:
            return
        roi_h, roi_w = display_img.shape[:2]
        if roi_w <= 0 or roi_h <= 0:
            return

        tb_h = max(24, self.image_canvas.toolbar.height() or self.image_canvas.toolbar.sizeHint().height())
        qc_h = self.tbl_visual_qc.height() or 84
        max_canvas_h = max(210, avail_h - qc_h - 2)

        # Axes horizontal span is [0.09, 0.98] -> width = 0.89 * avail_w, center = 0.535 * avail_w
        ax_w = 0.89 * float(avail_w)
        img_h_px = ax_w * (float(roi_h) / float(roi_w))
        bottom_margin = min(0.20, max(0.085, 38.0 / max(180.0, img_h_px + 40.0)))
        ax_h_frac = max(0.68, 0.98 - bottom_margin)
        ideal_fig_h = int(math.ceil(img_h_px / ax_h_frac))
        target_h = max(210, min(tb_h + ideal_fig_h, max_canvas_h))

        self.image_canvas.figure.subplots_adjust(
            left=0.09, right=0.98, top=0.98, bottom=bottom_margin
        )
        if abs(self.image_canvas.height() - target_h) > 2 or self.image_canvas.maximumHeight() != target_h:
            self.image_canvas.setFixedHeight(target_h)
            self.image_canvas.refresh()

        # Align & center the QC table horizontally with the rendered micrograph
        fig_h_actual = max(120.0, float(target_h - tb_h))
        ax_h_actual = ax_h_frac * fig_h_actual
        drawn_w = min(ax_w, ax_h_actual * (float(roi_w) / float(roi_h)))
        center_x = 0.535 * float(avail_w)
        tbl_w = min(float(avail_w) - 4.0, max(drawn_w, min(ax_w, 550.0)))
        pad_left = int(round(max(0.0, min(float(avail_w) - tbl_w, center_x - 0.5 * tbl_w))))
        pad_right = int(round(max(0.0, float(avail_w) - pad_left - tbl_w)))
        self._qc_row_layout.setContentsMargins(pad_left, 0, pad_right, 0)

    def eventFilter(self, watched, event) -> bool:  # type: ignore[override]
        if watched is getattr(self, "_left_vis", None) and event.type() == QEvent.Type.Resize:
            self._update_image_canvas_height()
        return super().eventFilter(watched, event)

    def _redraw_distribution_only(self) -> None:
        if self._current_result is None:
            return
        params = self._sync_display_params()
        roi_shape = (
            (self._roi_rgb.shape[0], self._roi_rgb.shape[1])
            if self._roi_rgb is not None
            else None
        )
        old_m = self._current_result.metrics
        new_m = compute_metrics(
            self._current_result.particles,
            exclude_border=self._current_result.params.exclude_border,
            min_sample_warning=params.min_sample_warning,
            use_miles_lantuejoul=params.use_miles_lantuejoul,
            roi_shape=roi_shape,
            border_margin_px=self._current_result.params.border_margin_px,
        )
        new_m.quality_alignment = old_m.quality_alignment
        new_m.quality_coverage = old_m.quality_coverage
        new_m.quality_score = old_m.quality_score
        self._current_result.metrics = new_m
        draw_distribution(
            self.dist_canvas.ax,
            self._current_result.particles,
            self._current_result.metrics,
            self._current_result.params,
            title="",
            compact_text=True,
            roi_shape=roi_shape,
            dark_theme=self._dark_mode,
        )
        self.dist_canvas.reset_nav_history()
        self.dist_canvas.refresh()
        self._update_summary_and_warnings()
        self._tables_dirty = True
        if self.main_tabs.currentIndex() == 1:
            self._populate_metrics_and_particles()
            self._tables_dirty = False

    def _redraw_visuals(self, preserve_view: bool = True) -> None:
        if self._current_result is None or self._roi_rgb is None:
            return
        self._redraw_image_only(preserve_view=preserve_view)
        self._redraw_distribution_only()

    def _set_visual_qc_rows(
        self,
        curr_vals: list[str],
        prev_vals: list[str],
        curr_metrics: SizeMetrics | None = None,
    ) -> None:
        """Populate the compact Detection & Quality Control table below the image with semantic badges."""
        pal = get_palette(self._dark_mode)
        for row_idx, vals in enumerate((curr_vals, prev_vals)):
            for col_idx, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if row_idx == 0:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                    # Subtle semantic traffic-light coloring on Alignment (A), Coverage (C), Quality (Q)
                    if curr_metrics is not None and txt != "—":
                        if col_idx == 2 and curr_metrics.quality_alignment is not None:
                            av = curr_metrics.quality_alignment
                            col_hex = (
                                pal.success if av >= 0.80 else (pal.warning_text if av >= 0.65 else pal.danger_text)
                            )
                            item.setForeground(QColor(col_hex))
                        elif col_idx == 3 and curr_metrics.quality_coverage is not None:
                            cv_v = curr_metrics.quality_coverage
                            col_hex = (
                                pal.success if cv_v >= 0.80 else (pal.warning_text if cv_v >= 0.60 else pal.danger_text)
                            )
                            item.setForeground(QColor(col_hex))
                        elif col_idx == 4 and curr_metrics.quality_score is not None:
                            qv = curr_metrics.quality_score
                            col_hex = pal.success if qv > 0.0 else pal.danger_text
                            item.setForeground(QColor(col_hex))
                else:
                    item.setForeground(QColor(pal.text_muted))
                self.tbl_visual_qc.setItem(row_idx, col_idx, item)

    def _update_summary_and_warnings(self) -> None:
        if self._current_result is None:
            return
        m = self._current_result.metrics
        prev = self._prev_metrics

        manual_count = sum(
            1
            for p in self._current_result.particles
            if p.source == "manual"
            and not (self._current_result.params.exclude_border and p.excluded_border)
        )
        curr_n_txt = f"{m.count} ({manual_count} manual)" if manual_count > 0 else str(m.count)
        curr_qc = [
            curr_n_txt,
            str(m.excluded_border_count),
            _fmt_val(m.quality_alignment, 3),
            _fmt_val(m.quality_coverage, 3),
            _fmt_val(m.quality_score, 1),
        ]
        prev_qc = (
            [
                str(prev.count),
                str(prev.excluded_border_count),
                _fmt_val(prev.quality_alignment, 3),
                _fmt_val(prev.quality_coverage, 3),
                _fmt_val(prev.quality_score, 1),
            ]
            if prev is not None
            else ["—"] * 5
        )
        self._set_visual_qc_rows(curr_qc, prev_qc, curr_metrics=m)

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
                "Try lowering param2 / min contrast or switching to EDCircles / Watershed v2."
            )
            return

        unit = self._active_unit
        u_sym = str(get_unit_spec(unit)["symbol"])
        ml_tag = "  <b>[ISO ML]</b>" if m.miles_lantuejoul_applied else ""
        line1 = (
            f"<b>d<sub>mean</sub></b> = {_fmt_len(m.mean_um, unit, with_suffix=True)}  |  "
            f"<b>σ</b> = {_fmt_len(m.std_um, unit, with_suffix=True)}  "
            f"(CV = {_fmt_val(m.cv_percent, 1, '%')}){ml_tag}"
        )
        line2 = (
            f"<b>Number:</b> Dn10 = {_fmt_len(m.dn10_um, unit)} | Dn50 = {_fmt_len(m.dn50_um, unit)} | "
            f"Dn90 = {_fmt_len(m.dn90_um, unit)} {u_sym} (Span = {_fmt_val(m.span_n, 2)})   ||   "
            f"<b>Volume:</b> Dv10 = {_fmt_len(m.dv10_um, unit)} | Dv50 = {_fmt_len(m.dv50_um, unit)} | "
            f"Dv90 = {_fmt_len(m.dv90_um, unit)} {u_sym} (Span = {_fmt_val(m.span_v, 2)})  |  "
            f"<b>D[3,2]</b> = {_fmt_len(m.d32_um, unit, with_suffix=True)}  |  "
            f"<b>D[4,3]</b> = {_fmt_len(m.d43_um, unit, with_suffix=True)}"
        )
        self.lbl_summary.setText(f"{line1}<br>{line2}")

    def _populate_metrics_and_particles(self) -> None:
        if self._current_result is None:
            return
        m = self._current_result.metrics
        prev = self._prev_metrics
        unit = self._active_unit
        u = get_unit_spec(unit)
        sym = str(u["symbol"])
        tdec = int(u["table_decimals"])
        f_unit = float(u["from_um"])

        rows = [
            ("Valid particle count (N)", str(m.count), str(prev.count) if prev else "—", "Particles included in statistics"),
            ("Border-excluded particles", str(m.excluded_border_count), str(prev.excluded_border_count) if prev else "—", "Spheres clipped by ROI frame"),
            (f"Mean diameter d_mean ({sym})", _fmt_len(m.mean_um, unit, tdec), _fmt_len(prev.mean_um, unit, tdec) if prev else "—", "Arithmetic number mean"),
            (f"Standard deviation σ ({sym}, ddof=1)", _fmt_len(m.std_um, unit, tdec), _fmt_len(prev.std_um, unit, tdec) if prev else "—", "Sample standard deviation"),
            ("Coefficient of variation CV (%)", _fmt_val(m.cv_percent, 2), _fmt_val(prev.cv_percent, 2) if prev else "—", "σ / d_mean × 100"),
            (f"Dn10 ({sym})", _fmt_len(m.dn10_um, unit, tdec), _fmt_len(prev.dn10_um, unit, tdec) if prev else "—", "10th percentile by number"),
            (f"Dn50 ({sym} — Median)", _fmt_len(m.dn50_um, unit, tdec), _fmt_len(prev.dn50_um, unit, tdec) if prev else "—", "50th percentile by number"),
            (f"Dn90 ({sym})", _fmt_len(m.dn90_um, unit, tdec), _fmt_len(prev.dn90_um, unit, tdec) if prev else "—", "90th percentile by number"),
            ("Number Span", _fmt_val(m.span_n, 3), _fmt_val(prev.span_n, 3) if prev else "—", "(Dn90 - Dn10) / Dn50"),
            (f"Dv10 ({sym})", _fmt_len(m.dv10_um, unit, tdec), _fmt_len(prev.dv10_um, unit, tdec) if prev else "—", "10th percentile by volume (d³)"),
            (f"Dv50 ({sym})", _fmt_len(m.dv50_um, unit, tdec), _fmt_len(prev.dv50_um, unit, tdec) if prev else "—", "Volume median (comparable to laser diffraction)"),
            (f"Dv90 ({sym})", _fmt_len(m.dv90_um, unit, tdec), _fmt_len(prev.dv90_um, unit, tdec) if prev else "—", "90th percentile by volume (d³)"),
            ("Volume Span", _fmt_val(m.span_v, 3), _fmt_val(prev.span_v, 3) if prev else "—", "(Dv90 - Dv10) / Dv50"),
            (f"Sauter mean D[3,2] ({sym})", _fmt_len(m.d32_um, unit, tdec), _fmt_len(prev.d32_um, unit, tdec) if prev else "—", "Σd³ / Σd² (surface-volume mean)"),
            (f"De Brouckere mean D[4,3] ({sym})", _fmt_len(m.d43_um, unit, tdec), _fmt_len(prev.d43_um, unit, tdec) if prev else "—", "Σd⁴ / Σd³ (volume-weighted mean)"),
            (f"Min / Max ({sym})", f"{_fmt_len(m.min_um, unit)} / {_fmt_len(m.max_um, unit)}", "—", "Observed diameter bounds"),
            (
                "Radial alignment A (0–1)",
                _fmt_val(m.quality_alignment, 3),
                _fmt_val(prev.quality_alignment, 3) if prev else "—",
                "Gradient orientation alignment along detected circle edges (1 = ideal)",
            ),
            (
                "Edge coverage C (0–1)",
                _fmt_val(m.quality_coverage, 3),
                _fmt_val(prev.quality_coverage, 3) if prev else "—",
                "Fraction of circle perimeter supported by real image edges above noise",
            ),
            (
                "Detection quality score Q",
                _fmt_val(m.quality_score, 1),
                _fmt_val(prev.quality_score, 1) if prev else "—",
                "Composite quality score (rewards accurate spheres, penalizes false positives)",
            ),
            (
                "ISO 13322-1 Miles-Lantuéjoul",
                "Applied" if m.miles_lantuejoul_applied else "Off",
                ("Applied" if prev.miles_lantuejoul_applied else "Off") if prev else "—",
                "Frame-edge sampling bias correction W·H / ((W-d)(H-d))",
            ),
        ]
        self.tbl_metrics.setRowCount(len(rows))
        for r_idx, (k, v, pv, desc) in enumerate(rows):
            for c_idx, txt in enumerate((k, v, pv, desc)):
                self.tbl_metrics.setItem(r_idx, c_idx, QTableWidgetItem(txt))

        # Raw particles table (numeric sorting on all numeric columns, ascending ID by default)
        self.tbl_particles.setHorizontalHeaderItem(4, QTableWidgetItem(f"Diameter ({sym})"))
        self.tbl_particles.setSortingEnabled(False)
        particles = sorted(self._current_result.particles, key=lambda item: item.id)
        self.tbl_particles.setRowCount(len(particles))
        for r_idx, p in enumerate(particles):
            row_items = [
                _NumericTableWidgetItem(str(p.id), float(p.id)),
                _NumericTableWidgetItem(f"{p.x_px:.2f}", float(p.x_px)),
                _NumericTableWidgetItem(f"{p.y_px:.2f}", float(p.y_px)),
                _NumericTableWidgetItem(f"{p.radius_px:.2f}", float(p.radius_px)),
                _NumericTableWidgetItem(
                    f"{p.diameter_um * f_unit:.{tdec}f}", float(p.diameter_um * f_unit)
                ),
                _NumericTableWidgetItem(_fmt_val(p.circularity, 3), p.circularity),
                _NumericTableWidgetItem(_fmt_val(p.eccentricity, 3), p.eccentricity),
                _NumericTableWidgetItem(_fmt_val(p.contrast, 1), p.contrast),
                QTableWidgetItem("Yes" if p.excluded_border else "No"),
                QTableWidgetItem(p.source),
            ]
            pal = get_palette(self._dark_mode)
            for c_idx, item in enumerate(row_items):
                if item.text() == "—":
                    item.setForeground(QColor(pal.text_muted))
                if c_idx in (0, 1, 2, 3, 4, 5, 6, 7, 8):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.tbl_particles.setItem(r_idx, c_idx, item)
        self.tbl_particles.setSortingEnabled(True)
        self.tbl_particles.sortItems(0, Qt.SortOrder.AscendingOrder)

    # ------------------------------------------------------------------
    # Circle Overlay Style (Color, Opacity, Linewidth)
    # ------------------------------------------------------------------

    def _style_color_button(self, btn: QPushButton, hex_color: str) -> None:
        pal = get_palette(self._dark_mode)
        btn.setIcon(color_swatch_icon(hex_color, border_color=pal.border_strong, size=12))
        btn.setIconSize(QSize(12, 12))
        btn.setStyleSheet("")

    def _refresh_color_buttons(self) -> None:
        self._style_color_button(self.btn_color_valid, self._circle_color)
        self._style_color_button(self.btn_color_border, self._circle_border_color)
        self._style_color_button(self.btn_color_manual, self._circle_manual_color)

    def _refresh_plot_color_buttons(self) -> None:
        self._style_color_button(self.btn_color_num, self._plot_number_color)
        self._style_color_button(self.btn_color_vol, self._plot_volume_color)

    def _pick_plot_color(self, target: str) -> None:
        cur_hex, title = (
            (self._plot_number_color, "Number Distribution Color")
            if target == "number"
            else (self._plot_volume_color, "Volume Distribution Color")
        )
        chosen = QColorDialog.getColor(QColor(cur_hex), self, title)
        if not chosen.isValid():
            return
        if target == "number":
            self._plot_number_color = chosen.name()
        else:
            self._plot_volume_color = chosen.name()
        self._refresh_plot_color_buttons()
        self._redraw_distribution_only()

    def _reset_plot_style(self) -> None:
        self._suppress_signals = True
        try:
            self.spn_plot_font.setValue(10.0)
            self._plot_number_color = "#1f77b4"
            self._plot_volume_color = "#e65100"
            self._refresh_plot_color_buttons()
            self._set_combo_data(self.cmb_legend_loc, "upper left")
            self._set_combo_data(self.cmb_metrics_loc, "upper right")
        finally:
            self._suppress_signals = False
        self._redraw_distribution_only()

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
            show_circles=params.show_circles,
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
        self.chk_show_circles.setChecked(True)
        self.chk_show_centers.setChecked(True)
        self._apply_circle_style_fast()

    # ------------------------------------------------------------------
    # Interactive Canvas Modes (Calibration, Delete, Add)
    # ------------------------------------------------------------------

    def _set_canvas_mode(self, mode: str) -> None:
        was_crop = self.image_canvas.mode == "crop"
        if mode == "crop" and self._image_rgb is None:
            mode = "view"

        if mode == "crop" and not was_crop:
            self._pre_crop_margins = (
                int(self.spn_crop_top.value()),
                int(self.spn_crop_bottom.value()),
                int(self.spn_crop_left.value()),
                int(self.spn_crop_right.value()),
            )

        self.image_canvas.set_mode(mode)
        btn_map = {
            "view": self.btn_mode_view,
            "calibrate": self.btn_mode_calib,
            "crop": self.btn_mode_crop,
            "delete": self.btn_mode_del,
            "add": self.btn_mode_add,
        }
        if mode in btn_map:
            btn_map[mode].setChecked(True)
        self._refresh_mode_icons()

        is_crop = mode == "crop"
        self.btn_apply_crop.setVisible(is_crop)
        self.btn_cancel_crop.setVisible(is_crop)

        hints = {
            "view": "Navigate mode  •  Press Space to toggle circles",
            "calibrate": "Calibration mode: click both ends of the scale bar on the image.",
            "crop": "Crop ROI: drag any of the 4 side bars, then click Apply Crop (or press Enter).",
            "delete": "Delete mode: click a false positive to remove it from statistics.",
            "add": "Add mode: click the center of a missed sphere and drag to its edge.",
        }
        self.lbl_mode_hint.setText(hints.get(mode, ""))
        if mode != "view":
            self.main_tabs.setCurrentIndex(0)

        if was_crop and not is_crop:
            curr_margins = (
                int(self.spn_crop_top.value()),
                int(self.spn_crop_bottom.value()),
                int(self.spn_crop_left.value()),
                int(self.spn_crop_right.value()),
            )
            changed = self._pre_crop_margins is not None and curr_margins != self._pre_crop_margins
            self._pre_crop_margins = None
            if changed and self._image_rgb is not None:
                self.run_analysis()
                return
            self._redraw_image_only(preserve_view=False)
            return

        self._redraw_image_only(preserve_view=not is_crop)

    def _on_crop_margins_changed(self, top: int, bottom: int, left: int, right: int) -> None:
        """Sync the 4 dragged side bars with the Scale -> ROI Cropping spinboxes in real time."""
        self._suppress_signals = True
        try:
            self.spn_crop_top.setValue(top)
            self.spn_crop_bottom.setValue(bottom)
            self.spn_crop_left.setValue(left)
            self.spn_crop_right.setValue(right)
        finally:
            self._suppress_signals = False

        if self._image_rgb is not None:
            fh, fw = self._image_rgb.shape[:2]
            roi_w = max(1, fw - left - right)
            roi_h = max(1, fh - top - bottom)
            self.statusBar().showMessage(
                f"Crop ROI: top={top}, bottom={bottom}, left={left}, right={right} px  "
                f"→  {roi_w}×{roi_h} px  (Enter or Apply Crop to confirm)"
            )

    def _apply_crop_mode(self) -> None:
        """Confirm the 4-bar crop, return to Navigate mode, and re-run analysis."""
        if self.image_canvas.mode == "crop":
            self._set_canvas_mode("view")

    def _cancel_crop_mode(self) -> None:
        """Restore pre-crop margins and exit Crop ROI mode without re-running analysis."""
        if self._pre_crop_margins is not None:
            t, b, l, r = self._pre_crop_margins
            self._suppress_signals = True
            try:
                self.spn_crop_top.setValue(t)
                self.spn_crop_bottom.setValue(b)
                self.spn_crop_left.setValue(l)
                self.spn_crop_right.setValue(r)
            finally:
                self._suppress_signals = False
        if self.image_canvas.mode == "crop":
            self._set_canvas_mode("view")

    def _on_calib_points_changed(self, _points: list) -> None:
        self._redraw_image_only(preserve_view=True)

    def _on_calibration_completed(self, dist_px: float, _p1: tuple, _p2: tuple) -> None:
        if dist_px < 2.0:
            QMessageBox.warning(self, "Calibration", "Measured distance is too short (< 2 px).")
            self._set_canvas_mode("view")
            return

        u = get_unit_spec(self._active_unit)
        sym = str(u["symbol"])
        scale_dec = int(u["scale_decimals"])
        length_val, ok = QInputDialog.getDouble(
            self,
            "Scale Bar Calibration",
            f"Measured distance: {dist_px:.2f} pixels.\nKnown physical length (in {sym}):",
            100.0,
            0.001,
            1_000_000.0,
            3,
        )
        if ok and length_val > 0:
            scale_in_unit = length_val / dist_px
            self.spn_scale.setValue(scale_in_unit)
            self.statusBar().showMessage(
                f"Calibration applied: {length_val:.4g} {sym} / {dist_px:.2f} px = "
                f"{scale_in_unit:.{scale_dec}f} {sym}/px."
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
            f"Added manual sphere #{next_id} (d = {_fmt_len(d_um, self._active_unit, with_suffix=True)})."
        )

    def _recompute_after_manual_edit(self, status_msg: str) -> None:
        if self._current_result is None:
            return
        roi_shape = (
            (self._roi_rgb.shape[0], self._roi_rgb.shape[1])
            if self._roi_rgb is not None
            else None
        )
        new_m = compute_metrics(
            self._current_result.particles,
            exclude_border=self._current_result.params.exclude_border,
            min_sample_warning=self._current_result.params.min_sample_warning,
            use_miles_lantuejoul=self._current_result.params.use_miles_lantuejoul,
            roi_shape=roi_shape,
            border_margin_px=self._current_result.params.border_margin_px,
        )
        if self._roi_rgb is not None:
            ref_gray = _extract_channel(self._roi_rgb, self._current_result.params.color_channel)
            qa, qc, qq = compute_detection_quality(
                ref_gray,
                self._current_result.particles,
                exclude_border=self._current_result.params.exclude_border,
            )
            new_m.quality_alignment = qa
            new_m.quality_coverage = qc
            new_m.quality_score = qq
        self._current_result.metrics = new_m
        self._redraw_visuals(preserve_view=True)
        self._tables_dirty = True
        if self.main_tabs.currentIndex() == 1:
            self._populate_metrics_and_particles()
            self._tables_dirty = False
        self.statusBar().showMessage(status_msg)

    # ------------------------------------------------------------------
    # Auto-Tune (Unified 3-Stage Optimizer)
    # ------------------------------------------------------------------

    def open_autotune_dialog(self) -> None:
        if self._image_rgb is None:
            return
        params = self.collect_params()
        roi_rgb, _, _ = crop_image(self._image_rgb, params)
        dlg = AutoTuneConfigDialog(
            roi_shape=(roi_rgb.shape[0], roi_rgb.shape[1]),
            current_detector=params.detector,
            current_min_r=params.min_radius_px,
            current_max_r=params.max_radius_px,
            parent=self,
        )
        if dlg.exec() == AutoTuneConfigDialog.DialogCode.Accepted:
            mode, scope, keep_r = dlg.selected_options()
            self.start_autotune(mode=mode, scope=scope, keep_radius_bounds=keep_r)

    def start_autotune(
        self,
        mode: str = "complete",
        scope: str = "all",
        keep_radius_bounds: bool = False,
        sync: bool | None = None,
    ) -> AutoTuneResult | None:
        if self._image_rgb is None:
            return None
        if self._autotune_worker is not None and self._autotune_worker.isRunning():
            return None

        self._pre_autotune_params = self.collect_params()
        roi_rgb, _, _ = crop_image(self._image_rgb, self._pre_autotune_params)

        run_sync = (
            bool(sync)
            if sync is not None
            else (os.environ.get("QT_QPA_PLATFORM") == "offscreen")
        )
        if run_sync:
            res = run_autotune(
                roi_rgb=roi_rgb,
                base_params=self._pre_autotune_params,
                mode=mode,
                scope=scope,
                keep_radius_bounds=keep_radius_bounds,
            )
            if res.winner is not None:
                self.apply_params(res.winner.params)
            return res

        self.btn_autotune.setEnabled(False)
        self.btn_run.setEnabled(False)
        self.statusBar().showMessage("Auto-Tune running…")

        progress = QProgressDialog("Initializing Auto-Tune…", "Cancel", 0, 100, self)
        progress.setWindowTitle("PySphero Auto-Tune")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumWidth(420)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setValue(0)
        self._autotune_progress = progress

        worker = AutoTuneWorker(
            roi_rgb=roi_rgb,
            base_params=self._pre_autotune_params,
            mode=mode,
            scope=scope,
            keep_radius_bounds=keep_radius_bounds,
            parent=self,
        )
        progress.canceled.connect(worker.request_cancel)
        worker.progress.connect(self._on_autotune_progress)
        worker.finished_autotune.connect(self._on_autotune_finished)
        worker.failed.connect(self._on_autotune_failed)
        self._autotune_worker = worker
        worker.start()
        return None

    def _on_autotune_progress(
        self, done: int, total: int, msg: str, elapsed_s: float, eta_s: float
    ) -> None:
        if self._autotune_progress is None:
            return
        safe_total = max(1, total)
        self._autotune_progress.setMaximum(safe_total)
        self._autotune_progress.setValue(min(done, safe_total))
        eta_txt = ""
        if eta_s > 0.5 and done < safe_total:
            if eta_s >= 60.0:
                mins, secs = divmod(int(round(eta_s)), 60)
                eta_txt = f"  •  ~{mins}m {secs:02d}s remaining"
            else:
                eta_txt = f"  •  ~{eta_s:.0f} s remaining"
        self._autotune_progress.setLabelText(
            f"{msg}\nStep {done}/{safe_total}  •  Elapsed: {elapsed_s:.1f} s{eta_txt}"
        )

    def _finish_autotune_ui(self) -> None:
        if self._autotune_progress is not None:
            self._autotune_progress.close()
            self._autotune_progress.deleteLater()
            self._autotune_progress = None
        has_img = self._image_rgb is not None
        self.btn_autotune.setEnabled(has_img)
        self.btn_run.setEnabled(True)

    def _on_autotune_failed(self, err: str) -> None:
        self._finish_autotune_ui()
        QMessageBox.warning(self, "Auto-Tune Error", f"Auto-Tune failed:\n{err}")
        self.statusBar().showMessage("Auto-Tune failed.")

    def _on_autotune_finished(self, result: AutoTuneResult) -> None:
        self._finish_autotune_ui()
        if result.winner is None:
            if result.canceled:
                self.statusBar().showMessage("Auto-Tune canceled.")
                return
            QMessageBox.information(
                self,
                "Auto-Tune",
                "Auto-Tune could not find a clean sphere detection on this image.\n"
                "Try checking your ROI crop, color channel, or manual Min/Max radius bounds.",
            )
            self.statusBar().showMessage("Auto-Tune: no valid spheres found.")
            return

        w = result.winner
        self.apply_params(w.params)
        self.statusBar().showMessage(
            f"Auto-Tune: {w.label} — N={w.count}, "
            f"A={w.alignment_a:.2f}, C={w.coverage_c:.2f}, Q={w.quality_q:.1f} ({result.elapsed_s:.1f} s)."
        )

        # Non-modal podium dialog so user can zoom/pan the image while comparing engines live
        if self._autotune_result_dlg is not None:
            self._autotune_result_dlg.close()
        self._autotune_result_dlg = AutoTuneResultDialog(
            result=result,
            on_preview_candidate=self.apply_params,
            on_restore_previous=self._restore_pre_autotune_params,
            parent=self,
        )
        self._autotune_result_dlg.show()

    def _restore_pre_autotune_params(self) -> None:
        if self._pre_autotune_params is not None:
            self.apply_params(self._pre_autotune_params)
            self.statusBar().showMessage("Restored parameters from before Auto-Tune.")

    # ------------------------------------------------------------------
    # Save / Load JSON Parameters & Single-Image Export
    # ------------------------------------------------------------------

    def save_params_json_dialog(self) -> None:
        params_dir = get_parameters_dir()
        default_name = (
            f"{self._image_path.stem}_parameters.json"
            if self._image_path is not None
            else "analysis_parameters.json"
        )
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Analysis Parameters",
            str(params_dir / default_name),
            "JSON Files (*.json)",
        )
        if not path:
            return
        out_path = Path(path)
        if out_path.suffix.lower() != ".json":
            out_path = out_path.with_suffix(".json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        params = self.collect_params()
        out_path.write_text(
            json.dumps(params.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.statusBar().showMessage(f"Saved parameters to: {out_path}")

    def load_params_json_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Parameters JSON",
            str(get_parameters_dir()),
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
        all_paths = list(paths.values())
        rel_names: list[str] = []
        for p in all_paths:
            try:
                rel_names.append(str(p.relative_to(out_dir)))
            except ValueError:
                rel_names.append(p.name)
        if len(rel_names) <= 12:
            files_list = "\n".join(f"• {name}" for name in rel_names)
        else:
            shown = "\n".join(f"• {name}" for name in rel_names[:10])
            files_list = f"{shown}\n• … and {len(rel_names) - 10} more files ({len(rel_names)} total)"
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

        unit = batch.params.display_unit
        sym = str(get_unit_spec(unit)["symbol"])
        self.tbl_batch.setHorizontalHeaderLabels(
            [
                "Image",
                "N",
                "Border",
                f"d_mean ({sym})",
                f"σ ({sym})",
                f"Dn50 ({sym})",
                f"Dv50 ({sym})",
                f"D[3,2] ({sym})",
                f"D[4,3] ({sym})",
                "Status",
            ]
        )

        n_rows = len(batch.image_results) + len(batch.errors) + 1
        self.tbl_batch.setRowCount(n_rows)

        pal = get_palette(self._dark_mode)
        row_i = 0
        for res in batch.image_results:
            m = res.metrics
            status_txt = "OK" if m.count > 0 else "0 detected"
            vals = [
                res.image_name,
                str(m.count),
                str(m.excluded_border_count),
                _fmt_len(m.mean_um, unit),
                _fmt_len(m.std_um, unit),
                _fmt_len(m.dn50_um, unit),
                _fmt_len(m.dv50_um, unit),
                _fmt_len(m.d32_um, unit),
                _fmt_len(m.d43_um, unit),
                status_txt,
            ]
            for c_idx, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if c_idx == 0:
                    item.setData(Qt.ItemDataRole.UserRole, res.image_path)
                elif c_idx == 9:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    f_s = item.font()
                    f_s.setBold(True)
                    item.setFont(f_s)
                    item.setForeground(QColor(pal.success if m.count > 0 else pal.warning_text))
                self.tbl_batch.setItem(row_i, c_idx, item)
            row_i += 1

        for err_path, err_msg in batch.errors:
            self.tbl_batch.setItem(row_i, 0, QTableWidgetItem(Path(err_path).name))
            err_item = QTableWidgetItem(f"Error: {err_msg}")
            err_item.setForeground(QColor(pal.danger_text))
            self.tbl_batch.setItem(row_i, 9, err_item)
            row_i += 1

        gm = batch.global_metrics
        global_vals = [
            "GLOBAL AGGREGATED",
            str(gm.count),
            str(gm.excluded_border_count),
            _fmt_len(gm.mean_um, unit),
            _fmt_len(gm.std_um, unit),
            _fmt_len(gm.dn50_um, unit),
            _fmt_len(gm.dv50_um, unit),
            _fmt_len(gm.d32_um, unit),
            _fmt_len(gm.d43_um, unit),
            f"{len(batch.image_results)} images",
        ]
        for c_idx, txt in enumerate(global_vals):
            item = QTableWidgetItem(txt)
            font = item.font()
            font.setBold(True)
            item.setFont(font)
            self.tbl_batch.setItem(row_i, c_idx, item)

        roi_shapes = {
            (r.roi_bounds[1] - r.roi_bounds[0], r.roi_bounds[3] - r.roi_bounds[2])
            for r in batch.image_results
        }
        uniform_roi = next(iter(roi_shapes)) if len(roi_shapes) == 1 else None

        draw_distribution(
            self.batch_dist_canvas.ax,
            batch.all_particles,
            gm,
            batch.params,
            title=f"Global Aggregated Distribution ({len(batch.image_results)} images)",
            compact_text=True,
            roi_shape=uniform_roi,
            dark_theme=self._dark_mode,
        )
        self.batch_dist_canvas.reset_nav_history()
        self.batch_dist_canvas.refresh()

        self.lbl_batch_summary.setText(
            f"<b>Batch complete: {len(batch.image_results)} images processed</b> "
            f"({len(batch.errors)} errors)  |  <b>Total N = {gm.count}</b>  |  "
            f"d<sub>mean</sub> = {_fmt_len(gm.mean_um, unit, with_suffix=True)}  |  "
            f"Dn50 = {_fmt_len(gm.dn50_um, unit, with_suffix=True)}  |  "
            f"Dv50 = {_fmt_len(gm.dv50_um, unit, with_suffix=True)}  |  "
            f"D[3,2] = {_fmt_len(gm.d32_um, unit, with_suffix=True)}  |  "
            f"D[4,3] = {_fmt_len(gm.d43_um, unit, with_suffix=True)}"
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
        dlg = BatchExportDialog(
            image_count=len(self._batch_result.image_results),
            default_dir=default_dir,
            display_unit=self._batch_result.params.display_unit,
            parent=self,
        )
        if dlg.exec() != BatchExportDialog.DialogCode.Accepted:
            return
        out_dir = dlg.selected_output_dir()
        opts = dlg.selected_options()
        if not opts.any_selected():
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            paths = export_batch_result(self._batch_result, out_dir, options=opts)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Batch Export Error", f"Export failed:\n{exc}")
            return
        QApplication.restoreOverrideCursor()
        self._show_export_success(out_dir, paths)

    def _apply_windows_taskbar_icon(self) -> None:
        """Push native Win32 BIG/SMALL HICONs to the HWND and window class for reliable taskbar display."""
        if (
            self._win_icon_applied
            or sys.platform != "win32"
            or os.environ.get("QT_QPA_PLATFORM") == "offscreen"
        ):
            return
        ico_path = get_asset_path("pysphero.ico")
        if not ico_path.exists():
            return
        try:
            u32 = ctypes.windll.user32
            u32.GetSystemMetrics.argtypes = [ctypes.c_int]
            u32.GetSystemMetrics.restype = ctypes.c_int
            u32.LoadImageW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_wchar_p,
                ctypes.c_uint,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint,
            ]
            u32.LoadImageW.restype = ctypes.c_void_p
            u32.SendMessageW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            u32.SendMessageW.restype = ctypes.c_void_p
            set_class_ptr = getattr(u32, "SetClassLongPtrW", u32.SetClassLongW)
            set_class_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
            set_class_ptr.restype = ctypes.c_void_p

            hwnd = int(self.winId())
            if not hwnd:
                return

            IMAGE_ICON = 1
            LR_LOADFROMFILE = 0x0010
            WM_SETICON = 0x0080
            ICON_SMALL = 0
            ICON_BIG = 1
            GCLP_HICON = -14
            GCLP_HICONSM = -34
            SM_CXICON, SM_CYICON = 11, 12
            SM_CXSMICON, SM_CYSMICON = 49, 50

            big_w = max(32, u32.GetSystemMetrics(SM_CXICON))
            big_h = max(32, u32.GetSystemMetrics(SM_CYICON))
            sm_w = max(16, u32.GetSystemMetrics(SM_CXSMICON))
            sm_h = max(16, u32.GetSystemMetrics(SM_CYSMICON))
            ico_str = str(ico_path.resolve())

            h_big = u32.LoadImageW(None, ico_str, IMAGE_ICON, big_w, big_h, LR_LOADFROMFILE)
            h_sm = u32.LoadImageW(None, ico_str, IMAGE_ICON, sm_w, sm_h, LR_LOADFROMFILE)
            if h_big:
                self._win_hicons.append(int(h_big))
                u32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, h_big)
                set_class_ptr(hwnd, GCLP_HICON, h_big)
            if h_sm:
                self._win_hicons.append(int(h_sm))
                u32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, h_sm)
                set_class_ptr(hwnd, GCLP_HICONSM, h_sm)
            self._win_icon_applied = True
        except Exception:
            pass

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self._apply_windows_taskbar_icon()

    # ------------------------------------------------------------------
    # Theme Switching (Light / Dark), Drag & Drop, and Keyboard Shortcuts
    # ------------------------------------------------------------------

    def _refresh_mode_icons(self) -> None:
        """Keep segmented mode pill icons high-contrast for checked vs unchecked states."""
        pal = get_palette(self._dark_mode)
        active_fg = "#0b1120" if pal.is_dark else "#ffffff"
        inactive_fg = pal.text_secondary
        for btn, name in (
            (self.btn_mode_view, "cursor"),
            (self.btn_mode_calib, "ruler"),
            (self.btn_mode_crop, "crop"),
            (self.btn_mode_del, "trash"),
            (self.btn_mode_add, "plus-circle"),
        ):
            btn.setIcon(svg_icon(name, active_fg if btn.isChecked() else inactive_fg, 14))

    def toggle_theme(self) -> None:
        """Toggle between Light and Dark UI themes instantaneously."""
        self.apply_theme(dark=not self._dark_mode)

    def apply_theme(self, dark: bool = False) -> None:
        """Apply Light or Dark QSS, re-tint all vector SVG icons, and sync Matplotlib canvases."""
        self._dark_mode = bool(dark)
        pal = get_palette(self._dark_mode)
        app = QApplication.instance()
        if app is not None:
            app.setPalette(build_qt_palette(self._dark_mode))
        self.setStyleSheet(build_stylesheet(self._dark_mode))

        # Re-tint toolbar actions & semantic buttons with crisp vector icons
        icon_fg = pal.text_primary
        primary_fg = "#0b1120" if pal.is_dark else "#ffffff"
        teal_fg = "#042f2e" if pal.is_dark else "#ffffff"
        success_fg = "#052e16" if pal.is_dark else "#ffffff"

        self.act_open.setIcon(svg_icon("folder-open", icon_fg, 16))
        self.act_prev_img.setIcon(svg_icon("chevron-left", icon_fg, 16))
        self.act_next_img.setIcon(svg_icon("chevron-right", icon_fg, 16))
        self.act_load_params.setIcon(svg_icon("upload", icon_fg, 16))
        self.act_save_params.setIcon(svg_icon("save", icon_fg, 16))

        self.btn_run.setIcon(svg_icon("play", primary_fg, 14))
        self.btn_autotune.setIcon(svg_icon("sparkles", teal_fg, 15))
        self.btn_export.setIcon(svg_icon("download", success_fg, 15))
        self.btn_theme.setIcon(svg_icon("sun" if self._dark_mode else "moon", pal.text_secondary, 16))
        self.btn_theme.setToolTip(
            "Switch to Light theme" if self._dark_mode else "Switch to Dark theme"
        )

        # Interactive mode pill icons (contrast-aware for active checked pill)
        self._refresh_mode_icons()
        self.btn_reset_edits.setIcon(svg_icon("rotate-ccw", pal.text_secondary, 14))
        if hasattr(self, "btn_reset_style"):
            self.btn_reset_style.setIcon(svg_icon("rotate-ccw", pal.text_secondary, 13))
        if hasattr(self, "btn_choose_batch_dir"):
            self.btn_choose_batch_dir.setIcon(svg_icon("folder-open", icon_fg, 15))
        if hasattr(self, "btn_run_batch"):
            self.btn_run_batch.setIcon(svg_icon("play", primary_fg, 14))
        if hasattr(self, "btn_export_batch"):
            self.btn_export_batch.setIcon(svg_icon("download", success_fg, 15))

        # Re-render round color swatch dots with theme-matched border
        self._refresh_color_buttons()
        self._refresh_plot_color_buttons()

        # Sync embedded Matplotlib canvases & redraw active plots
        self.image_canvas.apply_theme(self._dark_mode)
        self.dist_canvas.apply_theme(self._dark_mode)
        if hasattr(self, "batch_dist_canvas"):
            self.batch_dist_canvas.apply_theme(self._dark_mode)

        if self._current_result is not None:
            self._redraw_visuals(preserve_view=True)
        if self._batch_result is not None and hasattr(self, "batch_dist_canvas"):
            roi_shapes = {
                (r.roi_bounds[1] - r.roi_bounds[0], r.roi_bounds[3] - r.roi_bounds[2])
                for r in self._batch_result.image_results
            }
            uniform_roi = next(iter(roi_shapes)) if len(roi_shapes) == 1 else None
            draw_distribution(
                self.batch_dist_canvas.ax,
                self._batch_result.all_particles,
                self._batch_result.global_metrics,
                self._batch_result.params,
                title=f"Global Aggregated Distribution ({len(self._batch_result.image_results)} images)",
                compact_text=True,
                roi_shape=uniform_roi,
                dark_theme=self._dark_mode,
            )
            self.batch_dist_canvas.refresh()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # type: ignore[override]
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    suf = Path(url.toLocalFile()).suffix.lower()
                    if suf in {".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg", ".json"}:
                        event.acceptProposedAction()
                        return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # type: ignore[override]
        if not event.mimeData().hasUrls():
            return
        for url in event.mimeData().urls():
            if not url.isLocalFile():
                continue
            fpath = Path(url.toLocalFile())
            suf = fpath.suffix.lower()
            if suf == ".json":
                try:
                    raw = json.loads(fpath.read_text(encoding="utf-8"))
                    param_dict = raw.get("params", raw) if isinstance(raw, dict) else {}
                    self.apply_params(DetectionParams.from_dict(param_dict))
                    self.statusBar().showMessage(f"Loaded parameters from dropped file: {fpath.name}")
                except Exception as exc:
                    QMessageBox.critical(self, "JSON Error", f"Failed to load parameters:\n{exc}")
                event.acceptProposedAction()
                return
            if suf in {".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg"}:
                self.load_image_from_path(fpath)
                self.main_tabs.setCurrentIndex(0)
                event.acceptProposedAction()
                return

    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        mods = event.modifiers()
        key = event.key()
        focused = self.focusWidget()
        in_text_input = isinstance(focused, (QSpinBox, QDoubleSpinBox, QComboBox))

        if mods == Qt.KeyboardModifier.ControlModifier:
            if key == Qt.Key.Key_T and self.btn_autotune.isEnabled():
                self.open_autotune_dialog()
                event.accept()
                return
            if key == Qt.Key.Key_E and self.btn_export.isEnabled():
                self.export_single_dialog()
                event.accept()
                return
        elif mods == Qt.KeyboardModifier.NoModifier and not in_text_input:
            if self.image_canvas.mode == "crop":
                if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                    self._apply_crop_mode()
                    event.accept()
                    return
                if key == Qt.Key.Key_Escape:
                    self._cancel_crop_mode()
                    event.accept()
                    return
            if key == Qt.Key.Key_Space and self._current_result is not None and not isinstance(focused, QPushButton):
                self.chk_show_circles.setChecked(not self.chk_show_circles.isChecked())
                event.accept()
                return
            if key == Qt.Key.Key_Left and self.act_prev_img.isEnabled():
                self._step_sibling(-1)
                event.accept()
                return
            if key == Qt.Key.Key_Right and self.act_next_img.isEnabled():
                self._step_sibling(1)
                event.accept()
                return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        """Cleanly cancel and wait for any running background workers before exiting."""
        if self._autotune_worker is not None and self._autotune_worker.isRunning():
            self._autotune_worker.request_cancel()
            self._autotune_worker.wait(3000)
        if self._batch_worker is not None and self._batch_worker.isRunning():
            self._batch_worker.request_cancel()
            self._batch_worker.wait(3000)
        if self._analysis_worker is not None and self._analysis_worker.isRunning():
            self._analysis_worker.wait(2000)
        if sys.platform == "win32" and self._win_hicons:
            try:
                u32 = ctypes.windll.user32
                u32.DestroyIcon.argtypes = [ctypes.c_void_p]
                u32.DestroyIcon.restype = ctypes.c_int
                for h_icon in self._win_hicons:
                    u32.DestroyIcon(h_icon)
            except Exception:
                pass
            self._win_hicons.clear()
        super().closeEvent(event)
