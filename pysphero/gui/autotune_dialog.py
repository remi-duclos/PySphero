"""Configuration and comparative podium dialogs for PySphero's unified Auto-Tune."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..autotune import AutoTuneCandidate, AutoTuneResult, estimate_autotune_seconds
from ..models import DetectionParams


def _fmt_eta(lo: float, hi: float) -> str:
    if hi < 60.0:
        return f"~{lo:.0f}–{hi:.0f} s" if lo >= 2.0 else f"~{lo:.1f}–{hi:.1f} s"
    return f"~{lo / 60.0:.1f}–{hi / 60.0:.1f} min"


class AutoTuneConfigDialog(QDialog):
    """Pre-launch dialog for PySphero's unified Auto-Tune (scope & radius constraints)."""

    def __init__(
        self,
        roi_shape: tuple[int, int],
        current_detector: str,
        current_min_r: int,
        current_max_r: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Auto-Tune Detection Parameters")
        self.setMinimumWidth(470)
        self._roi_shape = roi_shape
        self._current_detector = current_detector

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        h, w = roi_shape
        intro = QLabel(
            f"Automatically optimize preprocessing, detection engine, and parameters on the active ROI "
            f"(<b>{w}×{h} px</b>) using PySphero's unified physics-based quality score (<b>A</b>, <b>C</b>, <b>Q</b>).<br>"
            "<i>Scale calibration, ROI cropping, and Stats/Style settings are never modified.</i>"
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        # Pipeline summary & estimated time
        grp_info = QGroupBox("Optimization Pipeline")
        iv = QVBoxLayout(grp_info)
        lbl_steps = QLabel(
            "<b>1. Global Exploration:</b> Stratified Sobol search across coupled preprocessing & engine parameters.<br>"
            "<b>2. Full-Res Refinement:</b> Coupled 2D grids, bidirectional radius bounds, and multi-pass joint tuning.<br>"
            "<b>3. Continuous Local Polish:</b> Fine ±½-step threshold & post-filter optimization on the winning engine."
        )
        lbl_steps.setWordWrap(True)
        lbl_steps.setStyleSheet("color: #37474f; font-size: 11px;")
        iv.addWidget(lbl_steps)

        self.lbl_eta = QLabel()
        self.lbl_eta.setStyleSheet("color: #1565c0; font-weight: 600; margin-top: 4px;")
        iv.addWidget(self.lbl_eta)
        layout.addWidget(grp_info)

        # Scope & radius bounds
        grp_opts = QGroupBox("Scope & Constraints")
        ov = QVBoxLayout(grp_opts)

        scope_row = QHBoxLayout()
        scope_row.addWidget(QLabel("Engines to test:"))
        self.cmb_scope = QComboBox()
        det_labels = {
            "hough": "Circular Hough ALT",
            "edcircles": "EDCircles (NFA)",
            "watershed": "Watershed v2",
        }
        cur_name = det_labels.get(current_detector, current_detector)
        self.cmb_scope.addItem("All engines — Hough ALT, EDCircles & Watershed v2 (Recommended)", "all")
        self.cmb_scope.addItem(f"Current engine only ({cur_name})", current_detector)
        self.cmb_scope.currentIndexChanged.connect(self._update_time_labels)
        scope_row.addWidget(self.cmb_scope, stretch=1)
        ov.addLayout(scope_row)

        max_txt = f"{current_max_r} px" if current_max_r > 0 else "unlimited"
        self.chk_keep_radius = QCheckBox(
            f"Keep my current Min/Max radius bounds ({current_min_r} px – {max_txt})"
        )
        self.chk_keep_radius.setToolTip(
            "Check this if you want to restrict Auto-Tune to a specific size sub-population."
        )
        ov.addWidget(self.chk_keep_radius)
        layout.addWidget(grp_opts)

        # Action buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        btn_start = QPushButton("Start Auto-Tune")
        btn_start.setObjectName("primaryBtn")
        btn_start.setDefault(True)
        btn_start.clicked.connect(self.accept)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_start)
        layout.addLayout(btn_row)

        self._update_time_labels()

    def _update_time_labels(self) -> None:
        scope = str(self.cmb_scope.currentData() or "all")
        lo, hi = estimate_autotune_seconds(self._roi_shape, "complete", scope)
        self.lbl_eta.setText(f"Estimated duration: {_fmt_eta(lo, hi)}")

    def selected_options(self) -> tuple[str, str, bool]:
        scope = str(self.cmb_scope.currentData() or "all")
        keep_r = bool(self.chk_keep_radius.isChecked())
        return "complete", scope, keep_r


class AutoTuneResultDialog(QDialog):
    """Comparative podium dialog showing the best configuration per engine with live preview & undo."""

    def __init__(
        self,
        result: AutoTuneResult,
        on_preview_candidate: Callable[[DetectionParams], None],
        on_restore_previous: Callable[[], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Auto-Tune Results — Engine Podium")
        self.setMinimumWidth(680)
        self._result = result
        self._on_preview = on_preview_candidate
        self._on_restore = on_restore_previous
        self._restored = False

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        d = result.diagnostics
        pol_txt = "Dark spheres on bright background" if d.dark_objects else "Bright spheres on dark background"
        cancel_txt = "  <b>(Canceled early — showing best found so far)</b>" if result.canceled else ""
        summary = QLabel(
            f"<b>Tested:</b> {result.total_tested} configurations in {result.elapsed_s:.1f} s{cancel_txt}<br>"
            f"<b>Diagnostics:</b> Noise σ = {d.raw_noise_sigma:.1f}  |  "
            f"Polarity: {pol_txt}  |  "
            f"Initial radius probe: {d.est_min_r}–{d.est_max_r} px ({d.radius_source})"
        )
        summary.setWordWrap(True)
        summary.setStyleSheet(
            "background: #f0f4f8; border: 1px solid #cfd8dc; border-radius: 5px; padding: 8px;"
        )
        layout.addWidget(summary)

        hint = QLabel(
            "The winning configuration has already been applied (ranked strictly by unified Quality Q). "
            "Click any row below to preview another engine live on your image:"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #455a64;")
        layout.addWidget(hint)

        self.tbl_podium = QTableWidget(len(result.engine_podium), 6, self)
        self.tbl_podium.setHorizontalHeaderLabels(
            ["Rank", "Engine & Configuration", "Valid (N)", "Align (A)", "Cover (C)", "Quality (Q)"]
        )
        self.tbl_podium.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_podium.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col in (2, 3, 4, 5):
            self.tbl_podium.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_podium.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_podium.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tbl_podium.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_podium.setAlternatingRowColors(True)

        for row_i, cand in enumerate(result.engine_podium):
            self._fill_podium_row(row_i, cand)

        row_h = 28
        self.tbl_podium.verticalHeader().setDefaultSectionSize(row_h)
        self.tbl_podium.verticalHeader().setVisible(False)
        self.tbl_podium.setFixedHeight(min(200, 32 + max(1, len(result.engine_podium)) * row_h))
        if result.engine_podium:
            self.tbl_podium.selectRow(0)
        self.tbl_podium.cellClicked.connect(self._on_row_clicked)
        layout.addWidget(self.tbl_podium)

        btn_row = QHBoxLayout()
        btn_restore = QPushButton("Restore Previous Parameters")
        btn_restore.setToolTip("Undo Auto-Tune and revert to your exact parameters before Auto-Tune.")
        btn_restore.clicked.connect(self._handle_restore)
        btn_row.addWidget(btn_restore)
        btn_row.addStretch(1)

        btn_keep = QPushButton("Keep Selected")
        btn_keep.setObjectName("primaryBtn")
        btn_keep.setDefault(True)
        btn_keep.clicked.connect(self.accept)
        btn_row.addWidget(btn_keep)
        layout.addLayout(btn_row)

    def _fill_podium_row(self, row_i: int, cand: AutoTuneCandidate) -> None:
        rank_txt = f"#{row_i + 1}" + (" ★" if row_i == 0 else "")
        vals = [
            rank_txt,
            cand.label,
            str(cand.count),
            f"{cand.alignment_a:.3f}",
            f"{cand.coverage_c:.3f}",
            f"{cand.quality_q:.1f}",
        ]
        for col_i, txt in enumerate(vals):
            item = QTableWidgetItem(txt)
            if col_i in (0, 2, 3, 4, 5):
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if row_i == 0:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                item.setBackground(QColor("#e8f5e9"))
            self.tbl_podium.setItem(row_i, col_i, item)

    def _on_row_clicked(self, row_i: int, _col_i: int) -> None:
        if 0 <= row_i < len(self._result.engine_podium):
            self._restored = False
            self._on_preview(self._result.engine_podium[row_i].params)

    def _handle_restore(self) -> None:
        self._restored = True
        self._on_restore()
        self.reject()
