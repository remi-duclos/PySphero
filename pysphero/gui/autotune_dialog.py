"""Configuration and comparative podium dialogs for PySphero's 3-tier Auto-Tune."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QRadioButton,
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
    """Pre-launch dialog letting the user pick Fast / Thorough / Complete mode and scope."""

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
            f"(<b>{w}×{h} px</b>) using physics-based quality scoring (<b>A</b>, <b>C</b>, <b>Q</b>).<br>"
            "<i>Scale calibration, ROI cropping, and Stats/Style settings are never modified.</i>"
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        # Mode selection (Fast / Thorough / Complete)
        grp_mode = QGroupBox("Optimization Level")
        mv = QVBoxLayout(grp_mode)
        self._mode_group = QButtonGroup(self)

        self.rad_fast = QRadioButton()
        self.rad_thorough = QRadioButton()
        self.rad_complete = QRadioButton()
        self.rad_thorough.setChecked(True)

        self._mode_group.addButton(self.rad_fast)
        self._mode_group.addButton(self.rad_thorough)
        self._mode_group.addButton(self.rad_complete)

        self.lbl_fast_desc = QLabel(
            "   Image diagnostics + top targeted presets per engine + radial refinement."
        )
        self.lbl_thorough_desc = QLabel(
            "   6 cached preprocessings + fast full-parameter ascent (incl. instant shape/contrast/NMS sweep)."
        )
        self.lbl_complete_desc = QLabel(
            "   9 preprocessings + 2D coupled grids + preprocessing fine-tuning + local ±½-step fine-zoom."
        )
        for lbl in (self.lbl_fast_desc, self.lbl_thorough_desc, self.lbl_complete_desc):
            lbl.setStyleSheet("color: #546e7a; font-size: 11px; margin-bottom: 4px;")
            lbl.setWordWrap(True)

        mv.addWidget(self.rad_fast)
        mv.addWidget(self.lbl_fast_desc)
        mv.addWidget(self.rad_thorough)
        mv.addWidget(self.lbl_thorough_desc)
        mv.addWidget(self.rad_complete)
        mv.addWidget(self.lbl_complete_desc)
        layout.addWidget(grp_mode)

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
        lo_f, hi_f = estimate_autotune_seconds(self._roi_shape, "fast", scope)
        lo_t, hi_t = estimate_autotune_seconds(self._roi_shape, "thorough", scope)
        lo_c, hi_c = estimate_autotune_seconds(self._roi_shape, "complete", scope)
        self.rad_fast.setText(f"Fast  ({_fmt_eta(lo_f, hi_f)})")
        self.rad_thorough.setText(f"Thorough — Recommended  ({_fmt_eta(lo_t, hi_t)})")
        self.rad_complete.setText(f"Complete  ({_fmt_eta(lo_c, hi_c)})")

    def selected_options(self) -> tuple[str, str, bool]:
        if self.rad_fast.isChecked():
            mode = "fast"
        elif self.rad_complete.isChecked():
            mode = "complete"
        else:
            mode = "thorough"
        scope = str(self.cmb_scope.currentData() or "all")
        keep_r = bool(self.chk_keep_radius.isChecked())
        return mode, scope, keep_r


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
            f"<b>Mode:</b> {result.mode.capitalize()}  |  "
            f"<b>Tested:</b> {result.total_tested} configurations in {result.elapsed_s:.1f} s{cancel_txt}<br>"
            f"<b>Diagnostics:</b> Noise σ = {d.raw_noise_sigma:.1f}  |  "
            f"Polarity: {pol_txt}  |  "
            f"Radius bounds: {d.est_min_r}–{d.est_max_r} px ({d.radius_source})"
        )
        summary.setWordWrap(True)
        summary.setStyleSheet(
            "background: #f0f4f8; border: 1px solid #cfd8dc; border-radius: 5px; padding: 8px;"
        )
        layout.addWidget(summary)

        hint = QLabel(
            "The winning configuration has already been applied. Click any row below to preview "
            "another engine live on your image:"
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
            if col_i != 1:
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if row_i == 0:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                item.setBackground(QColor("#e8f5e9"))
            self.tbl_podium.setItem(row_i, col_i, item)

    def _on_row_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._result.engine_podium):
            self._restored = False
            self._on_preview(self._result.engine_podium[row].params)

    def _handle_restore(self) -> None:
        self._restored = True
        self._on_restore()
        self.reject()
