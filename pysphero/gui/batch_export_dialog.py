"""Batch export options dialog for PySphero."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..export import BatchExportOptions
from ..models import get_unit_spec


class BatchExportDialog(QDialog):
    """Modal dialog letting the user pick which aggregated and/or per-image batch files to export."""

    def __init__(
        self,
        image_count: int,
        default_dir: str,
        display_unit: str = "um",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export Batch Results")
        self.setMinimumWidth(520)
        self._image_count = max(0, int(image_count))

        sym = str(get_unit_spec(display_unit)["symbol"])
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # Output directory selector
        dir_row = QHBoxLayout()
        dir_row.addWidget(QLabel("Output folder:"))
        self.txt_out_dir = QLineEdit(default_dir)
        self.txt_out_dir.textChanged.connect(self._update_export_btn)
        dir_row.addWidget(self.txt_out_dir, stretch=1)
        btn_browse = QPushButton("Browse…")
        btn_browse.clicked.connect(self._browse_folder)
        dir_row.addWidget(btn_browse)
        layout.addLayout(dir_row)

        # Group 1: Aggregated exports (all images combined)
        grp_all = QGroupBox("Aggregated Data (All Images Combined)")
        av = QVBoxLayout(grp_all)

        self.chk_global_dist = QCheckBox("Aggregated size distribution plot (600 dpi PNG)")
        self.chk_global_particles = QCheckBox(
            f"Aggregated particles CSV (Image, ID, X (px), Y (px), Radius (px), Diameter ({sym}), Border Excl)"
        )
        self.chk_global_metrics = QCheckBox(
            "Aggregated metrics CSV (Valid particle count, Border-excluded, Mean diameter, Dn/Dv, …)"
        )
        self.chk_report_json = QCheckBox(
            "Batch JSON report (full metrics && exact reproducible parameters)"
        )
        for chk in (
            self.chk_global_dist,
            self.chk_global_particles,
            self.chk_global_metrics,
            self.chk_report_json,
        ):
            chk.setChecked(True)
            chk.toggled.connect(self._update_export_btn)
            av.addWidget(chk)
        layout.addWidget(grp_all)

        # Group 2: Per-image exports (saved inside per_image/ subfolder)
        img_word = "image" if self._image_count == 1 else "images"
        grp_per = QGroupBox(f"Per-Image Data ({self._image_count} {img_word} — saved in per_image/ subfolder)")
        pv = QVBoxLayout(grp_per)

        self.chk_img_dist = QCheckBox("Size distribution plot for each image (600 dpi PNG)")
        self.chk_img_particles = QCheckBox(
            f"Particles CSV for each image (ID, X (px), Y (px), Radius (px), Diameter ({sym}), Border Excl)"
        )
        self.chk_img_metrics = QCheckBox(
            "Metrics CSV for each image (Valid particle count, Border-excluded, Mean diameter, Dn/Dv, …)"
        )
        for chk in (self.chk_img_dist, self.chk_img_particles, self.chk_img_metrics):
            chk.setChecked(False)
            chk.toggled.connect(self._update_export_btn)
            pv.addWidget(chk)
        layout.addWidget(grp_per)

        # Quick selection presets
        quick_row = QHBoxLayout()
        btn_all = QPushButton("Select All")
        btn_all.clicked.connect(lambda: self._set_all(True))
        btn_agg = QPushButton("Aggregated Only")
        btn_agg.clicked.connect(self._set_aggregated_only)
        btn_none = QPushButton("Clear All")
        btn_none.clicked.connect(lambda: self._set_all(False))
        quick_row.addWidget(btn_all)
        quick_row.addWidget(btn_agg)
        quick_row.addWidget(btn_none)
        quick_row.addStretch(1)
        layout.addLayout(quick_row)

        # Action buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        self.btn_export = QPushButton("Export")
        self.btn_export.setObjectName("primaryBtn")
        self.btn_export.setDefault(True)
        self.btn_export.clicked.connect(self.accept)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(self.btn_export)
        layout.addLayout(btn_row)

        self._update_export_btn()

    def _browse_folder(self) -> None:
        start = self.txt_out_dir.text().strip() or str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "Select Output Folder for Batch Results", start)
        if chosen:
            self.txt_out_dir.setText(chosen)

    def _all_checkboxes(self) -> list[QCheckBox]:
        return [
            self.chk_global_dist,
            self.chk_global_particles,
            self.chk_global_metrics,
            self.chk_report_json,
            self.chk_img_dist,
            self.chk_img_particles,
            self.chk_img_metrics,
        ]

    def _set_all(self, checked: bool) -> None:
        for chk in self._all_checkboxes():
            chk.setChecked(checked)

    def _set_aggregated_only(self) -> None:
        self.chk_global_dist.setChecked(True)
        self.chk_global_particles.setChecked(True)
        self.chk_global_metrics.setChecked(True)
        self.chk_report_json.setChecked(True)
        self.chk_img_dist.setChecked(False)
        self.chk_img_particles.setChecked(False)
        self.chk_img_metrics.setChecked(False)

    def _update_export_btn(self) -> None:
        has_dir = bool(self.txt_out_dir.text().strip())
        has_any = any(chk.isChecked() for chk in self._all_checkboxes())
        self.btn_export.setEnabled(has_dir and has_any)

    def selected_output_dir(self) -> Path:
        return Path(self.txt_out_dir.text().strip())

    def selected_options(self) -> BatchExportOptions:
        return BatchExportOptions(
            global_distribution=bool(self.chk_global_dist.isChecked()),
            global_particles_csv=bool(self.chk_global_particles.isChecked()),
            global_metrics_csv=bool(self.chk_global_metrics.isChecked()),
            per_image_distribution=bool(self.chk_img_dist.isChecked()),
            per_image_particles_csv=bool(self.chk_img_particles.isChecked()),
            per_image_metrics_csv=bool(self.chk_img_metrics.isChecked()),
            report_json=bool(self.chk_report_json.isChecked()),
        )
