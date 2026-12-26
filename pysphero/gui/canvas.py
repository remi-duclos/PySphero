"""Embedded Matplotlib widgets with interactive tools (2-click calibration, add/delete spheres)."""

from __future__ import annotations

import math
from collections.abc import Callable

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget


class _ImageNavigationToolbar(NavigationToolbar2QT):
    """NavigationToolbar2QT whose Home button reliably restores exact full-ROI bounds."""

    def __init__(
        self,
        canvas: FigureCanvasQTAgg,
        parent: QWidget,
        home_callback: Callable[[], bool] | None = None,
    ) -> None:
        super().__init__(canvas, parent)
        self._home_callback = home_callback

    def home(self, *args) -> None:
        if self._home_callback is not None and self._home_callback():
            return
        super().home(*args)


class InteractiveImageCanvas(QWidget):
    """Image canvas with zoom/pan toolbar and interactive modes (calibration, delete, add)."""

    calibration_completed = Signal(float, tuple, tuple)  # dist_px, p1, p2
    calibration_point_added = Signal(list)  # list[tuple[float, float]]
    delete_particle_requested = Signal(float, float)  # x_px, y_px
    add_particle_requested = Signal(float, float, float)  # x_px, y_px, radius_px

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=(7, 6), dpi=100)
        self.figure.subplots_adjust(left=0.09, right=0.98, top=0.98, bottom=0.11)
        self.ax = self.figure.add_subplot(1, 1, 1)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self._home_bounds: tuple[float, float, float, float] | None = None
        self.toolbar = _ImageNavigationToolbar(
            self.canvas, self, home_callback=self.reset_to_home
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, stretch=1)

        self.mode: str = "view"  # "view", "calibrate", "delete", "add"
        self.calib_points: list[tuple[float, float]] = []
        self._drag_center: tuple[float, float] | None = None
        self._preview_circle: Circle | None = None

        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)

    def deactivate_toolbar_tools(self) -> None:
        """Turn off any active Matplotlib zoom/pan tool without altering the current view."""
        tb_mode = getattr(self.toolbar, "mode", None)
        mode_name = str(getattr(tb_mode, "name", tb_mode) or "").lower()
        if "zoom" in mode_name:
            self.toolbar.zoom()
        elif "pan" in mode_name:
            self.toolbar.pan()

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        if mode != "view":
            self.deactivate_toolbar_tools()
        self.calib_points.clear()
        self._clear_preview()
        self._drag_center = None

    def _clear_preview(self) -> None:
        if self._preview_circle is not None:
            try:
                self._preview_circle.remove()
            except Exception:
                pass
            self._preview_circle = None

    def _toolbar_active(self) -> bool:
        return bool(getattr(self.toolbar, "mode", ""))

    def _on_press(self, event) -> None:
        if event.inaxes != self.ax or event.button != 1:
            return
        if self._toolbar_active():
            return
        if event.xdata is None or event.ydata is None:
            return

        x, y = float(event.xdata), float(event.ydata)

        if self.mode == "calibrate":
            self.calib_points.append((x, y))
            self.calibration_point_added.emit(list(self.calib_points))
            if len(self.calib_points) == 2:
                p1, p2 = self.calib_points[0], self.calib_points[1]
                dist_px = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                self.calibration_completed.emit(dist_px, p1, p2)
                self.calib_points.clear()
        elif self.mode == "delete":
            self.delete_particle_requested.emit(x, y)
        elif self.mode == "add":
            self._drag_center = (x, y)
            self._clear_preview()
            self._preview_circle = Circle(
                (x, y),
                1.0,
                fill=False,
                edgecolor="#00e5ff",
                linewidth=2.0,
                linestyle="--",
            )
            self.ax.add_patch(self._preview_circle)
            self.canvas.draw_idle()

    def _on_motion(self, event) -> None:
        if self.mode != "add" or self._drag_center is None or self._preview_circle is None:
            return
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return
        cx, cy = self._drag_center
        r = max(1.0, math.hypot(float(event.xdata) - cx, float(event.ydata) - cy))
        self._preview_circle.set_radius(r)
        self.canvas.draw_idle()

    def _on_release(self, event) -> None:
        if self.mode != "add" or self._drag_center is None:
            return
        cx, cy = self._drag_center
        self._drag_center = None
        self._clear_preview()

        if event.inaxes == self.ax and event.xdata is not None and event.ydata is not None:
            r = math.hypot(float(event.xdata) - cx, float(event.ydata) - cy)
            if r >= 1.5:
                self.add_particle_requested.emit(cx, cy, r)
        self.canvas.draw_idle()

    def set_home_bounds(self, width: int, height: int, reset_history: bool = False) -> None:
        """Record exact full-ROI limits (0, W, H, 0) for the toolbar Home button."""
        self._home_bounds = (0.0, float(width), float(height), 0.0)
        if reset_history:
            self.toolbar.update()
            self.toolbar.push_current()

    def reset_to_home(self) -> bool:
        """Restore exact full-ROI view and reset navigation history."""
        if self._home_bounds is None:
            return False
        x0, x1, y0, y1 = self._home_bounds
        self.ax.set_xlim(x0, x1)
        self.ax.set_ylim(y0, y1)
        self.toolbar.update()
        self.toolbar.push_current()
        self.canvas.draw_idle()
        return True

    def refresh(self) -> None:
        self.canvas.draw_idle()


class PlotCanvas(QWidget):
    """Embedded Matplotlib canvas for particle size distribution plots."""

    def __init__(self, parent: QWidget | None = None, top_margin: float = 0.92) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=(7, 6), dpi=100)
        self.figure.subplots_adjust(left=0.11, right=0.98, top=top_margin, bottom=0.11)
        self.ax = self.figure.add_subplot(1, 1, 1)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, stretch=1)

    def reset_nav_history(self) -> None:
        """Reset Matplotlib navigation stack after redrawing the distribution plot."""
        self.toolbar.update()

    def refresh(self) -> None:
        self.canvas.draw_idle()
