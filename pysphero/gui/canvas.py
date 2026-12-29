"""Embedded Matplotlib widgets with themed toolbars and interactive tools (2-click calibration, add/delete)."""

from __future__ import annotations

import math
from collections.abc import Callable

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from .theme import get_palette, svg_icon

# Keep only essential navigation tools in the embedded Matplotlib toolbar (hide Subplots & Customize)
_MPL_HIDDEN_ACTIONS = {"subplots", "configure_subplots", "customize", "edit_parameters"}
_MPL_ICON_MAP = {
    "home": "home",
    "back": "arrow-left",
    "forward": "arrow-right",
    "pan": "move",
    "zoom": "zoom-in",
    "save_figure": "save",
}


def _style_mpl_toolbar(toolbar: NavigationToolbar2QT, dark: bool = False) -> None:
    """Apply clean vector icons, hide cluttered subplots/customize actions, and sync with theme."""
    pal = get_palette(dark)
    toolbar.setIconSize(QSize(15, 15))
    toolbar.setStyleSheet(
        f"QToolBar {{ background: transparent; border: none; spacing: 2px; padding: 1px 2px; }}"
        f"QLabel {{ color: {pal.text_muted}; font-size: 8pt; padding-left: 6px; }}"
    )
    actions_dict = getattr(toolbar, "_actions", {})
    for key, act in actions_dict.items():
        if key in _MPL_HIDDEN_ACTIONS:
            act.setVisible(False)
        elif key in _MPL_ICON_MAP:
            act.setIcon(svg_icon(_MPL_ICON_MAP[key], pal.text_secondary, size=15))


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
    """Image canvas with clean zoom/pan toolbar and interactive modes (calibration, delete, add)."""

    calibration_completed = Signal(float, tuple, tuple)  # dist_px, p1, p2
    calibration_point_added = Signal(list)  # list[tuple[float, float]]
    crop_margins_changed = Signal(int, int, int, int)  # top, bottom, left, right (full-image px)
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
        layout.setSpacing(0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, stretch=1)

        self.mode: str = "view"  # "view", "calibrate", "crop", "delete", "add"
        self.calib_points: list[tuple[float, float]] = []
        self._drag_center: tuple[float, float] | None = None
        self._preview_circle: Circle | None = None

        # 4-edge interactive crop bar state (full-image coordinates)
        self._crop_img_shape: tuple[int, int] | None = None  # (height, width)
        self._crop_margins: list[int] = [0, 0, 0, 0]  # [top, bottom, left, right]
        self._active_crop_edge: str | None = None
        self._hover_crop_edge: str | None = None
        self._crop_artists: dict[str, object] = {}

        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self.apply_theme(dark=False)

    def apply_theme(self, dark: bool = False) -> None:
        """Keep classic white Matplotlib figure styling while theming the SVG toolbar."""
        self.figure.patch.set_facecolor("#ffffff")
        self.ax.set_facecolor("#ffffff")
        self.ax.tick_params(colors="#000000")
        self.ax.xaxis.label.set_color("#000000")
        self.ax.yaxis.label.set_color("#000000")
        for sp in self.ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#000000")
        _style_mpl_toolbar(self.toolbar, dark=dark)
        self.canvas.draw_idle()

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
        self._active_crop_edge = None
        self._hover_crop_edge = None
        if mode != "crop":
            self._clear_crop_overlay()
            self.canvas.unsetCursor()

    def _clear_preview(self) -> None:
        if self._preview_circle is not None:
            try:
                self._preview_circle.remove()
            except Exception:
                pass
            self._preview_circle = None

    def _clear_crop_overlay(self) -> None:
        for artist in self._crop_artists.values():
            try:
                artist.remove()  # type: ignore[attr-defined]
            except Exception:
                pass
        self._crop_artists.clear()

    def set_crop_overlay(
        self, img_h: int, img_w: int, top: int, bottom: int, left: int, right: int
    ) -> None:
        """Draw or update 4 draggable crop bars and shaded excluded regions on the full image."""
        if img_h < 10 or img_w < 10:
            return
        self._crop_img_shape = (int(img_h), int(img_w))
        t = max(0, min(img_h - 10, int(top)))
        b = max(0, min(img_h - t - 10, int(bottom)))
        l = max(0, min(img_w - 10, int(left)))
        r = max(0, min(img_w - l - 10, int(right)))
        self._crop_margins = [t, b, l, r]

        # Recreate artists if ax.clear() wiped previous ones
        needs_create = (
            not self._crop_artists
            or self._crop_artists.get("line_top") not in self.ax.lines
        )
        if needs_create:
            self._crop_artists.clear()
            shade_kw = dict(facecolor=(0.0, 0.0, 0.0, 0.44), edgecolor="none", zorder=8)
            for key in ("shade_top", "shade_bottom", "shade_left", "shade_right"):
                rect = Rectangle((0.0, 0.0), 0.0, 0.0, **shade_kw)
                self.ax.add_patch(rect)
                self._crop_artists[key] = rect

            for key in ("line_top", "line_bottom", "line_left", "line_right"):
                ln = Line2D(
                    [0.0, 0.0],
                    [0.0, 0.0],
                    color="#00e5ff",
                    linewidth=2.2,
                    linestyle="-",
                    zorder=10,
                    clip_on=False,
                )
                self.ax.add_line(ln)
                self._crop_artists[key] = ln

            for key in ("handle_top", "handle_bottom", "handle_left", "handle_right"):
                hl = Line2D(
                    [0.0, 0.0],
                    [0.0, 0.0],
                    color="#ffffff",
                    linewidth=6.0,
                    solid_capstyle="round",
                    zorder=11,
                    clip_on=False,
                )
                self.ax.add_line(hl)
                self._crop_artists[key] = hl

        self._update_crop_artists()
        self.canvas.draw_idle()

    def _update_crop_artists(self) -> None:
        if self._crop_img_shape is None or not self._crop_artists:
            return
        img_h, img_w = self._crop_img_shape
        t, b, l, r = self._crop_margins
        y_top = float(t)
        y_bot = float(img_h - b)
        x_left = float(l)
        x_right = float(img_w - r)
        roi_w = max(1.0, x_right - x_left)
        roi_h = max(1.0, y_bot - y_top)

        # 4 non-overlapping shaded curtains outside the active ROI
        st: Rectangle = self._crop_artists["shade_top"]  # type: ignore[assignment]
        sb: Rectangle = self._crop_artists["shade_bottom"]  # type: ignore[assignment]
        sl: Rectangle = self._crop_artists["shade_left"]  # type: ignore[assignment]
        sr: Rectangle = self._crop_artists["shade_right"]  # type: ignore[assignment]

        st.set_xy((0.0, 0.0))
        st.set_width(float(img_w))
        st.set_height(y_top)

        sb.set_xy((0.0, y_bot))
        sb.set_width(float(img_w))
        sb.set_height(float(b))

        sl.set_xy((0.0, y_top))
        sl.set_width(x_left)
        sl.set_height(roi_h)

        sr.set_xy((x_right, y_top))
        sr.set_width(float(r))
        sr.set_height(roi_h)

        # 4 border bars + centered grab handles on each edge
        cx = 0.5 * (x_left + x_right)
        cy = 0.5 * (y_top + y_bot)
        hw = min(roi_w * 0.22, max(12.0, float(img_w) * 0.045))
        hh = min(roi_h * 0.22, max(12.0, float(img_h) * 0.045))

        coords = {
            "top": ([x_left, x_right], [y_top, y_top], [cx - hw, cx + hw], [y_top, y_top]),
            "bottom": ([x_left, x_right], [y_bot, y_bot], [cx - hw, cx + hw], [y_bot, y_bot]),
            "left": ([x_left, x_left], [y_top, y_bot], [x_left, x_left], [cy - hh, cy + hh]),
            "right": ([x_right, x_right], [y_top, y_bot], [x_right, x_right], [cy - hh, cy + hh]),
        }
        hi_edge = self._active_crop_edge or self._hover_crop_edge
        for edge, (lx, ly, hx, hy) in coords.items():
            is_hi = edge == hi_edge
            ln: Line2D = self._crop_artists[f"line_{edge}"]  # type: ignore[assignment]
            hl: Line2D = self._crop_artists[f"handle_{edge}"]  # type: ignore[assignment]
            ln.set_data(lx, ly)
            ln.set_color("#facc15" if is_hi else "#00e5ff")
            ln.set_linewidth(3.0 if is_hi else 2.2)
            hl.set_data(hx, hy)
            hl.set_color("#facc15" if is_hi else "#ffffff")
            hl.set_linewidth(7.0 if is_hi else 5.5)

    def _hit_test_crop_edge(self, event) -> str | None:
        """Return 'top', 'bottom', 'left', or 'right' if pointer is within 14 screen px of a bar."""
        if self._crop_img_shape is None or event.x is None or event.y is None:
            return None
        img_h, img_w = self._crop_img_shape
        t, b, l, r = self._crop_margins
        y_top = float(t)
        y_bot = float(img_h - b)
        x_left = float(l)
        x_right = float(img_w - r)

        trans = self.ax.transData.transform
        p_tl = trans((x_left, y_top))
        p_br = trans((x_right, y_bot))
        sx_min, sx_max = min(p_tl[0], p_br[0]), max(p_tl[0], p_br[0])
        sy_min, sy_max = min(p_tl[1], p_br[1]), max(p_tl[1], p_br[1])
        # Note: y-axis is inverted (0 at top -> larger screen y), so p_tl[1] is top edge on screen
        sy_top = float(p_tl[1])
        sy_bot = float(p_br[1])
        sx_left = float(p_tl[0])
        sx_right = float(p_br[0])

        mx, my = float(event.x), float(event.y)
        tol = 14.0
        candidates: list[tuple[float, str]] = []
        if (sx_min - tol) <= mx <= (sx_max + tol):
            dt = abs(my - sy_top)
            if dt <= tol:
                candidates.append((dt, "top"))
            db = abs(my - sy_bot)
            if db <= tol:
                candidates.append((db, "bottom"))
        if (sy_min - tol) <= my <= (sy_max + tol):
            dl = abs(mx - sx_left)
            if dl <= tol:
                candidates.append((dl, "left"))
            dr = abs(mx - sx_right)
            if dr <= tol:
                candidates.append((dr, "right"))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    def _toolbar_active(self) -> bool:
        return bool(getattr(self.toolbar, "mode", ""))

    def _on_press(self, event) -> None:
        if event.button != 1 or self._toolbar_active():
            return

        if self.mode == "crop":
            edge = self._hit_test_crop_edge(event)
            if edge is not None:
                self._active_crop_edge = edge
                self._hover_crop_edge = edge
                self._update_crop_artists()
                self.canvas.draw_idle()
            return

        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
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
        if self.mode == "crop":
            if self._toolbar_active():
                return
            if self._active_crop_edge is not None and self._crop_img_shape is not None:
                if event.x is None or event.y is None:
                    return
                img_h, img_w = self._crop_img_shape
                dx, dy = self.ax.transData.inverted().transform((float(event.x), float(event.y)))
                t, b, l, r = self._crop_margins
                min_span = 10
                if self._active_crop_edge == "top":
                    t = max(0, min(img_h - b - min_span, int(round(dy))))
                elif self._active_crop_edge == "bottom":
                    b = max(0, min(img_h - t - min_span, int(round(img_h - dy))))
                elif self._active_crop_edge == "left":
                    l = max(0, min(img_w - r - min_span, int(round(dx))))
                elif self._active_crop_edge == "right":
                    r = max(0, min(img_w - l - min_span, int(round(img_w - dx))))
                if [t, b, l, r] != self._crop_margins:
                    self._crop_margins = [t, b, l, r]
                    self._update_crop_artists()
                    self.canvas.draw_idle()
                    self.crop_margins_changed.emit(t, b, l, r)
                return

            edge = self._hit_test_crop_edge(event)
            if edge in ("top", "bottom"):
                self.canvas.setCursor(Qt.CursorShape.SizeVerCursor)
            elif edge in ("left", "right"):
                self.canvas.setCursor(Qt.CursorShape.SizeHorCursor)
            else:
                self.canvas.unsetCursor()
            if edge != self._hover_crop_edge:
                self._hover_crop_edge = edge
                self._update_crop_artists()
                self.canvas.draw_idle()
            return

        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return
        if self.mode != "add" or self._drag_center is None or self._preview_circle is None:
            return
        cx, cy = self._drag_center
        r = max(1.0, math.hypot(float(event.xdata) - cx, float(event.ydata) - cy))
        self._preview_circle.set_radius(r)
        self.canvas.draw_idle()

    def _on_release(self, event) -> None:
        if self.mode == "crop":
            if self._active_crop_edge is not None:
                self._active_crop_edge = None
                self._update_crop_artists()
                self.canvas.draw_idle()
                t, b, l, r = self._crop_margins
                self.crop_margins_changed.emit(t, b, l, r)
            return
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
    """Embedded Matplotlib canvas for particle size distribution plots with themed toolbar."""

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
        self.apply_theme(dark=False)

    def apply_theme(self, dark: bool = False) -> None:
        """Keep classic white 4-spine Matplotlib figure styling while theming the SVG toolbar."""
        self.figure.patch.set_facecolor("#ffffff")
        self.ax.set_facecolor("#ffffff")
        self.ax.tick_params(colors="#000000")
        self.ax.xaxis.label.set_color("#000000")
        self.ax.yaxis.label.set_color("#000000")
        for sp in self.ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#000000")
        _style_mpl_toolbar(self.toolbar, dark=dark)
        self.canvas.draw_idle()

    def reset_nav_history(self) -> None:
        """Reset Matplotlib navigation stack after redrawing the distribution plot."""
        self.toolbar.update()

    def refresh(self) -> None:
        self.canvas.draw_idle()
