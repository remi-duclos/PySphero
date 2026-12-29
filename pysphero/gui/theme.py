"""Modern Light & Dark Design System and crisp inline SVG icon library for PySphero.

Zero external dependencies: uses PySide6.QtSvg (included in PySide6-Essentials) to
render HiDPI-crisp 24x24 vector icons tinted dynamically to the active theme palette.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer

from .. import get_asset_path


@dataclass(frozen=True)
class ThemePalette:
    """Semantic color tokens for Light and Dark modes (aligned with PySphero's navy/teal brand)."""

    name: str
    is_dark: bool
    bg_app: str
    bg_surface: str
    bg_elevated: str
    bg_subtle: str
    bg_hover: str
    border: str
    border_strong: str
    text_primary: str
    text_secondary: str
    text_muted: str
    accent: str
    accent_hover: str
    accent_soft: str
    accent_text: str
    teal: str
    teal_hover: str
    success: str
    success_hover: str
    success_soft: str
    warning_bg: str
    warning_border: str
    warning_text: str
    danger_text: str
    table_alt: str
    table_grid: str
    mpl_fig_bg: str
    mpl_ax_bg: str
    mpl_spine: str
    mpl_grid: str
    mpl_text: str


LIGHT_PALETTE = ThemePalette(
    name="light",
    is_dark=False,
    bg_app="#f1f5f9",
    bg_surface="#ffffff",
    bg_elevated="#f8fafc",
    bg_subtle="#e2e8f0",
    bg_hover="#eff6ff",
    border="#e2e8f0",
    border_strong="#cbd5e1",
    text_primary="#0f172a",
    text_secondary="#475569",
    text_muted="#94a3b8",
    accent="#0284c7",
    accent_hover="#0369a1",
    accent_soft="#e0f2fe",
    accent_text="#075985",
    teal="#0d9488",
    teal_hover="#0f766e",
    success="#16a34a",
    success_hover="#15803d",
    success_soft="#dcfce7",
    warning_bg="#fffbeb",
    warning_border="#f59e0b",
    warning_text="#b45309",
    danger_text="#dc2626",
    table_alt="#f8fafc",
    table_grid="#edf2f7",
    mpl_fig_bg="#ffffff",
    mpl_ax_bg="#ffffff",
    mpl_spine="#cbd5e1",
    mpl_grid="#e2e8f0",
    mpl_text="#1e293b",
)

DARK_PALETTE = ThemePalette(
    name="dark",
    is_dark=True,
    bg_app="#0b1120",
    bg_surface="#131c2e",
    bg_elevated="#1b263b",
    bg_subtle="#24324a",
    bg_hover="#1e3a5f",
    border="#263449",
    border_strong="#364966",
    text_primary="#f1f5f9",
    text_secondary="#94a3b8",
    text_muted="#64748b",
    accent="#38bdf8",
    accent_hover="#0ea5e9",
    accent_soft="#0c2d48",
    accent_text="#7dd3fc",
    teal="#14b8a6",
    teal_hover="#0d9488",
    success="#22c55e",
    success_hover="#16a34a",
    success_soft="#0f2f1f",
    warning_bg="#2b2111",
    warning_border="#d97706",
    warning_text="#fbbf24",
    danger_text="#f87171",
    table_alt="#172236",
    table_grid="#213047",
    mpl_fig_bg="#131c2e",
    mpl_ax_bg="#0f172a",
    mpl_spine="#334155",
    mpl_grid="#263449",
    mpl_text="#e2e8f0",
)


def get_palette(dark: bool = False) -> ThemePalette:
    """Return the Light or Dark ThemePalette."""
    return DARK_PALETTE if dark else LIGHT_PALETTE


def build_qt_palette(dark: bool = False) -> QPalette:
    """Build a matching Qt QPalette so native checkmarks, arrows, and menus match the theme."""
    p = get_palette(dark)
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(p.bg_app))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(p.text_primary))
    pal.setColor(QPalette.ColorRole.Base, QColor(p.bg_surface))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(p.table_alt))
    pal.setColor(QPalette.ColorRole.Text, QColor(p.text_primary))
    pal.setColor(QPalette.ColorRole.Button, QColor(p.bg_elevated))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(p.text_primary))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(p.accent))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#0b1120" if dark else "#ffffff"))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(p.bg_surface))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(p.text_primary))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(p.text_muted))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(p.text_muted))
    return pal


def build_stylesheet(dark: bool = False) -> str:
    """Generate the complete modern Qt stylesheet for Light or Dark mode."""
    p = get_palette(dark)
    accent_btn_fg = "#0b1120" if p.is_dark else "#ffffff"
    teal_btn_fg = "#042f2e" if p.is_dark else "#ffffff"
    success_btn_fg = "#052e16" if p.is_dark else "#ffffff"
    disabled_bg = "#1e293b" if p.is_dark else "#f1f5f9"
    disabled_fg = "#475569" if p.is_dark else "#94a3b8"
    disabled_border = "#1e293b" if p.is_dark else "#e2e8f0"
    suffix = "dark" if p.is_dark else "light"
    up_arrow_url = get_asset_path(f"icons/arrow_up_{suffix}.svg").resolve().as_posix()
    down_arrow_url = get_asset_path(f"icons/arrow_down_{suffix}.svg").resolve().as_posix()

    return f"""
QMainWindow, QDialog {{
    background-color: {p.bg_app};
    color: {p.text_primary};
    font-family: "Segoe UI", "Inter", system-ui, sans-serif;
    font-size: 9.5pt;
}}
QWidget {{
    color: {p.text_primary};
}}
QToolBar {{
    background-color: {p.bg_surface};
    border: none;
    border-bottom: 1px solid {p.border};
    spacing: 6px;
    padding: 6px 10px;
}}
QToolBar::separator {{
    background-color: {p.border};
    width: 1px;
    margin: 4px 6px;
}}
QToolButton {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 5px 9px;
    color: {p.text_primary};
    font-weight: 500;
}}
QToolButton:hover {{
    background-color: {p.bg_hover};
    border-color: {p.border_strong};
}}
QToolButton:pressed, QToolButton:checked {{
    background-color: {p.accent_soft};
    border-color: {p.accent};
    color: {p.accent_text};
}}
QToolButton:disabled {{
    color: {disabled_fg};
}}

/* Sidebar & Cards */
QGroupBox {{
    font-weight: 600;
    font-size: 8.5pt;
    color: {p.text_secondary};
    border: 1px solid {p.border};
    border-radius: 8px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    background-color: {p.bg_surface};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    top: 1px;
    padding: 0 6px;
    background-color: {p.bg_surface};
    color: {p.text_secondary};
}}

/* Modern Underline Tabs */
QTabWidget::pane {{
    border: 1px solid {p.border};
    background-color: {p.bg_surface};
    border-radius: 8px;
    top: -1px;
}}
QTabBar::tab {{
    background-color: transparent;
    color: {p.text_secondary};
    border: none;
    border-bottom: 2.5px solid transparent;
    padding: 7px 14px;
    margin-right: 2px;
    font-weight: 600;
}}
QTabWidget#sidebarTabs > QTabBar::tab {{
    padding: 6px 10px;
    margin-right: 1px;
}}
QTabBar::tab:hover {{
    color: {p.text_primary};
    background-color: {p.bg_elevated};
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}}
QTabBar::tab:selected {{
    color: {p.accent};
    border-bottom: 2.5px solid {p.accent};
}}

/* Buttons */
QPushButton {{
    background-color: {p.bg_surface};
    border: 1px solid {p.border_strong};
    border-radius: 6px;
    padding: 5px 11px;
    color: {p.text_primary};
    font-weight: 500;
}}
QPushButton:hover {{
    background-color: {p.bg_hover};
    border-color: {p.accent};
}}
QPushButton:pressed {{
    background-color: {p.accent_soft};
}}
QPushButton:checked {{
    background-color: {p.accent};
    color: {accent_btn_fg};
    border-color: {p.accent};
    font-weight: 600;
}}
QPushButton:disabled {{
    background-color: {disabled_bg};
    border-color: {disabled_border};
    color: {disabled_fg};
}}

/* Segmented Mode Pill Buttons */
QFrame#modePillContainer {{
    background-color: {p.bg_elevated};
    border: 1px solid {p.border};
    border-radius: 8px;
    padding: 2px;
}}
QPushButton[segmented="true"] {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 4px 10px;
    color: {p.text_secondary};
    font-weight: 500;
}}
QPushButton[segmented="true"]:hover {{
    background-color: {p.bg_surface};
    color: {p.text_primary};
}}
QPushButton[segmented="true"]:checked {{
    background-color: {p.accent};
    color: {accent_btn_fg};
    border-color: {p.accent};
    font-weight: 600;
}}

/* Style Strip Frame */
QFrame#styleStrip {{
    background-color: {p.bg_elevated};
    border: 1px solid {p.border};
    border-radius: 8px;
    padding: 3px 8px;
}}
QPushButton[swatch="true"] {{
    background-color: {p.bg_surface};
    border: 1px solid {p.border_strong};
    border-radius: 6px;
    padding: 3px 9px;
    color: {p.text_primary};
    font-weight: 500;
}}
QPushButton[swatch="true"]:hover {{
    border-color: {p.accent};
    background-color: {p.bg_hover};
}}

/* Semantic Action Buttons */
QPushButton#primaryBtn {{
    background-color: {p.accent};
    color: {accent_btn_fg};
    border: 1px solid {p.accent};
    font-weight: 600;
}}
QPushButton#primaryBtn:hover {{
    background-color: {p.accent_hover};
    border-color: {p.accent_hover};
}}
QPushButton#primaryBtn:disabled {{
    background-color: {disabled_bg};
    border-color: {disabled_border};
    color: {disabled_fg};
}}
QPushButton#autotuneBtn {{
    background-color: {p.teal};
    color: {teal_btn_fg};
    border: 1px solid {p.teal};
    font-weight: 600;
}}
QPushButton#autotuneBtn:hover {{
    background-color: {p.teal_hover};
    border-color: {p.teal_hover};
}}
QPushButton#autotuneBtn:disabled {{
    background-color: {disabled_bg};
    border-color: {disabled_border};
    color: {disabled_fg};
}}
QPushButton#exportBtn {{
    background-color: {p.success};
    color: {success_btn_fg};
    border: 1px solid {p.success};
    font-weight: 600;
}}
QPushButton#exportBtn:hover {{
    background-color: {p.success_hover};
    border-color: {p.success_hover};
}}
QPushButton#exportBtn:disabled {{
    background-color: {disabled_bg};
    border-color: {disabled_border};
    color: {disabled_fg};
}}
QPushButton#ghostBtn {{
    background-color: transparent;
    border: 1px solid {p.border};
    border-radius: 6px;
    padding: 4px 9px;
    color: {p.text_secondary};
}}
QPushButton#ghostBtn:hover {{
    background-color: {p.bg_hover};
    border-color: {p.border_strong};
    color: {p.text_primary};
}}

/* Inputs: SpinBox, ComboBox, LineEdit */
QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit {{
    background-color: {p.bg_surface};
    border: 1px solid {p.border_strong};
    border-radius: 6px;
    padding: 4px 8px;
    color: {p.text_primary};
    selection-background-color: {p.accent};
    selection-color: {accent_btn_fg};
}}
QSpinBox, QDoubleSpinBox {{
    padding: 4px 22px 4px 8px;
}}
QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover, QLineEdit:hover {{
    border-color: {p.accent};
}}
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QLineEdit:focus {{
    border: 1.5px solid {p.accent};
}}
QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled, QLineEdit:disabled {{
    color: {disabled_fg};
    background-color: {disabled_bg};
    border: 1px solid {disabled_border};
}}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 19px;
    margin: 1px 1px 0px 0px;
    border-left: 1px solid {p.border};
    border-bottom: 1px solid {p.border};
    border-top-right-radius: 5px;
    background-color: {p.bg_elevated};
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 19px;
    margin: 0px 1px 1px 0px;
    border-left: 1px solid {p.border};
    border-bottom-right-radius: 5px;
    background-color: {p.bg_elevated};
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background-color: {p.bg_hover};
}}
QSpinBox::up-button:pressed, QDoubleSpinBox::up-button:pressed,
QSpinBox::down-button:pressed, QDoubleSpinBox::down-button:pressed {{
    background-color: {p.accent_soft};
}}
QSpinBox::up-button:disabled, QDoubleSpinBox::up-button:disabled,
QSpinBox::down-button:disabled, QDoubleSpinBox::down-button:disabled {{
    background-color: {disabled_bg};
    border-color: {disabled_border};
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url("{up_arrow_url}");
    width: 9px;
    height: 9px;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url("{down_arrow_url}");
    width: 9px;
    height: 9px;
}}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    border: none;
    width: 22px;
}}
QComboBox::down-arrow {{
    image: url("{down_arrow_url}");
    width: 11px;
    height: 11px;
}}
QComboBox QAbstractItemView {{
    background-color: {p.bg_surface};
    color: {p.text_primary};
    border: 1px solid {p.border_strong};
    selection-background-color: {p.accent_soft};
    selection-color: {p.accent_text};
    outline: 0;
}}

/* CheckBox & RadioButton (native crisp checkmark synced via QPalette) */
QCheckBox, QRadioButton {{
    spacing: 6px;
    color: {p.text_primary};
}}
QCheckBox:disabled, QRadioButton:disabled, QLabel:disabled {{
    color: {disabled_fg};
}}

/* Modern Slider */
QSlider::groove:horizontal {{
    border: none;
    height: 4px;
    background-color: {p.bg_subtle};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background-color: {p.accent};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background-color: {p.bg_surface};
    border: 2px solid {p.accent};
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{
    background-color: {p.accent_soft};
}}

/* Slim Modern Scrollbars */
QScrollArea, QScrollArea > QWidget, QScrollArea > QWidget > QWidget {{
    background-color: {p.bg_surface};
    border: none;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px 0;
}}
QScrollBar::handle:vertical {{
    background: {p.border_strong};
    min-height: 28px;
    border-radius: 4px;
}}
QScrollBar::handle:vertical:hover {{
    background: {p.text_muted};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
    height: 0px;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 8px;
    margin: 0 2px;
}}
QScrollBar::handle:horizontal {{
    background: {p.border_strong};
    min-width: 28px;
    border-radius: 4px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {p.text_muted};
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
    width: 0px;
}}

/* Splitter */
QSplitter::handle {{
    background-color: transparent;
}}
QSplitter::handle:horizontal {{
    width: 5px;
}}
QSplitter::handle:vertical {{
    height: 5px;
}}
QSplitter::handle:hover {{
    background-color: {p.accent_soft};
    border-radius: 2px;
}}

/* Tables */
QTableWidget {{
    background-color: {p.bg_surface};
    alternate-background-color: {p.table_alt};
    gridline-color: {p.table_grid};
    border: 1px solid {p.border};
    border-radius: 6px;
    color: {p.text_primary};
    selection-background-color: {p.accent_soft};
    selection-color: {p.accent_text};
}}
QHeaderView::section {{
    background-color: {p.bg_elevated};
    color: {p.text_secondary};
    font-weight: 600;
    font-size: 8.5pt;
    border: none;
    border-bottom: 1px solid {p.border};
    border-right: 1px solid {p.table_grid};
    padding: 4px 6px;
}}
QTableCornerButton::section {{
    background-color: {p.bg_elevated};
    border: none;
    border-bottom: 1px solid {p.border};
    border-right: 1px solid {p.table_grid};
}}

/* Progress Bar */
QProgressBar {{
    background-color: {p.bg_elevated};
    border: 1px solid {p.border};
    border-radius: 6px;
    text-align: center;
    color: {p.text_primary};
    height: 18px;
}}
QProgressBar::chunk {{
    background-color: {p.accent};
    border-radius: 5px;
}}

/* Banners & Cards */
QLabel#filePill {{
    font-weight: 600;
    padding: 7px 10px;
    background-color: {p.accent_soft};
    border: 1px solid {p.border};
    border-radius: 7px;
    color: {p.accent_text};
}}
QLabel#visualFilename {{
    font-weight: 700;
    font-size: 10.5pt;
    color: {p.text_primary};
    padding: 2px 6px;
}}
QLabel#modeHint {{
    color: {p.text_secondary};
    font-style: italic;
    font-size: 8.5pt;
}}
QLabel#warningBanner {{
    background-color: {p.warning_bg};
    border: 1px solid {p.warning_border};
    border-radius: 7px;
    color: {p.warning_text};
    padding: 6px 10px;
    font-weight: 600;
}}
QLabel#summaryBanner {{
    background-color: {p.bg_elevated};
    border: 1px solid {p.border};
    border-radius: 8px;
    color: {p.text_primary};
    padding: 8px 12px;
    line-height: 1.35;
}}
QFrame#welcomeCard {{
    background-color: {p.bg_surface};
    border: 2px dashed {p.border_strong};
    border-radius: 14px;
    padding: 28px;
}}
QStatusBar {{
    background-color: {p.bg_surface};
    border-top: 1px solid {p.border};
    color: {p.text_secondary};
    font-size: 8.5pt;
}}
"""


# ---------------------------------------------------------------------------
# Crisp inline 24x24 Lucide-style vector SVG icon library (zero external assets)
# ---------------------------------------------------------------------------

_SVG_PATHS: dict[str, str] = {
    "folder-open": (
        '<path d="M2 6a2 2 0 0 1 2-2h5l2 2h9a2 2 0 0 1 2 2v2H2V6z"/>'
        '<path d="M2 10h20l-2 9a2 2 0 0 1-2 1H6a2 2 0 0 1-2-1L2 10z"/>'
    ),
    "chevron-left": '<path d="M15 18l-6-6 6-6"/>',
    "chevron-right": '<path d="M9 18l6-6-6-6"/>',
    "upload": (
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<polyline points="17 8 12 3 7 8"/>'
        '<line x1="12" y1="3" x2="12" y2="15"/>'
    ),
    "save": (
        '<path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z"/>'
        '<polyline points="17 21 17 13 7 13 7 21"/>'
        '<polyline points="7 3 7 8 15 8"/>'
    ),
    "play": '<polygon points="6 3 20 12 6 21 6 3"/>',
    "sparkles": (
        '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3z"/>'
        '<path d="M19 15l.9 2.1L22 18l-2.1.9L19 21l-.9-2.1L16 18l2.1-.9L19 15z"/>'
    ),
    "download": (
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<polyline points="7 10 12 15 17 10"/>'
        '<line x1="12" y1="15" x2="12" y2="3"/>'
    ),
    "moon": '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>',
    "sun": (
        '<circle cx="12" cy="12" r="4"/>'
        '<path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41'
        'M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>'
    ),
    "cursor": '<path d="M4 4l7 17 2.5-6.5L20 12 4 4z"/>',
    "ruler": (
        '<path d="M21.3 15.3a2.4 2.4 0 0 1 0 3.4l-2.6 2.6a2.4 2.4 0 0 1-3.4 0L2.7 8.7a2.4 2.4 0 0 1 0-3.4l2.6-2.6a2.4 2.4 0 0 1 3.4 0Z"/>'
        '<path d="M14.5 12.5l2-2M11.5 9.5l2-2M8.5 6.5l2-2M17.5 15.5l2-2"/>'
    ),
    "crop": (
        '<path d="M6 2v14a2 2 0 0 0 2 2h14"/>'
        '<path d="M18 22V8a2 2 0 0 0-2-2H2"/>'
    ),
    "trash": (
        '<polyline points="3 6 5 6 21 6"/>'
        '<path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/>'
        '<path d="M10 11v6M14 11v6M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/>'
    ),
    "plus-circle": (
        '<circle cx="12" cy="12" r="9"/>'
        '<line x1="12" y1="8" x2="12" y2="16"/>'
        '<line x1="8" y1="12" x2="16" y2="12"/>'
    ),
    "rotate-ccw": (
        '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/>'
        '<polyline points="3 3 3 8 8 8"/>'
    ),
    "home": (
        '<path d="M3 10.5L12 3l9 7.5"/>'
        '<path d="M5 9.5V20a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V9.5"/>'
    ),
    "move": (
        '<polyline points="5 9 2 12 5 15"/><polyline points="9 5 12 2 15 5"/>'
        '<polyline points="15 19 12 22 9 19"/><polyline points="19 9 22 12 19 15"/>'
        '<line x1="2" y1="12" x2="22" y2="12"/><line x1="12" y1="2" x2="12" y2="22"/>'
    ),
    "zoom-in": (
        '<circle cx="11" cy="11" r="7"/>'
        '<line x1="21" y1="21" x2="16.65" y2="16.65"/>'
        '<line x1="11" y1="8" x2="11" y2="14"/>'
        '<line x1="8" y1="11" x2="14" y2="11"/>'
    ),
    "arrow-left": '<path d="M19 12H5"/><polyline points="12 19 5 12 12 5"/>',
    "arrow-right": '<path d="M5 12h14"/><polyline points="12 5 19 12 12 19"/>',
    "image": (
        '<rect x="3" y="3" width="18" height="18" rx="2" ry="2"/>'
        '<circle cx="8.5" cy="8.5" r="1.5"/>'
        '<polyline points="21 15 16 10 5 21"/>'
    ),
}


def svg_icon(name: str, color: str = "#334155", size: int = 16) -> QIcon:
    """Render an inline vector SVG icon into a crisp HiDPI QIcon."""
    body = _SVG_PATHS.get(name, "")
    if not body:
        return QIcon()
    svg_str = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        f"{body}</svg>"
    )
    renderer = QSvgRenderer(QByteArray(svg_str.encode("utf-8")))
    icon = QIcon()
    for scale in (1, 2):
        px = size * scale
        pm = QPixmap(px, px)
        pm.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pm)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        renderer.render(painter)
        painter.end()
        pm.setDevicePixelRatio(float(scale))
        icon.addPixmap(pm)
    return icon


def color_swatch_icon(hex_color: str, border_color: str = "#64748b", size: int = 12) -> QIcon:
    """Render a crisp circular color swatch icon for neutral style buttons."""
    icon = QIcon()
    for scale in (1, 2):
        px = size * scale
        pm = QPixmap(px, px)
        pm.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pm)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(QColor(hex_color))
        pen = painter.pen()
        pen.setColor(QColor(border_color))
        pen.setWidthF(1.2 * scale)
        painter.setPen(pen)
        margin = 1.5 * scale
        painter.drawEllipse(int(margin), int(margin), int(px - 2 * margin), int(px - 2 * margin))
        painter.end()
        pm.setDevicePixelRatio(float(scale))
        icon.addPixmap(pm)
    return icon
