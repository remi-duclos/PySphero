"""Desktop application entry point for PySphero."""

from __future__ import annotations

import ctypes
import sys

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from pysphero import get_asset_path
from pysphero.gui.main_window import MainWindow


def _configure_windows_taskbar_id() -> None:
    """Ensure Windows displays PySphero's custom icon in the taskbar instead of pythonw.exe's."""
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "remi-duclos.pysphero.desktop"
            )
        except Exception:
            pass


def _load_app_icon() -> QIcon:
    ico = get_asset_path("pysphero.ico")
    if ico.exists():
        return QIcon(str(ico))
    png = get_asset_path("pysphero_logo.png")
    if png.exists():
        return QIcon(str(png))
    return QIcon()


def main() -> int:
    _configure_windows_taskbar_id()
    app = QApplication(sys.argv)
    app.setApplicationName("PySphero")
    app.setStyle("Fusion")

    icon = _load_app_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
