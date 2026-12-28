"""Desktop application entry point for PySphero."""

from __future__ import annotations

import ctypes
import sys


def _configure_windows_taskbar_id() -> None:
    """Set explicit Windows AppUserModelID BEFORE Qt initializes so Windows shows PySphero's icon."""
    if sys.platform == "win32":
        try:
            fn = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID
            fn.argtypes = [ctypes.c_wchar_p]
            fn.restype = ctypes.c_long
            fn("remi-duclos.pysphero.desktop")
        except Exception:
            pass


# Must be called before importing PySide6/Qt so Windows attaches the AppUserModelID cleanly
_configure_windows_taskbar_id()

from PySide6.QtWidgets import QApplication  # noqa: E402

from pysphero.gui.main_window import MainWindow, load_app_icon  # noqa: E402


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("PySphero")
    app.setStyle("Fusion")

    icon = load_app_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
