"""Desktop application entry point for PySphero."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from pysphero.gui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("PySphero")
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
