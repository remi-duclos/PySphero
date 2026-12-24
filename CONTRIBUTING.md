# Contributing to PySphero

Contributions, bug reports, and feature suggestions from researchers, engineers, and developers are warmly welcome!

## Reporting Issues

When opening a GitHub issue, please include:
- Your OS and Python version (e.g., Windows 11, Python 3.12).
- The PySphero version (`pysphero/__init__.py`).
- Steps to reproduce the issue, and if possible, a small anonymized test image or the exported `*_report.json` parameter file.

## Setting Up a Development Environment

```bash
git clone https://github.com/remi-duclos/PySphero.git
cd PySphero
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Pull Request Guidelines

- Keep core detection, metrology, plotting, and export logic decoupled from PySide6 widgets (`pysphero/` vs `pysphero/gui/`).
- Verify your changes on sample micrographs (`examples/OM_emulsion_droplets.bmp`, `examples/SEM_capsules.png`) and test both single-image and batch export workflows.
- Update `docs/TUTORIAL.md` and `docs/METROLOGY.md` when adding user-facing parameters or formulas.
- Follow clear type annotations and concise English docstrings.
