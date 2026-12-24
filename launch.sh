#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

CHECK_CMD="import PySide6.QtWidgets, cv2, numpy, scipy, matplotlib, skimage, PIL, astropy, KDEpy"

# 1. Use local .venv immediately if already present
if [ -x ".venv/bin/python" ]; then
    exec ".venv/bin/python" run.py
fi

# 2. Locate an existing Python 3 interpreter
PY_EXE=""
if command -v python3 >/dev/null 2>&1; then
    PY_EXE="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
    PY_EXE="$(command -v python)"
else
    echo "[PySphero] Python 3.10+ was not found in your PATH."
    echo "Please install Python 3.10+ and try again."
    exit 1
fi

# 3. Launch immediately if all dependencies are already installed
if "$PY_EXE" -c "$CHECK_CMD" >/dev/null 2>&1; then
    exec "$PY_EXE" run.py
fi

# 4. Missing dependencies -> let the user choose isolated .venv or current Python
echo "========================================================================"
echo "  PySphero - First-Time Setup"
echo "========================================================================"
echo
echo "Some required Python packages are missing from:"
echo "  $PY_EXE"
echo
echo "How would you like to install the dependencies?"
echo "  [1] Create an isolated local .venv and install there (Recommended)"
echo "  [2] Install directly into your current Python environment"
echo "  [3] Cancel"
echo
read -r -p "Enter your choice [1/2/3] (default 1): " CHOICE
CHOICE="${CHOICE:-1}"

case "$CHOICE" in
    1)
        echo "[PySphero] Creating local virtual environment .venv..."
        "$PY_EXE" -m venv .venv
        echo "[PySphero] Installing dependencies into .venv..."
        .venv/bin/python -m pip install -r requirements.txt
        echo "[PySphero] Launching application..."
        exec .venv/bin/python run.py
        ;;
    2)
        echo "[PySphero] Installing dependencies into $PY_EXE..."
        "$PY_EXE" -m pip install -r requirements.txt
        echo "[PySphero] Launching application..."
        exec "$PY_EXE" run.py
        ;;
    *)
        echo "[PySphero] Setup cancelled."
        exit 0
        ;;
esac
