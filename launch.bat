@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

set "CHECK_CMD=import PySide6.QtWidgets, cv2, numpy, scipy, matplotlib, skimage, PIL, astropy, KDEpy"

REM 1. Use local .venv immediately if already present
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "run.py"
    exit /b 0
)
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "run.py"
    exit /b %errorlevel%
)

REM 2. Locate an existing Python interpreter (active environment or system Python)
set "PY_EXE="
for /f "delims=" %%i in ('where python 2^>nul') do (
    if not defined PY_EXE set "PY_EXE=%%i"
)
if not defined PY_EXE (
    for /f "delims=" %%i in ('py -3 -c "import sys; print(sys.executable)" 2^>nul') do (
        if not defined PY_EXE set "PY_EXE=%%i"
    )
)

if not defined PY_EXE (
    echo [PySphero] Python 3.10+ was not found in your PATH.
    echo Please install Python from https://www.python.org/downloads/ and try again.
    pause
    exit /b 1
)

REM 3. Check whether all required dependencies are already installed in this Python
"%PY_EXE%" -c "%CHECK_CMD%" >nul 2>&1
if %errorlevel%==0 (
    for %%F in ("%PY_EXE%") do set "PY_DIR=%%~dpF"
    if exist "!PY_DIR!pythonw.exe" (
        start "" "!PY_DIR!pythonw.exe" "run.py"
    ) else (
        "%PY_EXE%" "run.py"
    )
    exit /b 0
)

REM 4. Missing dependencies -> let the user choose isolated .venv or current Python
echo ========================================================================
echo   PySphero - First-Time Setup
echo ========================================================================
echo.
echo Some required Python packages are missing from:
echo   %PY_EXE%
echo.
echo How would you like to install the dependencies?
echo   [1] Create an isolated local .venv and install there (Recommended)
echo   [2] Install directly into your current Python environment
echo   [3] Cancel
echo.
set /p "CHOICE=Enter your choice [1/2/3] (default 1): "
if "%CHOICE%"=="" set "CHOICE=1"

if "%CHOICE%"=="1" (
    echo.
    echo [PySphero] Creating local virtual environment .venv...
    "%PY_EXE%" -m venv ".venv"
    if errorlevel 1 (
        echo [PySphero] Failed to create .venv.
        pause
        exit /b 1
    )
    echo [PySphero] Installing dependencies into .venv...
    ".venv\Scripts\python.exe" -m pip install -r "requirements.txt"
    if errorlevel 1 (
        echo [PySphero] Dependency installation failed.
        pause
        exit /b 1
    )
    echo [PySphero] Launching application...
    start "" ".venv\Scripts\pythonw.exe" "run.py"
    exit /b 0
)

if "%CHOICE%"=="2" (
    echo.
    echo [PySphero] Installing dependencies into %PY_EXE%...
    "%PY_EXE%" -m pip install -r "requirements.txt"
    if errorlevel 1 (
        echo [PySphero] Dependency installation failed.
        pause
        exit /b 1
    )
    echo [PySphero] Launching application...
    for %%F in ("%PY_EXE%") do set "PY_DIR=%%~dpF"
    if exist "!PY_DIR!pythonw.exe" (
        start "" "!PY_DIR!pythonw.exe" "run.py"
    ) else (
        "%PY_EXE%" "run.py"
    )
    exit /b 0
)

echo [PySphero] Setup cancelled.
exit /b 0
