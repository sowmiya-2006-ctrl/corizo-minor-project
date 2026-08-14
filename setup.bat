@echo off
echo ============================================================
echo  Signal Pass/Fail Classifier  -  Setup Script
echo ============================================================
echo.

REM Check Python
python --version >nul 2>&1
IF ERRORLEVEL 1 (
    echo [ERROR] Python not found in PATH.
    echo Please install Python 3.10 or 3.11 from https://www.python.org/downloads/
    echo Make sure to tick "Add Python to PATH" during installation.
    pause
    exit /b 1
)

echo [OK] Python found:
python --version

echo.
echo [1/3] Creating virtual environment ...
python -m venv venv
IF ERRORLEVEL 1 (
    echo [ERROR] Could not create virtual environment.
    pause
    exit /b 1
)

echo [2/3] Installing dependencies ...
call venv\Scripts\activate.bat
python -m pip install --upgrade pip --quiet
python -m pip install -r requirements.txt
IF ERRORLEVEL 1 (
    echo [ERROR] Dependency installation failed.
    pause
    exit /b 1
)

echo.
echo [3/3] Setup complete!
echo.
echo ============================================================
echo  NEXT STEPS:
echo  1. Place signal-data.csv in this folder (corizo\)
echo  2. Run:  run_app.bat
echo ============================================================
pause
