@echo off
title Eye Disease Detector — Setup ^& Launch
color 0A

echo.
echo  =========================================
echo    👁️  Eye Disease Detector — Streamlit
echo  =========================================
echo.

:: ── Step 1: Check Python ─────────────────────────────────────────
echo [1/4] Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo  ERROR: Python not found. Install Python 3.10+ from https://python.org
    pause
    exit /b 1
)
python --version
echo  Python OK
echo.

:: ── Step 2: Create virtual environment ───────────────────────────
echo [2/4] Creating virtual environment...
if exist venv (
    echo  venv already exists — skipping creation
) else (
    python -m venv venv
    echo  venv created
)
echo.

:: ── Step 3: Activate and install requirements ─────────────────────
echo [3/4] Installing requirements...
call venv\Scripts\activate.bat
python -m pip install --upgrade pip --quiet
pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo  ERROR: pip install failed. Check requirements.txt and your internet connection.
    pause
    exit /b 1
)
echo  All packages installed
echo.

:: ── Step 4: Check model file exists ──────────────────────────────
echo [4/4] Checking model files...
if not exist eye_disease_model.keras (
    echo  WARNING: eye_disease_model.keras not found in this folder.
    echo  Please copy your trained model file here before running the app.
    echo.
)
if not exist label_map.json (
    echo  WARNING: label_map.json not found. Please copy it here.
    echo.
)

:: ── Launch Streamlit ──────────────────────────────────────────────
echo  =========================================
echo    Launching app at http://localhost:8501
echo    Press Ctrl+C to stop
echo  =========================================
echo.

streamlit run app.py --server.port 8501 --server.headless false
pause
