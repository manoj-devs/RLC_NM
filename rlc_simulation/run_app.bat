@echo off
REM ---------------------------------------------------------------
REM  RLC Transient Simulator - one-click launcher for Windows
REM  Double-click this file. No virtual environment needed.
REM ---------------------------------------------------------------
cd /d "%~dp0"
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1

python --version >nul 2>&1
if errorlevel 1 (
    echo Python was not found. Install it from https://www.python.org/downloads/windows/
    echo and tick "Add python.exe to PATH" during setup.
    pause
    exit /b 1
)

echo Installing / checking required packages (first run takes a few minutes)...
python -m pip install --user --upgrade pip
python -m pip install --user -r requirements.txt
if errorlevel 1 (
    echo Package installation failed. Check your internet connection and try again.
    pause
    exit /b 1
)

echo Starting the app at http://localhost:8501 ...
python -m streamlit run app.py
pause
