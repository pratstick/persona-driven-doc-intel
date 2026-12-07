@echo off
setlocal
rem One-click launcher for the DocIntel web UI.
rem First run: creates a Python 3.11 venv and installs the full pipeline (CPU torch).
rem Later runs: starts the server straight away and opens the browser.

cd /d "%~dp0"
set "VENV_PY=.venv\Scripts\python.exe"
set "MARKER=.venv\.deps-installed"
if "%PORT%"=="" set "PORT=5000"

if not exist "%VENV_PY%" (
    echo [setup] Creating virtual environment with Python 3.11...
    py -3.11 -m venv .venv 2>nul || python -m venv .venv
    if not exist "%VENV_PY%" (
        echo [error] Could not create a venv. Install Python 3.11 from python.org and try again.
        pause
        exit /b 1
    )
)

if not exist "%MARKER%" (
    echo [setup] Installing dependencies - this takes a few minutes the first time...
    "%VENV_PY%" -m pip install --upgrade pip || goto :install_failed
    "%VENV_PY%" -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu || goto :install_failed
    "%VENV_PY%" -m pip install -r requirements.txt || goto :install_failed
    echo done> "%MARKER%"
)

echo Starting DocIntel on http://localhost:%PORT% ...  (close this window or press Ctrl+C to stop)
start "" /min cmd /c "timeout /t 5 /nobreak >nul & start http://localhost:%PORT%"
"%VENV_PY%" app.py
pause
exit /b 0

:install_failed
echo [error] Dependency install failed. Check your internet connection and run start.bat again.
pause
exit /b 1
