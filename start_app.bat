@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\streamlit.exe" (
    echo [ERROR] Virtual environment not found at ".venv\Scripts\streamlit.exe".
    echo Please create the environment and install dependencies first:
    echo   python -m venv .venv
    echo   .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

echo Starting Predictive Maintenance Dashboard...
echo Close this window or press Ctrl+C to stop the server.
echo.

".venv\Scripts\streamlit.exe" run "app\app.py"

if errorlevel 1 (
    echo.
    echo [ERROR] The application exited with an error.
    pause
)
