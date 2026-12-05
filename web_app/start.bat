@echo off
title Football Video Analytics
cd /d "%~dp0backend"

:: Create .venv and install packages automatically on first run if missing
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment and installing dependencies...
    python -m venv .venv
    .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\pip.exe install -r requirements.txt
    .venv\Scripts\pip.exe install imageio-ffmpeg lap
)

:: Start the FastAPI server in the background and open the webpage after 3 seconds
start "" cmd /c "timeout /t 3 /nobreak >nul && start "" "%~dp0frontend\index.html""
.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000
pause