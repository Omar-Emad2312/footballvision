@echo off
title Football Video Analytics
cd /d "%~dp0backend"

:: Create the environment if needed
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 goto setup_failed
)

:: A previous setup may have left an empty or incomplete .venv behind
.venv\Scripts\python.exe -c "import fastapi, uvicorn, ultralytics, cv2, torch, torchvision, multipart, imageio_ffmpeg, lap, supervision, sklearn, pandas; assert hasattr(supervision, 'ByteTrack'); assert tuple(int(part) for part in sklearn.__version__.split('.')[:2]) >= (1, 1)" >nul 2>&1
if errorlevel 1 (
    echo Installing backend dependencies. This can take several minutes on first run...
    .venv\Scripts\python.exe -m pip install --upgrade pip
    if errorlevel 1 goto setup_failed
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 goto setup_failed
)

.venv\Scripts\python.exe -c "import fastapi, uvicorn" >nul 2>&1
if errorlevel 1 goto setup_failed

:: Start the FastAPI server in the background and open the webpage after 3 seconds
start "" cmd /c "timeout /t 3 /nobreak >nul && start "" "%~dp0frontend\index.html""
.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000
pause
goto :eof

:setup_failed
echo.
echo Backend setup failed. Check your internet connection and the error above, then run start.bat again.
pause
