@echo off
REM Pure Motion - double-click to start. Opens http://localhost:8000 in your browser.
cd /d "%~dp0"
where python >nul 2>nul || (echo Python was not found. Install Python 3.10+ from python.org and tick "Add to PATH". & pause & exit /b 1)
python -c "import fastapi, uvicorn, ultralytics, cv2, scipy" >nul 2>nul
if errorlevel 1 (
  echo First run: installing the packages Pure Motion needs. This takes a few minutes...
  python -m pip install -r requirements.txt || (echo Install failed - see the message above. & pause & exit /b 1)
)
echo.
echo  Pure Motion is starting at http://localhost:8000
echo  Keep this window open while you use it. Close it (or press Ctrl+C) to stop.
echo.
start "" http://localhost:8000
python -m uvicorn api.main:app --port 8000
pause
