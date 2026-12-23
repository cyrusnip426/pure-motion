@echo off
REM Runs the automated checks (tests\). Takes under a minute without GolfDB data.
cd /d "%~dp0"
python -m pytest -q tests
pause
