@echo off
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0Python"
set "MPLCONFIGDIR=%CD%\.matplotlib_cache"
if not exist ".venv\Scripts\python.exe" (
  echo Please run 01_Offline_Install.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 launch.py --mi-bridge
if errorlevel 1 pause
