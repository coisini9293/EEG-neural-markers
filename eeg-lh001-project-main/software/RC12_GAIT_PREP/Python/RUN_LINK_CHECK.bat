@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
 ".venv\Scripts\python.exe" EEG_Link_Capture.py
) else (
 python EEG_Link_Capture.py
)
if errorlevel 1 pause
