@echo off
setlocal
chcp 65001 >nul
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0offline\install.ps1"
set "EEG_OFFLINE_EXIT=%errorlevel%"
pause
exit /b %EEG_OFFLINE_EXIT%
