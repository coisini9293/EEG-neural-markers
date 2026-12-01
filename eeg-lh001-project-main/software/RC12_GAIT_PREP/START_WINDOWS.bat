@echo off
setlocal
set "PYTHONUTF8=1"
set "MPLCONFIGDIR=%~dp0Python\.matplotlib_cache"
call "%~dp0Python\START_WINDOWS.bat" %*
exit /b %errorlevel%
