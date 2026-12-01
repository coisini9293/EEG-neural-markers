@echo off
setlocal
set "PYTHONUTF8=1"
pushd "%~dp0"
if not exist ".venv\Scripts\python.exe" goto missing_runtime
".venv\Scripts\python.exe" -X utf8 launch.py %*
set "EEG_START_EXIT=%errorlevel%"
if not "%EEG_START_EXIT%"=="0" if /i not "%~1"=="--check" pause
popd
exit /b %EEG_START_EXIT%
:missing_runtime
echo [ERROR] Local Python environment is missing.
echo Run Python\INSTALL_WINDOWS.bat first.
if /i not "%~1"=="--check" pause
popd
exit /b 1
