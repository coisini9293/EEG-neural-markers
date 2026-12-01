@echo off
rem Backward-compatible shortcut: all formal tasks use the same platform.
call "%~dp0START_WINDOWS.bat" %*
exit /b %errorlevel%
