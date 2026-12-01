@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PORT=8765
echo ======================================================
echo  EEG 音乐安抚验证实验台 (L9 正交 x 静默对照)
echo  正式实验入口：http://localhost:%PORT%/
echo  端到端自检：  http://localhost:%PORT%/?test=1
echo  请用最新版 Chrome 或 Edge 打开（勿直接双击 index.html）
echo ======================================================
python -m http.server %PORT%
if errorlevel 1 (
  py -3 -m http.server %PORT%
)
pause
