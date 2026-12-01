#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PORT="${1:-8765}"
echo "EEG 实验台已启动：http://localhost:${PORT}/"
echo "端到端自检地址：  http://localhost:${PORT}/?test=1"
echo "提示：Web Serial 仅支持 Chrome / Edge，并要求 localhost 或 HTTPS。"
python3 -m http.server "$PORT"
