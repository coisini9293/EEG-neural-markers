"""
批量生成实验音乐
================
遍历 2-experimental_data/ 下所有音乐条件文件夹，
检查 a/ 是否已有 mp3，没有则根据参数自动生成并保存。
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import ProxyHandler, Request, build_opener, urlopen

# 复用 generate_music.py 的核心模块
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_music import (
    API_BASE_URL, MODEL, DEFAULT_DURATION, DEFAULT_QWEN_MODEL, DEFAULT_QWEN_BASE,
    POLL_SECONDS, TIMEOUT_SECONDS, PENDING_STATUSES,
    CALLBACK_HOST, CALLBACK_PORT, CALLBACK_PATH, NGROK_API,
    OUTPUT_DIR, TEMPO_CODES, RHYTHM_CODES, BRIGHT_CODES, DYN_CODES,
    MusicControls, ThemeIdea,
    get_config, build_prompt, validate_controls,
    generate_theme_with_qwen, generate, wait_for_tracks,
    download_track, track_audio_urls,
    request_json, _is_local_url,
    start_callback_server, resolve_callback_url,
    _callback_tracks, _callback_lock,
)

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTAL_DIR = ROOT / "2-experimental_data"

# 参数编码 → 实际值
TEMPO_MAP = {"T1": 60, "T2": 80}
RHYTHM_MAP = {"R1": 20, "R2": 50, "R3": 80}
BRIGHT_MAP = {"B1": 20, "B2": 50, "B3": 80}
DYN_MAP = {"D1": 20, "D2": 50, "D3": 80}


def parse_folder_code(code: str) -> MusicControls | None:
    """从文件夹名（如 T1R2B3D1）解析出音乐参数"""
    if len(code) != 8:
        return None
    t = code[:2]; r = code[2:4]; b = code[4:6]; d = code[6:8]
    if t not in TEMPO_MAP or r not in RHYTHM_MAP or b not in BRIGHT_MAP or d not in DYN_MAP:
        return None
    return MusicControls(
        tempo=TEMPO_MAP[t],
        rhythmic_regularity=RHYTHM_MAP[r],
        timbre_brightness=BRIGHT_MAP[b],
        dynamic_variation=DYN_MAP[d],
    )


def has_music(folder: Path) -> bool:
    """检查文件夹内是否已有 mp3 文件"""
    return any(folder.glob("*.mp3"))


def generate_for_folder(
    folder_code: str,
    controls: MusicControls,
    config: dict[str, str],
    server: ThreadingHTTPServer,
    token: str,
    callback_url: str,
) -> list[Path]:
    """为一个音乐条件生成音乐并保存到 a/ 文件夹"""
    api_key = config["SUNO_API_KEY"]
    dest_dir = EXPERIMENTAL_DIR / folder_code / "a"
    dest_dir.mkdir(parents=True, exist_ok=True)

    # 用 Qwen 生成主题
    print(f"  正在生成主题…")
    idea = generate_theme_with_qwen(config, controls)
    print(f"  主题：{idea.theme}")
    print(f"  标题：{idea.title}")

    final_prompt = build_prompt(idea.theme, controls)
    if len(final_prompt) > 1000:
        print(f"  警告：prompt 超过 1000 字符，已截断")
        final_prompt = final_prompt[:1000]

    # 提交生成
    duration = DEFAULT_DURATION
    task_id = generate(api_key, callback_url, final_prompt, idea.title, duration)
    print(f"  任务 ID：{task_id}，等待生成…")

    # 等待完成
    tracks = wait_for_tracks(api_key, task_id)
    print(f"  生成完成，共 {len(tracks)} 首")

    # 下载到 a/ 文件夹
    saved: list[Path] = []
    for index, track in enumerate(tracks, start=1):
        if not track_audio_urls(track):
            print(f"  音轨 {index} 缺少 URL，跳过")
            continue
        track_id = str(track.get("id") or index)
        path = dest_dir / f"{idea.title}_{index}_{track_id}.mp3"
        print(f"  下载音轨 {index}…")
        download_track(track, path)
        print(f"  已保存：{path}")
        saved.append(path)

    # 保存音乐参数
    params_path = dest_dir / "music_params.json"
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump({
            "folder_code": folder_code,
            "tempo": controls.tempo,
            "rhythmic_regularity": controls.rhythmic_regularity,
            "timbre_brightness": controls.timbre_brightness,
            "dynamic_variation": controls.dynamic_variation,
            "theme": idea.theme,
            "title": idea.title,
            "task_id": task_id,
        }, f, ensure_ascii=False, indent=2)

    return saved


def main():
    print("=" * 50)
    print("  批量生成实验音乐")
    print("=" * 50)

    # 加载配置
    try:
        config = get_config()
    except (OSError, ValueError) as e:
        raise SystemExit(f"错误：无法读取 .env：{e}")

    api_key = config.get("SUNO_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("错误：请在 .env 中设置 SUNO_API_KEY")

    # 扫描文件夹
    if not EXPERIMENTAL_DIR.exists():
        raise SystemExit(f"错误：{EXPERIMENTAL_DIR} 不存在")

    folders = sorted([d for d in EXPERIMENTAL_DIR.iterdir() if d.is_dir()])
    print(f"\n共 {len(folders)} 个音乐条件")

    # 分类：已有音乐 / 需要生成
    skip_list = []
    generate_list = []
    for folder in folders:
        code = folder.name
        a_dir = folder / "a"
        if a_dir.exists() and has_music(a_dir):
            skip_list.append(code)
        else:
            controls = parse_folder_code(code)
            if controls:
                generate_list.append((code, controls))
            else:
                print(f"  跳过（无法解析参数）：{code}")

    print(f"已有音乐（跳过）：{len(skip_list)} 个")
    print(f"需要生成：{len(generate_list)} 个")

    if not generate_list:
        print("\n所有文件夹已有音乐，无需生成。")
        return

    # 列出待生成
    print(f"\n待生成列表：")
    for i, (code, c) in enumerate(generate_list):
        print(f"  [{i}] {code}  tempo={c.tempo} rhythm={c.rhythmic_regularity} "
              f"bright={c.timbre_brightness} dyn={c.dynamic_variation}")

    # 确认
    confirm = input(f"\n确认生成 {len(generate_list)} 首音乐？(y/n): ").strip().lower()
    if confirm != "y":
        print("已取消")
        return

    # 启动回调服务
    token = config.get("CALLBACK_TOKEN", "").strip() or secrets.token_urlsafe(24)
    if not config.get("CALLBACK_TOKEN", "").strip():
        print(f"未设置 CALLBACK_TOKEN，临时使用：{token}")

    server = start_callback_server(token)
    ngrok_process = None
    try:
        callback_url, ngrok_process = resolve_callback_url(config, token)
    except Exception as e:
        server.shutdown()
        raise SystemExit(f"错误：无法启动回调：{e}")

    # 逐个生成
    success = 0
    failed = 0
    for i, (code, controls) in enumerate(generate_list):
        print(f"\n[{i + 1}/{len(generate_list)}] {code}")
        try:
            saved = generate_for_folder(code, controls, config, server, token, callback_url)
            if saved:
                success += 1
                print(f"  ✓ 完成")
            else:
                failed += 1
                print(f"  ✗ 无音轨")
        except (RuntimeError, TimeoutError, ValueError, OSError) as e:
            failed += 1
            print(f"  ✗ 失败：{e}")

        # 间隔避免 API 频率限制
        if i < len(generate_list) - 1:
            print(f"  等待 10 秒…")
            time.sleep(10)

    # 清理
    if ngrok_process and ngrok_process.poll() is None:
        ngrok_process.terminate()
        try:
            ngrok_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            ngrok_process.kill()
    server.shutdown()
    server.server_close()

    # 汇总
    print(f"\n{'=' * 50}")
    print(f"  完成！成功 {success}，失败 {failed}，跳过 {len(skip_list)}")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
