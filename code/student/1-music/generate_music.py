"""一条命令：本地回调 + ngrok + Qwen 随机主题 + 五维参数生成纯音乐。"""

from __future__ import annotations

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import json
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import ProxyHandler, Request, build_opener, urlopen

API_BASE_URL = "https://api.sunoapi.org/api/v1"
MODEL = "V5_5"
DEFAULT_DURATION = 60
DEFAULT_QWEN_MODEL = "qwen-plus"
DEFAULT_QWEN_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
POLL_SECONDS = 30
TIMEOUT_SECONDS = 600
# 官方 record-info 的中间状态，出现这些继续轮询；其余非 SUCCESS 视为失败
PENDING_STATUSES = frozenset({"PENDING", "GENERATING", "TEXT_SUCCESS", "FIRST_SUCCESS"})
CALLBACK_HOST = "127.0.0.1"
CALLBACK_PORT = 3000
CALLBACK_PATH = "/suno-callback"
NGROK_API = "http://127.0.0.1:4040/api/tunnels"
ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
EXPERIMENTAL_DATA_DIR = ROOT.parent / "2-experimental_data"

# 参数 → 文件夹编码映射
TEMPO_CODES = {60: 'T1', 80: 'T2'}
RHYTHM_CODES = {20: 'R1', 50: 'R2', 80: 'R3'}
BRIGHT_CODES = {20: 'B1', 50: 'B2', 80: 'B3'}
DYN_CODES    = {20: 'D1', 50: 'D2', 80: 'D3'}

# 回调 complete 时写入，供主流程优先取用（避免 record-info 字段差异）
_callback_tracks: dict[str, list[dict[str, Any]]] = {}
_callback_lock = threading.Lock()


@dataclass(frozen=True)
class MusicControls:
    """写入提示词的实验音乐参数；0 表示最低，100 表示最高。"""

    tempo: int
    rhythmic_regularity: int
    timbre_brightness: int
    dynamic_variation: int


@dataclass(frozen=True)
class ThemeIdea:
    """LLM 生成的主题与短标题。"""

    theme: str
    title: str


def load_env(path: Path) -> dict[str, str]:
    """读取简单的 KEY=VALUE 格式 .env 文件。"""
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f".env 第 {line_number} 行缺少等号")
        key, value = (part.strip() for part in line.split("=", 1))
        if not key.isidentifier():
            raise ValueError(f".env 第 {line_number} 行变量名无效")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value
    return values


def get_config() -> dict[str, str]:
    """系统环境变量优先于 .env。"""
    return {**load_env(ROOT / ".env"), **os.environ}


def level(value: int, labels: tuple[str, str, str, str, str]) -> str:
    """将 0–100 的实验量表转换成模型更易理解的文字。"""
    return labels[min(value // 20, 4)]


def build_prompt(theme: str, controls: MusicControls) -> str:
    """主题由 LLM 生成，实验维度由用户指定。"""
    rhythm = level(
        controls.rhythmic_regularity,
        ("极不规律", "较不规律", "中等规律", "规律", "高度规律且重复稳定"),
    )
    brightness = level(
        controls.timbre_brightness,
        ("非常暗淡柔和", "偏暗柔和", "明暗适中", "较明亮", "非常明亮清晰"),
    )
    dynamics = level(
        controls.dynamic_variation,
        ("几乎恒定", "轻微变化", "中等变化", "明显变化", "大幅强弱变化"),
    )
    return (
        f"{theme.strip()}。纯音乐，无人声。"
        f"速度严格保持 {controls.tempo} BPM；"
        f"节奏{rhythm}（规律性 {controls.rhythmic_regularity}/100）；"
        f"音色{brightness}（明亮度 {controls.timbre_brightness}/100）；"
        f"动态{dynamics}（变化幅度 {controls.dynamic_variation}/100）。"
    )


def validate_controls(controls: MusicControls) -> None:
    """在请求 API 前验证用户输入。"""
    if not 50 <= controls.tempo <= 90:
        raise ValueError("速度必须在 50–90 BPM 之间")
    for name, value in (
        ("节奏规律性", controls.rhythmic_regularity),
        ("音色明亮度", controls.timbre_brightness),
        ("动态变化幅度", controls.dynamic_variation),
    ):
        if not 0 <= value <= 100:
            raise ValueError(f"{name}必须在 0–100 之间")


def normalize_qwen_base(url: str) -> str:
    """整理 Qwen OpenAI 兼容地址；顺手修正常见的 v1- 笔误。"""
    base = url.strip().rstrip("/")
    if base.endswith("v1-"):
        base = base[:-1]
        print("提示：QWEN_BASE_URL 末尾是 v1-，已自动改成 v1")
    return base


def _is_local_url(url: str) -> bool:
    """判断是否为本机地址（应跳过代理）。"""
    host = urlparse(url).hostname or ""
    return host in {"127.0.0.1", "localhost", "::1"}


def request_json(
    method: str,
    url: str,
    api_key: str = "",
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """发送 JSON 请求。Suno 经 Cloudflare，必须带 User-Agent，否则会 403/1010。"""
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Content-Type": "application/json",
        # ponytail: 与往期可跑通客户端保持一致，避免 Cloudflare 拦截默认 urllib UA
        "User-Agent": "SunoClient/1.0 (+https://github.com/)",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, data=body, method=method, headers=headers)
    # 本机地址（如 ngrok API）跳过系统代理，避免代理返回 503
    if _is_local_url(url):
        opener = build_opener(ProxyHandler({}))
        try:
            with opener.open(request, timeout=60) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {error.code}: {detail}") from error
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"网络请求失败：{error}") from error
        except json.JSONDecodeError as error:
            raise RuntimeError("返回了无效 JSON") from error
        return result
    try:
        with urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code}: {detail}") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError(f"网络请求失败：{error}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError("返回了无效 JSON") from error
    return result


def parse_theme_json(text: str) -> ThemeIdea:
    """从模型输出中提取 theme/title。"""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            cleaned = match.group(0)
    data = json.loads(cleaned)
    theme = str(data.get("theme") or "").strip()
    title = str(data.get("title") or "").strip()
    if not theme:
        raise ValueError("LLM 未返回 theme")
    if not title:
        title = "安抚音乐实验"
    return ThemeIdea(theme=theme, title=title[:80])


def describe_controls_for_theme(controls: MusicControls) -> str:
    """把实验参数翻译成给 LLM 的场景约束（不直接写数值）。"""
    rhythm = level(
        controls.rhythmic_regularity,
        ("极不规律、自由散漫", "较不规律", "中等规律", "规律稳定", "高度规律、循环重复"),
    )
    brightness = level(
        controls.timbre_brightness,
        ("非常暗淡柔和", "偏暗柔和", "明暗适中", "较明亮清晰", "非常明亮清透"),
    )
    dynamics = level(
        controls.dynamic_variation,
        ("几乎恒定、起伏极小", "轻微起伏", "中等起伏", "明显起伏", "大幅强弱变化"),
    )
    tempo = controls.tempo
    if tempo < 60:
        tempo_feel = "缓慢沉静"
    elif tempo < 90:
        tempo_feel = "偏慢舒缓"
    else:
        tempo_feel = "中速平稳"
    return (
        f"整体速度感受：{tempo_feel}（目标约 {tempo} BPM）；"
        f"节奏感受：{rhythm}；"
        f"音色感受：{brightness}；"
        f"动态感受：{dynamics}。"
        "主题的场景、情绪、乐器选择必须与上述感受一致，"
        "但不要在 theme/title 里写出 BPM、数值或「节奏规律性」等实验参数名。"
    )


def generate_theme_with_qwen(
    config: dict[str, str],
    controls: MusicControls,
) -> ThemeIdea:
    """用 DashScope OpenAI 兼容接口，按实验参数生成匹配的安抚向主题。"""
    api_key = config.get("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        raise ValueError("请在 .env 中设置 DASHSCOPE_API_KEY")
    base = normalize_qwen_base(config.get("QWEN_BASE_URL", "") or DEFAULT_QWEN_BASE)
    model = config.get("QWEN_MODEL", "").strip() or DEFAULT_QWEN_MODEL
    seed = secrets.token_hex(4)
    control_brief = describe_controls_for_theme(controls)
    payload = {
        "model": model,
        "temperature": 1.0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是音乐实验助手。请根据给定的速度/节奏/音色/动态感受，"
                    "生成一段匹配的情绪安抚纯音乐主题。"
                    "只输出 JSON，不要其他文字。格式："
                    '{"theme":"中文主题描述，含场景、情绪、主要乐器，不要写BPM或数值参数",'
                    '"title":"不超过12个汉字的短标题"}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"随机种子 {seed}。请给出一个新的、不重复的安抚向纯音乐主题。\n"
                    f"必须符合以下感受约束：{control_brief}"
                ),
            },
        ],
    }
    result = request_json("POST", f"{base}/chat/completions", api_key, payload)
    try:
        content = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError(f"Qwen 响应格式异常：{result}") from error
    return parse_theme_json(str(content))


def generate(
    api_key: str,
    callback_url: str,
    prompt: str,
    title: str,
    duration: int,
) -> str:
    """提交音乐生成任务并返回任务 ID。"""
    # instrumental=true 时官方只需 style + title；结构约束放进 style
    payload: dict[str, Any] = {
        "customMode": True,
        "instrumental": True,
        "model": MODEL,
        "callBackUrl": callback_url,
        "style": prompt,
        "title": title,
        "duration": duration,
    }
    result = request_json("POST", f"{API_BASE_URL}/generate", api_key, payload)
    if result.get("code") != 200:
        raise RuntimeError(f"Suno API 请求失败：{result.get('msg', result)}")
    try:
        return str(result["data"]["taskId"])
    except (KeyError, TypeError) as error:
        raise RuntimeError(f"响应中缺少任务 ID：{result}") from error


def extract_tracks(payload_data: dict[str, Any]) -> list[dict[str, Any]]:
    """兼容 record-info / 回调里几种可能的音轨列表字段。"""
    response = payload_data.get("response")
    if isinstance(response, list):
        return [item for item in response if isinstance(item, dict)]
    if isinstance(response, dict):
        for key in ("data", "sunoData", "tracks"):
            value = response.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    for key in ("data", "sunoData", "tracks"):
        value = payload_data.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []


def get_callback_tracks(task_id: str) -> list[dict[str, Any]] | None:
    """若回调已 complete，直接返回音轨列表。"""
    with _callback_lock:
        tracks = _callback_tracks.get(task_id)
        return list(tracks) if tracks is not None else None


def wait_for_tracks(api_key: str, task_id: str) -> list[dict[str, Any]]:
    """优先用回调结果；否则轮询 record-info，直到成功或超时。"""
    deadline = time.monotonic() + TIMEOUT_SECONDS
    url = f"{API_BASE_URL}/generate/record-info?{urlencode({'taskId': task_id})}"
    while time.monotonic() < deadline:
        cached = get_callback_tracks(task_id)
        if cached:
            print("任务状态：SUCCESS（来自回调）")
            return cached
        result = request_json("GET", url, api_key)
        if result.get("code") != 200:
            raise RuntimeError(f"查询任务失败：{result.get('msg', result)}")
        data = result["data"]
        status = data.get("status")
        print(f"任务状态：{status}")
        if status == "SUCCESS":
            tracks = extract_tracks(data if isinstance(data, dict) else {})
            if not tracks:
                cached = get_callback_tracks(task_id)
                if cached:
                    return cached
                raise RuntimeError(f"任务成功但未解析到音轨：{data}")
            return tracks
        # PENDING/TEXT_SUCCESS/FIRST_SUCCESS/GENERATING 都是中间态，继续等
        if status not in PENDING_STATUSES:
            raise RuntimeError(f"音乐生成失败，状态：{status}")
        time.sleep(POLL_SECONDS)
    raise TimeoutError(f"等待超过 {TIMEOUT_SECONDS} 秒，请稍后用任务 ID 查询")


def track_audio_urls(track: dict[str, Any]) -> list[str]:
    """按稳定性排序的候选下载地址。"""
    urls: list[str] = []
    for key in ("source_audio_url", "audio_url", "source_stream_audio_url", "stream_audio_url"):
        value = str(track.get(key) or "").strip()
        if value and value not in urls:
            urls.append(value)
    return urls


def download_file(url: str, path: Path) -> Path:
    """把远程 mp3 下载到本地。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(
        url,
        headers={"User-Agent": "SunoClient/1.0 (+https://github.com/)"},
    )
    with urlopen(request, timeout=120) as response:
        path.write_bytes(response.read())
    return path


def download_track(track: dict[str, Any], path: Path) -> Path:
    """依次尝试多个 URL，直到下载成功。"""
    errors: list[str] = []
    for url in track_audio_urls(track):
        try:
            return download_file(url, path)
        except (HTTPError, URLError, TimeoutError, OSError) as error:
            errors.append(f"{url} -> {error}")
    raise RuntimeError("下载失败：\n" + "\n".join(errors))


def play_local(path: Path) -> None:
    """用本机播放器播放；macOS 优先 afplay。"""
    if shutil.which("afplay"):
        print(f"正在播放：{path.name}（Ctrl+C 可跳过当前首）")
        try:
            subprocess.run(["afplay", str(path)], check=False)
        except KeyboardInterrupt:
            print("\n已跳过当前首")
        return
    if shutil.which("open"):
        subprocess.run(["open", str(path)], check=False)
        print(f"已用系统默认播放器打开：{path}")
        return
    print(f"未找到播放器，请手动打开：{path}")


def save_and_play_tracks(task_id: str, tracks: list[dict[str, Any]]) -> list[Path]:
    """下载全部音轨到 outputs/，并依次播放。"""
    saved: list[Path] = []
    for index, track in enumerate(tracks, start=1):
        if not track_audio_urls(track):
            print(f"音轨 {index} 缺少 audio_url，跳过")
            continue
        track_id = str(track.get("id") or index)
        path = OUTPUT_DIR / f"{task_id}_{index}_{track_id}.mp3"
        print(f"正在下载音轨 {index}…")
        download_track(track, path)
        print(f"已保存：{path}")
        saved.append(path)
    if not saved:
        raise RuntimeError("没有可播放的音轨")
    for path in saved:
        play_local(path)
    return saved


def save_callback(payload: dict[str, Any]) -> Path:
    """把每次回调原文保存到本地。"""
    out_dir = ROOT / "callbacks"
    out_dir.mkdir(exist_ok=True)
    data = payload.get("data") or {}
    task_id = str(data.get("task_id") or "unknown")
    stage = str(data.get("callbackType") or "unknown")
    path = out_dir / f"{task_id}_{stage}_{secrets.token_hex(4)}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def handle_payload(payload: dict[str, Any]) -> None:
    """按官方回调字段处理结果。"""
    code = payload.get("code")
    msg = payload.get("msg")
    data = payload.get("data") or {}
    task_id = data.get("task_id")
    stage = data.get("callbackType")
    tracks = data.get("data") or []
    saved = save_callback(payload)
    print(f"收到回调：task_id={task_id} stage={stage} code={code} msg={msg}")
    print(f"已保存：{saved}")
    if code != 200:
        print(f"生成失败：{msg}")
        return
    if stage in {"text", "first"}:
        print(f"中间阶段 {stage}，继续等待 complete")
        return
    if stage != "complete":
        print(f"未知阶段：{stage}")
        return
    print(f"回调完成，共 {len(tracks)} 首")
    for index, track in enumerate(tracks, start=1):
        print(f"音轨 {index}：{track.get('audio_url')}")
    if task_id and isinstance(tracks, list):
        with _callback_lock:
            _callback_tracks[str(task_id)] = [
                item for item in tracks if isinstance(item, dict)
            ]


class CallbackHandler(BaseHTTPRequestHandler):
    """接收 Suno POST JSON 回调，15 秒内返回 200。"""

    server_version = "SunoCallback/1.0"

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != CALLBACK_PATH:
            self._json(404, {"status": "not_found"})
            return
        token = parse_qs(parsed.query).get("token", [""])[0]
        expected = getattr(self.server, "callback_token", "")
        if not secrets.compare_digest(token, expected):
            self._json(401, {"status": "unauthorized"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise TypeError("回调正文必须是 JSON 对象")
            handle_payload(payload)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, OSError) as error:
            print(f"回调处理失败：{error}")
        self._json(200, {"status": "received"})

    def log_message(self, format: str, *args: object) -> None:
        print(f"[callback] {format % args}")

    def _json(self, status: int, body: dict[str, Any]) -> None:
        content = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def start_callback_server(token: str) -> ThreadingHTTPServer:
    """后台启动本地回调服务。"""
    server = ThreadingHTTPServer((CALLBACK_HOST, CALLBACK_PORT), CallbackHandler)
    server.callback_token = token  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"本地回调已启动：http://{CALLBACK_HOST}:{CALLBACK_PORT}{CALLBACK_PATH}")
    return server


def check_existing_ngrok() -> str | None:
    """检查是否已有 ngrok 在运行，若有则返回其 https 公网地址。"""
    try:
        result = request_json("GET", NGROK_API)
        for tunnel in result.get("tunnels", []):
            public_url = str(tunnel.get("public_url") or "")
            if public_url.startswith("https://"):
                return public_url.rstrip("/")
    except RuntimeError:
        pass
    return None


def start_ngrok(port: int) -> subprocess.Popen[bytes]:
    """启动 ngrok，把本地端口暴露为公网 HTTPS。"""
    ngrok = shutil.which("ngrok")
    if not ngrok:
        raise RuntimeError("未找到 ngrok，请先安装：brew install ngrok")
    # 不丢弃 stderr，方便排查问题
    return subprocess.Popen(
        [ngrok, "http", str(port), "--log=stdout"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def wait_ngrok_https(timeout: float = 30, process: subprocess.Popen[bytes] | None = None) -> str:
    """从本机 ngrok API 读取公网 HTTPS 地址。"""
    deadline = time.monotonic() + timeout
    last_error = ""
    attempt = 0
    while time.monotonic() < deadline:
        # 检查 ngrok 进程是否已退出
        if process is not None and process.poll() is not None:
            stderr_tail = ""
            if process.stderr:
                try:
                    stderr_tail = process.stderr.read().decode("utf-8", errors="replace")[-500:]
                except OSError:
                    pass
            raise RuntimeError(f"ngrok 进程已退出（code={process.returncode}）\n{stderr_tail}")
        attempt += 1
        try:
            tunnels = request_json("GET", NGROK_API).get("tunnels", [])
            for tunnel in tunnels:
                public_url = str(tunnel.get("public_url") or "")
                if public_url.startswith("https://"):
                    return public_url.rstrip("/")
            last_error = "尚未拿到 https 隧道"
        except RuntimeError as error:
            last_error = str(error)
            # 503 通常是 ngrok 还在初始化，多等一会
            if "503" in last_error and attempt <= 4:
                print(f"  ngrok API 返回503，等待初始化…（第{attempt}次）")
        time.sleep(1)
    raise TimeoutError(f"等待 ngrok 超时（{timeout}s）：{last_error}")


def resolve_callback_url(
    config: dict[str, str], token: str
) -> tuple[str, subprocess.Popen[bytes] | None]:
    """优先用 .env 里的公网地址；否则自动起 ngrok。"""
    configured = config.get("SUNO_CALLBACK_URL", "").strip()
    if configured:
        parsed = urlparse(configured)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("SUNO_CALLBACK_URL 必须是 http/https 地址")
        if parsed.hostname in {"localhost", "127.0.0.1"}:
            raise ValueError("SUNO_CALLBACK_URL 不能是 localhost，请留空让脚本自动开 ngrok")
        print(f"使用配置的回调地址：{configured}")
        return configured, None

    # 先检查是否已有 ngrok 在运行
    existing_url = check_existing_ngrok()
    if existing_url:
        print(f"检测到已有 ngrok 运行，复用：{existing_url}")
        callback_url = f"{existing_url}{CALLBACK_PATH}?token={token}"
        print(f"公网回调地址：{callback_url}")
        return callback_url, None

    print("未配置 SUNO_CALLBACK_URL，自动启动 ngrok…")
    process = start_ngrok(CALLBACK_PORT)
    try:
        public_base = wait_ngrok_https(process=process)
    except Exception:
        process.terminate()
        process.wait(timeout=5)
        raise
    callback_url = f"{public_base}{CALLBACK_PATH}?token={token}"
    print(f"公网回调地址：{callback_url}")
    return callback_url, process


def _closest_code(value: int, code_map: dict[int, str]) -> str:
    """找最接近的编码。"""
    return code_map[min(code_map, key=lambda k: abs(k - value))]


def copy_to_experimental(controls: MusicControls, saved_paths: list[Path]) -> None:
    """询问实验类型(a/b/c)，将音乐文件复制到对应的 experimental_data 文件夹。"""
    if not saved_paths:
        return

    # 计算文件夹编码
    t_code = _closest_code(controls.tempo, TEMPO_CODES)
    r_code = _closest_code(controls.rhythmic_regularity, RHYTHM_CODES)
    b_code = _closest_code(controls.timbre_brightness, BRIGHT_CODES)
    d_code = _closest_code(controls.dynamic_variation, DYN_CODES)
    folder_code = f'{t_code}{r_code}{b_code}{d_code}'

    print(f'\n音乐参数对应条件：{folder_code}')
    print('请选择实验类型：')
    print('  [a] 真反馈实验 1')
    print('  [b] 真反馈实验 2')
    print('  [c] yoked 伪反馈')

    while True:
        exp = input('输入 a/b/c（直接回车跳过）：').strip().lower()
        if exp in ('a', 'b', 'c'):
            break
        if not exp:
            print('已跳过。')
            return
        print('请输入 a、b 或 c')

    dest_dir = EXPERIMENTAL_DATA_DIR / folder_code / exp
    dest_dir.mkdir(parents=True, exist_ok=True)

    for src in saved_paths:
        dest = dest_dir / src.name
        shutil.copy2(src, dest)
        print(f'已复制：{dest}')

    # 保存音乐参数
    params_path = dest_dir / 'music_params.json'
    with open(params_path, 'w', encoding='utf-8') as f:
        json.dump({
            'tempo': controls.tempo,
            'rhythmic_regularity': controls.rhythmic_regularity,
            'timbre_brightness': controls.timbre_brightness,
            'dynamic_variation': controls.dynamic_variation,
        }, f, ensure_ascii=False, indent=2)

    print(f'参数已保存：{params_path}')
    print(f'全部文件在：{dest_dir}')


def ask_int(
    label: str,
    minimum: int,
    maximum: int | None = None,
    default: int | None = None,
) -> int:
    """从终端读取整数；直接回车可用默认值。"""
    while True:
        raw = input(label).strip()
        if not raw and default is not None:
            return default
        try:
            value = int(raw)
        except ValueError:
            print("请输入整数")
            continue
        if maximum is None:
            if value < minimum:
                print(f"请输入 >= {minimum} 的整数")
                continue
        elif not minimum <= value <= maximum:
            print(f"请输入 {minimum}–{maximum} 之间的整数")
            continue
        return value


def ask_inputs() -> tuple[MusicControls, int, str, str]:
    """交互输入实验参数；数值项默认 50，时长默认 60。"""
    print("请输入实验参数（直接回车使用默认值；主题留空则由 Qwen 随机生成）")
    theme = input("主题（可留空）：").strip()
    title = input("标题（可留空）：").strip()
    tempo = ask_int("速度 Tempo BPM 50-90（默认 60）：", 50, 90, default=60)
    rhythm = ask_int("节奏规律性 0-100（默认 50）：", 0, 100, default=50)
    brightness = ask_int("音色明亮度 0-100（默认 50）：", 0, 100, default=50)
    dynamics = ask_int("动态变化幅度 0-100（默认 50）：", 0, 100, default=50)
    duration = ask_int(
        f"时长秒数 10-360（默认 {DEFAULT_DURATION}）：",
        10,
        360,
        default=DEFAULT_DURATION,
    )
    controls = MusicControls(tempo, rhythm, brightness, dynamics)
    return controls, duration, theme, title


def main() -> None:
    """交互输入参数后：主题生成 → 回调/ngrok → Suno 生成 → 轮询。"""
    try:
        config = get_config()
    except (OSError, ValueError) as error:
        raise SystemExit(f"错误：无法读取 .env：{error}") from error

    api_key = config.get("SUNO_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("错误：请在 .env 中设置 SUNO_API_KEY")

    try:
        controls, duration, theme, title_input = ask_inputs()
        validate_controls(controls)
    except (EOFError, KeyboardInterrupt):
        raise SystemExit("\n已取消") from None

    token = config.get("CALLBACK_TOKEN", "").strip() or secrets.token_urlsafe(24)
    if not config.get("CALLBACK_TOKEN", "").strip():
        print(f"未设置 CALLBACK_TOKEN，本次临时使用：{token}")

    server: ThreadingHTTPServer | None = None
    ngrok_process: subprocess.Popen[bytes] | None = None
    try:
        if theme:
            idea = ThemeIdea(theme=theme, title=title_input or "安抚音乐实验")
            print(f"使用手动主题：{idea.theme}")
        else:
            print("正在用 Qwen 随机生成主题…")
            idea = generate_theme_with_qwen(config, controls)
            print(f"LLM 主题：{idea.theme}")
            print(f"LLM 标题：{idea.title}")
        title = title_input or idea.title
        final_prompt = build_prompt(idea.theme, controls)
        if len(final_prompt) > 1000:
            raise ValueError("组合后的音乐描述超过 style 1000 字符限制")

        server = start_callback_server(token)
        callback_url, ngrok_process = resolve_callback_url(config, token)
        task_id = generate(api_key, callback_url, final_prompt, title, duration)
        print(f"模型：{MODEL}，时长：{duration}s")
        print(f"任务 ID：{task_id}")
        tracks = wait_for_tracks(api_key, task_id)
        for index, track in enumerate(tracks, start=1):
            print(f"音轨 {index}：{track.get('audio_url')}")
        saved = save_and_play_tracks(task_id, tracks)
        copy_to_experimental(controls, saved)
    except (RuntimeError, TimeoutError, ValueError, OSError) as error:
        raise SystemExit(f"错误：{error}") from error
    finally:
        if ngrok_process is not None and ngrok_process.poll() is None:
            ngrok_process.terminate()
            try:
                ngrok_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                ngrok_process.kill()
            print("已关闭 ngrok")
        if server is not None:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    main()
