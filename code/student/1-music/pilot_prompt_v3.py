"""提示词 v3 小规模试跑：只验证新写法能否把 D/R/B 推到目标档次。

与旧的 fill_empty_cells.py 的区别：
1. 风格字段只用英文风格标签（Suno 的 style 更认标签），去掉 0–100 数值刻度和 BPM「严格」等硬指令。
2. 用官方接口的 negativeTags 排除不想要的特征（每个档次各有正向标签和负向标签）。
3. 模型仍用 V5_5，与旧 108 首一致，避免模型版本成为隐藏变量。
4. 只跑 PILOT_CELLS 里的格子，每格 1 个任务（出 2 首）；不自动补格子，不改分档规则。
5. 结果写入 data/exp2_v2_music/pilot_v3_log.csv，与旧日志分开。

用法（先预演，不花额度）：
    conda run -n exp2music python code/student/1-music/pilot_prompt_v3.py --dry-run
确认提示词后，联网实跑（会消耗 Suno 额度）：
    conda run -n exp2music python code/student/1-music/pilot_prompt_v3.py --live
"""

from __future__ import annotations

import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "code" / "analysis"))

import generate_music as gm  # noqa: E402
import exp2_param_rules as rules  # noqa: E402

MODEL = "V5_5"                      # 与旧 108 首一致
PILOT_CELLS = ["T1R3B2D2", "T2R3B2D3", "T1R3B1D3"]   # v4：R3 格的试跑
DURATION = 60
CALLBACK_URL = "https://example.com/suno-callback"  # 只靠轮询，回调地址仅占位
STYLE_LIMIT = 1000                  # 官方 style 字段上限（字符）

OUT_DIR = ROOT / "data" / "exp2_v2_music"
RAW_DIR = OUT_DIR / "pilot_v4_raw"
LOG_CSV = OUT_DIR / "pilot_v4_log.csv"
LOG_FIELDS = [
    "cell", "task_id", "track_idx", "file", "duration_sec", "bpm", "pulse",
    "centroid_hz", "dr_db", "measured_cell", "hit_target", "style", "negative_tags",
]

BASE_POS = "calm instrumental, no vocals, relaxing piano and strings"
# R3（稳定节拍）的格子：钢琴氛围音乐很难出现清晰脉冲（v3 试跑 0/4），改用低速电子律动作底色
BASE_GROOVE = "calm instrumental downtempo electronic, no vocals"

TEMPO_POS = {
    "T1": "slow tempo, around 60 BPM",
    "T2": "gentle moderate tempo, around 80 BPM",
}

# 每个维度的正向标签（写进 style）与负向标签（写进 negativeTags）
RHYTHM = {
    "R1": ("free rhythm, rubato, no steady beat, drifting pulse",
           "steady beat, drums, metronome, rhythmic loop"),
    "R2": ("soft gentle pulse, light rhythmic variation",
           "rigid steady beat, drums"),
    "R3": ("steady four-on-the-floor kick, clear hi-hat pulse, locked-in metronomic groove",
           "rubato, free rhythm, irregular, drifting, ambient drone"),
}
TIMBRE = {
    "B1": ("dark warm tone, low register, cello and warm bass, muffled, mellow",
           "bright, shimmering, high-pitched, bells, glockenspiel, sparkling"),
    "B2": ("neutral natural tone, mid-range piano",
           "very dark, very bright"),
    "B3": ("bright clear tone, glockenspiel, harp, high piano, sparkling high overtones",
           "dark, muffled, bass-heavy, warm low register"),
}
DYNAMICS = {
    "D1": ("constant volume, steady level, flat dynamics",
           "crescendo, swell, dynamic contrast, dramatic build-up, fade in"),
    "D2": ("gentle dynamic swells, soft breathing volume changes",
           "constant volume, flat dynamics"),
    "D3": ("wide dynamic range, very quiet passages alternating with loud peaks, dramatic crescendo",
           "compressed, constant volume, flat dynamics, loud mastering"),
}


def build_style_and_negative(cell: str) -> tuple[str, str]:
    """按组合码拼出 style 与 negativeTags；超长则报错，不截断。R3 用律动底色（见 BASE_GROOVE）。"""
    t, r, b, d = cell[0:2], cell[2:4], cell[4:6], cell[6:8]
    r_pos, r_neg = RHYTHM[r]
    b_pos, b_neg = TIMBRE[b]
    d_pos, d_neg = DYNAMICS[d]
    base = BASE_GROOVE if r == "R3" else BASE_POS
    style = ", ".join([base, TEMPO_POS[t], r_pos, b_pos, d_pos])
    negatives = [x.strip() for part in (r_neg, b_neg, d_neg) for x in part.split(",")]
    # 去重并保持顺序
    seen: list[str] = []
    for item in negatives:
        if item and item not in seen:
            seen.append(item)
    negative = ", ".join(seen)
    if len(style) > STYLE_LIMIT:
        raise ValueError(f"{cell} 的 style 长度 {len(style)} 超过 {STYLE_LIMIT}")
    return style, negative


def measure_normalized(path: Path) -> dict[str, Any]:
    """线性增益归一化到目标响度后复测（归一化副本写到临时目录，原始文件不动）。"""
    import tempfile

    import build_exp2_54_music as builder  # 复用正式流程的增益函数

    pre = rules.measure_mp3(path)
    tmp = Path(tempfile.mkdtemp()) / path.name
    builder.ffmpeg_gain(path, tmp, rules.TARGET_RMS_DB - pre["mean_rms_db"])
    return rules.measure_mp3(tmp)


def submit(api_key: str, cell: str, style: str, negative: str) -> str:
    """提交 customMode=true、instrumental=true 的任务，带 negativeTags，返回 taskId。"""
    payload: dict[str, Any] = {
        "customMode": True,
        "instrumental": True,
        "model": MODEL,
        "callBackUrl": CALLBACK_URL,
        "style": style,
        "negativeTags": negative,
        "title": f"exp2 pilot {cell}",
        "duration": DURATION,
    }
    result = gm.request_json("POST", f"{gm.API_BASE_URL}/generate", api_key, payload)
    if result.get("code") != 200:
        raise RuntimeError(f"{cell} 提交失败：{result.get('msg', result)}")
    return str(result["data"]["taskId"])


def run_cell(api_key: str, cell: str, style: str, negative: str) -> list[dict[str, Any]]:
    """提交一个任务、等待、下载、实测，返回每首的记录。"""
    task_id = submit(api_key, cell, style, negative)
    print(f"[{cell}] 已提交 taskId={task_id}")
    tracks = gm.wait_for_tracks(api_key, task_id)
    rows: list[dict[str, Any]] = []
    for idx, track in enumerate(tracks, start=1):
        if not gm.track_audio_urls(track):
            continue
        path = RAW_DIR / f"{cell}_{task_id}_{idx}.mp3"
        gm.download_track(track, path)
        # 与正式流程一致：先归一化到 -22.5 dBFS，再按归一化后的值分档
        m = measure_normalized(path)
        got = rules.classify_measured(m)
        rows.append({
            "cell": cell, "task_id": task_id, "track_idx": idx,
            "file": str(path.relative_to(ROOT)), "duration_sec": m["duration_sec"],
            "bpm": m["bpm"], "pulse": m["pulse"], "centroid_hz": m["centroid_hz"],
            "dr_db": m["dr_db"], "measured_cell": got, "hit_target": got == cell,
            "style": style, "negative_tags": negative,
        })
        print(f"  {cell} <- {path.name}: 实测 {got}（bpm {m['bpm']}, 脉冲 {m['pulse']}, "
              f"质心 {m['centroid_hz']}, 动态 {m['dr_db']}）")
    return rows


def dry_run() -> None:
    """只打印将要发送的提示词，不联网、不花额度。"""
    for cell in PILOT_CELLS:
        style, negative = build_style_and_negative(cell)
        print(f"\n### {cell}  （style {len(style)} 字符）")
        print(f"style: {style}")
        print(f"negativeTags: {negative}")


def live_run() -> None:
    """实跑：每个试跑格子 1 个任务。"""
    config = gm.get_config()
    api_key = config.get("SUNO_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("缺少 SUNO_API_KEY")
    gm.POLL_SECONDS = 15
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    before = float(gm.request_json("GET", f"{gm.API_BASE_URL}/generate/credit", api_key).get("data", -1))
    print(f"提交前额度：{before}")
    if before < 60:
        raise SystemExit("额度不足，停止")

    jobs = [(c, *build_style_and_negative(c)) for c in PILOT_CELLS]
    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(run_cell, api_key, c, s, n) for c, s, n in jobs]
        for fut, (c, _, _) in zip(futures, jobs):
            try:
                all_rows.extend(fut.result())
            except Exception as err:  # noqa: BLE001 - 单个任务失败不影响其它任务
                print(f"[{c}] 失败：{err}")

    new = not LOG_CSV.exists()
    with LOG_CSV.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        for row in all_rows:
            w.writerow({k: row.get(k, "") for k in LOG_FIELDS})

    after = float(gm.request_json("GET", f"{gm.API_BASE_URL}/generate/credit", api_key).get("data", -1))
    hits = sum(1 for r in all_rows if r["hit_target"])
    print(f"\n试跑完成：{len(all_rows)} 首，精确命中 {hits} 首。")
    print(f"额度：{before} → {after}（本次用 {before - after}）")


if __name__ == "__main__":
    if "--live" in sys.argv:
        live_run()
    else:
        dry_run()
