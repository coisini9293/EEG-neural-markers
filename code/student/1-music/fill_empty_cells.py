"""按固定分档规则，为「实测后仍为空」的格子补生成 Suno 音乐。

流程（每一轮）：
1. 对每个尚未填上的目标格子，用 Qwen 生成主题，按该格子的档次写提示词，提交 1 个 Suno 任务（出 2 首）。
2. 下载后立刻实测 T/R/B/D（口径同声学审计，见 code/analysis/exp2_param_rules.py）。
3. 用固定切点判定每首实际落入哪个格子；落入任何一个空格子都算填上。
4. 没命中的格子，按「实测档次与目标档次的差」微调下一轮提示词里的数值，再试，直到命中或达到轮数上限。

提示词里的数值只是引导，**分档只看实测**。每一首的提示词、实测值、归属格子都写入
data/exp2_v2_music/generation_log.csv，便于在论文里说明。

运行（需联网和 .env 里的 SUNO_API_KEY / DASHSCOPE_API_KEY）：
    conda run -n exp2music python code/student/1-music/fill_empty_cells.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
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

OUT_DIR = ROOT / "data" / "exp2_v2_music"
RAW_DIR = OUT_DIR / "raw_generated"
LOG_CSV = OUT_DIR / "generation_log.csv"
STATE_JSON = OUT_DIR / "generation_state.json"
AUDIT_CSV = ROOT / "results" / "suno_acoustic_audit" / "all_108_tracks_acoustic_features.csv"

MAX_ROUNDS = 8
MIN_CREDITS = 120           # 剩余额度低于此值就停止
BOUNDARY_ACCEPT_AFTER = 4   # 同一格子试满这么多轮后，边界曲也接受
DURATION = 60
CALLBACK_URL = "https://example.com/suno-callback"  # 只靠轮询取结果，回调地址仅占位
LEVEL_START = {1: 10, 2: 50, 3: 90}
STEP = 12
TEMPO_STEP = 4

HINTS = {
    "R": {1: "没有固定拍点，节奏松散自由、不规则", 2: "有轻柔的拍点但带有变化", 3: "节拍稳定均匀，固定重复的律动型，节奏规整清晰"},
    "B": {1: "音色暗而温暖，低频厚重，滤掉高频，没有明亮的泛音", 2: "音色中性自然", 3: "音色明亮清透，高频丰富，如钟琴、高音区钢琴、竖琴泛音"},
    "D": {1: "全曲音量与力度保持恒定，没有渐强渐弱", 2: "力度有柔和起伏", 3: "力度起伏明显，从很弱到较强再回落，强弱对比大"},
}

LOG_FIELDS = [
    "round", "target_cell", "task_id", "track_idx", "file", "prompt_tempo", "prompt_R", "prompt_B", "prompt_D",
    "theme", "title", "duration_sec", "bpm", "pulse", "centroid_hz", "dr_db", "mean_rms_db",
    "measured_cell", "hit_target", "fills_cell", "boundary", "margin_score",
]


@dataclass
class CellState:
    cell: str
    tempo: int
    R: int
    B: int
    D: int
    attempts: int = 0
    filled: bool = False
    filled_by: str = ""


def levels_of(cell: str) -> tuple[int, int, int, int]:
    return int(cell[1]), int(cell[3]), int(cell[5]), int(cell[7])


def initial_state(cell: str) -> CellState:
    t, r, b, d = levels_of(cell)
    return CellState(cell, 60 if t == 1 else 82, LEVEL_START[r], LEVEL_START[b], LEVEL_START[d])


def build_prompt_v2(theme: str, st: CellState) -> str:
    _, r, b, d = levels_of(st.cell)
    controls = gm.MusicControls(st.tempo, st.R, st.B, st.D)
    base = gm.build_prompt(theme, controls)
    hint = "；".join([HINTS["R"][r], HINTS["B"][b], HINTS["D"][d]])
    return f"{base}具体要求：{hint}。"[:1000]


def credits(api_key: str) -> float:
    res = gm.request_json("GET", f"{gm.API_BASE_URL}/generate/credit", api_key)
    return float(res.get("data", -1))


def run_task(config: dict[str, str], st: CellState, round_no: int) -> dict[str, Any]:
    """提交一个任务并下载音轨（在线程里跑）。"""
    api_key = config["SUNO_API_KEY"].strip()
    controls = gm.MusicControls(st.tempo, st.R, st.B, st.D)
    idea = gm.generate_theme_with_qwen(config, controls)
    prompt = build_prompt_v2(idea.theme, st)
    task_id = gm.generate(api_key, CALLBACK_URL, prompt, idea.title, DURATION)
    tracks = gm.wait_for_tracks(api_key, task_id)
    files: list[Path] = []
    for idx, track in enumerate(tracks, start=1):
        if not gm.track_audio_urls(track):
            continue
        path = RAW_DIR / f"{st.cell}_r{round_no}_{task_id}_{idx}.mp3"
        gm.download_track(track, path)
        files.append(path)
    return {"st": st, "task_id": task_id, "theme": idea.theme, "title": idea.title, "files": files, "prompt": prompt}


def load_state() -> dict[str, CellState]:
    if STATE_JSON.exists():
        raw = json.loads(STATE_JSON.read_text(encoding="utf-8"))
        return {k: CellState(**v) for k, v in raw.items()}
    return {}


def save_state(states: dict[str, CellState]) -> None:
    STATE_JSON.write_text(
        json.dumps({k: asdict(v) for k, v in states.items()}, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def append_log(row: dict[str, Any]) -> None:
    new = not LOG_CSV.exists()
    with LOG_CSV.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_FIELDS})


def existing_cells() -> set[str]:
    """已有 108 首按固定规则实测后占据的格子。"""
    import pandas as pd

    g = pd.read_csv(AUDIT_CSV, encoding="utf-8-sig")
    return {
        rules.classify(*r)
        for r in g[["bpm_tempogram_45_110", "rhythm_pulse_clarity", "spectral_centroid_mean_hz", "dynamic_range_p95_p10_db"]].values
    }


def adjust(st: CellState, best: dict[str, Any]) -> None:
    """按最接近目标的那首的实测档次，微调下一轮提示词数值。"""
    t, r, b, d = levels_of(st.cell)
    m = best
    bpm_lvl = 1 if m["bpm"] < rules.T_SPLIT_BPM else 2
    if bpm_lvl < t:
        st.tempo = min(90, st.tempo + TEMPO_STEP)
    elif bpm_lvl > t:
        st.tempo = max(50, st.tempo - TEMPO_STEP)
    for key, target, val, cuts in (
        ("R", r, m["pulse"], rules.R_CUTS),
        ("B", b, m["centroid_hz"], rules.B_CUTS_HZ),
        ("D", d, m["dr_db"], rules.D_CUTS_DB),
    ):
        lvl = rules._tri_level(val, cuts)
        cur = getattr(st, key)
        if lvl < target:
            setattr(st, key, min(100, cur + STEP))
        elif lvl > target:
            setattr(st, key, max(0, cur - STEP))


def matched_dims(cell: str, m: dict[str, Any]) -> int:
    got = rules.classify_measured(m)
    return sum(1 for a, b in zip(cell[1::2], got[1::2]) if a == b)


def recover_orphans(states: dict[str, CellState]) -> int:
    """把已下载但没写进日志的文件补测并入日志（进程中途被杀时用）。提示词信息无法恢复，留空。"""
    import pandas as pd

    logged = set()
    if LOG_CSV.exists():
        logged = set(pd.read_csv(LOG_CSV, encoding="utf-8-sig")["file"].astype(str))
    n = 0
    for f in sorted(RAW_DIR.glob("*.mp3")):
        rel = str(f.relative_to(ROOT))
        if rel in logged:
            continue
        stem = f.stem.split("_")  # 组合码, r轮次, taskId, 序号
        target_cell, round_tag, task_id, idx = stem[0], stem[1], stem[2], stem[3]
        m = rules.measure_mp3(f)
        got = rules.classify_measured(m)
        bd = rules.is_boundary(m["bpm"], m["pulse"], m["centroid_hz"], m["dr_db"])
        score = rules.margin_score(m["bpm"], m["pulse"], m["centroid_hz"], m["dr_db"])
        fills = ""
        tgt = states.get(got)
        if tgt and not tgt.filled and m["duration_sec"] >= rules.MIN_DURATION_SEC and not bd:
            tgt.filled, tgt.filled_by, fills = True, str(f), got
        append_log({
            "round": round_tag.lstrip("r"), "target_cell": target_cell, "task_id": task_id, "track_idx": idx,
            "file": rel, "theme": "(进程中断后补测，提示词未保存)",
            "duration_sec": m["duration_sec"], "bpm": m["bpm"], "pulse": m["pulse"],
            "centroid_hz": m["centroid_hz"], "dr_db": m["dr_db"], "mean_rms_db": m["mean_rms_db"],
            "measured_cell": got, "hit_target": got == target_cell, "fills_cell": fills,
            "boundary": bd, "margin_score": round(score, 2),
        })
        print(f"  补测 {f.name}: 实测 {got}{'  ✓填上 ' + fills if fills else ''}")
        n += 1
    return n


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    config = gm.get_config()
    api_key = config.get("SUNO_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("缺少 SUNO_API_KEY")
    gm.POLL_SECONDS = 15

    states = load_state()
    if not states:
        for c in sorted(set(rules.ALL_CELLS) - existing_cells()):
            states[c] = initial_state(c)
        save_state(states)
    print(f"目标格子 {len(states)} 个：{sorted(states)}")
    print(f"剩余额度：{credits(api_key)}")
    print(f"补测遗留文件 {recover_orphans(states)} 个")
    save_state(states)

    for round_no in range(1, MAX_ROUNDS + 1):
        todo = [s for s in states.values() if not s.filled]
        if not todo:
            print("所有目标格子已填上。")
            break
        left = credits(api_key)
        print(f"\n=== 第 {round_no} 轮：{len(todo)} 个格子待填，额度 {left} ===")
        if left < MIN_CREDITS:
            print("额度不足，停止。")
            break

        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=min(9, len(todo))) as pool:
            futs = {pool.submit(run_task, config, s, round_no): s for s in todo}
            for fut in as_completed(futs):
                s = futs[fut]
                try:
                    results.append(fut.result())
                    print(f"[{s.cell}] 任务完成")
                except Exception as err:  # noqa: BLE001 - 单个任务失败不应中断整轮
                    print(f"[{s.cell}] 任务失败：{err}")
                s.attempts += 1

        for res in results:
            st: CellState = res["st"]
            measured: list[dict[str, Any]] = []
            for idx, f in enumerate(res["files"], start=1):
                m = rules.measure_mp3(f)
                got = rules.classify_measured(m)
                bd = rules.is_boundary(m["bpm"], m["pulse"], m["centroid_hz"], m["dr_db"])
                score = rules.margin_score(m["bpm"], m["pulse"], m["centroid_hz"], m["dr_db"])
                m["file"] = str(f)
                m["cell"] = got
                measured.append(m)
                fills = ""
                target = states.get(got)
                if target and not target.filled and m["duration_sec"] >= rules.MIN_DURATION_SEC:
                    if (not bd) or target.attempts >= BOUNDARY_ACCEPT_AFTER:
                        target.filled = True
                        target.filled_by = str(f)
                        fills = got
                append_log({
                    "round": round_no, "target_cell": st.cell, "task_id": res["task_id"], "track_idx": idx,
                    "file": str(f.relative_to(ROOT)), "prompt_tempo": st.tempo, "prompt_R": st.R,
                    "prompt_B": st.B, "prompt_D": st.D, "theme": res["theme"], "title": res["title"],
                    "duration_sec": m["duration_sec"], "bpm": m["bpm"], "pulse": m["pulse"],
                    "centroid_hz": m["centroid_hz"], "dr_db": m["dr_db"], "mean_rms_db": m["mean_rms_db"],
                    "measured_cell": got, "hit_target": got == st.cell, "fills_cell": fills,
                    "boundary": bd, "margin_score": round(score, 2),
                })
                print(f"  {st.cell} <- {f.name}: 实测 {got} (bpm {m['bpm']}, 脉冲 {m['pulse']}, 质心 {m['centroid_hz']}, 动态 {m['dr_db']})"
                      f"{'  ✓填上 ' + fills if fills else ''}")
            if not st.filled and measured:
                best = max(measured, key=lambda mm: matched_dims(st.cell, mm))
                adjust(st, best)
        save_state(states)

    left_cells = [c for c, s in states.items() if not s.filled]
    print(f"\n完成。仍未填上的格子：{left_cells}")
    print(f"剩余额度：{credits(api_key)}")


if __name__ == "__main__":
    main()
