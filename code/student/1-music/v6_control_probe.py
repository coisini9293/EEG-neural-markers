"""Suno V6 系列模型控制力小试：挑 3 个 V5_5 一直生成不出来的格子，各模型各生成 1 个任务（出 2 首）。

目的：只看「同一条提示词，V6 / V6_WILD / V6_MINI 能不能比 V5_5 更接近目标档次」。
不改变正式实验的后端（仍是 V5_5），也不进入正式曲库。

做法（尽量只让「模型」一个因素变化）：
1. 每个格子只让 Qwen 想一次主题，三个模型共用同一个主题和同一条提示词。
2. 提示词用 fill_empty_cells.py 的第 1 轮写法（不做逐轮微调），便于与 V5_5 第 1 轮对比。
3. 下载后用 exp2_param_rules.measure_mp3 实测，按固定切点判档。
4. 与 V5_5 的历史尝试（generation_log.csv）逐维度对比命中率。

运行（需联网，会消耗 Suno 额度；默认 3 格 × 3 模型 = 9 个任务 = 18 首）：
    conda run --no-capture-output -n exp2music python code/student/1-music/v6_control_probe.py
只看提示词和额度、不生成：
    conda run --no-capture-output -n exp2music python code/student/1-music/v6_control_probe.py --dry-run

注意：这里测的是未做响度归一化的原始文件。正式分档以归一化后复测为准，
但归一化只改增益，D 值平均变化约 0.08 dB，不影响这次「控制力」的判断。
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "code" / "analysis"))

import exp2_param_rules as rules  # noqa: E402
import fill_empty_cells as fec  # noqa: E402  复用提示词写法
import generate_music as gm  # noqa: E402

# 选格理由：V5_5 下这三格各试了 16–18 首、整格命中 0；
# 它们覆盖 T1/T2、D2/D3、R2/R3、B1/B2/B3，且 D 维命中率在 V5_5 下接近 0。
DEFAULT_CELLS = ["T1R2B3D2", "T2R3B2D3", "T1R3B1D3"]
DEFAULT_MODELS = ["V6", "V6_WILD", "V6_MINI"]

OUT_DIR = ROOT / "data" / "exp2_v2_music" / "v6_probe"
RAW_DIR = OUT_DIR / "raw"
LOG_CSV = OUT_DIR / "v6_probe_log.csv"
SUMMARY_MD = OUT_DIR / "summary.md"
V55_LOG = ROOT / "data" / "exp2_v2_music" / "generation_log.csv"

DURATION = 60
MIN_CREDITS = 60  # 剩余额度低于此值不再提交
CALLBACK_URL = "https://example.com/suno-callback"  # 只靠轮询取结果，回调地址仅占位
DIMS = ("T", "R", "B", "D")

LOG_FIELDS = [
    "model", "target_cell", "task_id", "track_idx", "file", "theme", "prompt",
    "duration_sec", "bpm", "pulse", "centroid_hz", "dr_db",
    "measured_cell", "hit_T", "hit_R", "hit_B", "hit_D", "hit_cell",
]


@dataclass(frozen=True)
class Job:
    model: str
    cell: str
    theme: str
    title: str
    prompt: str


def credits(api_key: str) -> float:
    return float(gm.request_json("GET", f"{gm.API_BASE_URL}/generate/credit", api_key).get("data", -1))


def make_themes(config: dict[str, str], cells: list[str]) -> dict[str, tuple[str, str, str]]:
    """每个格子只生成一次主题，返回 {格子: (主题, 标题, 提示词)}。"""
    out: dict[str, tuple[str, str, str]] = {}
    for cell in cells:
        st = fec.initial_state(cell)
        controls = gm.MusicControls(st.tempo, st.R, st.B, st.D)
        try:
            idea = gm.generate_theme_with_qwen(config, controls)
            theme, title = idea.theme, idea.title
        except Exception as err:  # noqa: BLE001 - 主题失败时退回固定主题，保证三个模型仍共用同一条
            print(f"[{cell}] Qwen 主题失败（{err}），改用固定主题")
            theme, title = "安静的夜晚，轻柔的纯音乐，适合放松", "夜晚放松"
        out[cell] = (theme, title, fec.build_prompt_v2(theme, st))
    return out


def submit(api_key: str, job: Job) -> str:
    """提交一个任务。与 gm.generate 的请求体一致，只是模型可变。"""
    payload: dict[str, Any] = {
        "customMode": True,
        "instrumental": True,
        "model": job.model,
        "callBackUrl": CALLBACK_URL,
        "style": job.prompt,
        "title": job.title,
        "duration": DURATION,
    }
    res = gm.request_json("POST", f"{gm.API_BASE_URL}/generate", api_key, payload)
    if res.get("code") != 200:
        raise RuntimeError(f"Suno 请求失败：{res.get('msg', res)}")
    return str(res["data"]["taskId"])


def run_job(api_key: str, job: Job) -> list[dict[str, Any]]:
    """提交 → 等待 → 下载 → 实测。返回每首的记录。"""
    task_id = submit(api_key, job)
    tracks = gm.wait_for_tracks(api_key, task_id)
    rows: list[dict[str, Any]] = []
    for idx, track in enumerate(tracks, start=1):
        if not gm.track_audio_urls(track):
            continue
        path = RAW_DIR / f"{job.cell}_{job.model}_{task_id}_{idx}.mp3"
        gm.download_track(track, path)
        m = rules.measure_mp3(path)
        got = rules.classify_measured(m)
        hits = {d: job.cell[1 + 2 * i] == got[1 + 2 * i] for i, d in enumerate(DIMS)}
        rows.append({
            "model": job.model, "target_cell": job.cell, "task_id": task_id, "track_idx": idx,
            "file": str(path.relative_to(ROOT)), "theme": job.theme, "prompt": job.prompt,
            "duration_sec": m["duration_sec"], "bpm": m["bpm"], "pulse": m["pulse"],
            "centroid_hz": m["centroid_hz"], "dr_db": m["dr_db"], "measured_cell": got,
            **{f"hit_{d}": hits[d] for d in DIMS}, "hit_cell": got == job.cell,
        })
    return rows


def append_rows(rows: list[dict[str, Any]]) -> None:
    new = not LOG_CSV.exists()
    with LOG_CSV.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerows({k: r.get(k, "") for k in LOG_FIELDS} for r in rows)


def v55_baseline(cells: list[str]) -> dict[str, dict[str, Any]]:
    """V5_5 历史尝试（含逐轮微调后的提示词）在各格上的逐维度命中率。"""
    out: dict[str, dict[str, Any]] = {}
    if not V55_LOG.exists():
        return out
    with V55_LOG.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for cell in cells:
        sub = [r for r in rows if r["target_cell"] == cell]
        if not sub:
            continue
        rate = {
            d: sum(cell[1 + 2 * i] == r["measured_cell"][1 + 2 * i] for r in sub) / len(sub)
            for i, d in enumerate(DIMS)
        }
        out[cell] = {"n": len(sub), "rate": rate, "cell_hits": sum(r["hit_target"] == "True" for r in sub)}
    return out


def write_summary(rows: list[dict[str, Any]], cells: list[str], models: list[str]) -> str:
    base = v55_baseline(cells)
    lines = [
        "# V6 系列模型控制力小试",
        "",
        "同一格子的三个模型共用同一主题与同一条提示词；每个任务出 2 首。只有 2 首，**只能看方向，不能做统计推断**。",
        "",
        "## 逐维度命中（每格每模型 2 首，数字为命中首数）",
        "",
        "| 目标格 | 模型 | 实测落入的格子 | T | R | B | D | 整格命中 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cell in cells:
        b = base.get(cell)
        if b:
            r = b["rate"]
            lines.append(
                f"| {cell} | V5_5 历史（{b['n']} 首） | — | {r['T']:.0%} | {r['R']:.0%} | {r['B']:.0%} | {r['D']:.0%} | {b['cell_hits']}/{b['n']} |"
            )
        for model in models:
            sub = [r for r in rows if r["target_cell"] == cell and r["model"] == model]
            if not sub:
                lines.append(f"| {cell} | {model} | （无结果） | | | | | |")
                continue
            got = " / ".join(r["measured_cell"] for r in sub)
            cnt = {d: sum(bool(r[f"hit_{d}"]) for r in sub) for d in DIMS}
            lines.append(
                f"| {cell} | {model} | {got} | {cnt['T']}/{len(sub)} | {cnt['R']}/{len(sub)} | "
                f"{cnt['B']}/{len(sub)} | {cnt['D']}/{len(sub)} | {sum(bool(r['hit_cell']) for r in sub)}/{len(sub)} |"
            )
    lines += ["", "## 按模型合计（3 格 × 2 首 = 6 首；V5_5 为这 3 格的历史尝试合计）", "",
              "| 模型 | 样本首数 | T 命中 | R 命中 | B 命中 | D 命中 | 整格命中 |", "|---|---|---|---|---|---|---|"]
    bn = sum(base[c]["n"] for c in cells if c in base)
    if bn:
        rate = {d: sum(base[c]["rate"][d] * base[c]["n"] for c in cells if c in base) / bn for d in DIMS}
        lines.append(
            f"| V5_5 历史 | {bn} | {rate['T']:.0%} | {rate['R']:.0%} | {rate['B']:.0%} | {rate['D']:.0%} | "
            f"{sum(base[c]['cell_hits'] for c in cells if c in base)}/{bn} |"
        )
    for model in models:
        sub = [r for r in rows if r["model"] == model]
        if sub:
            n = len(sub)
            c = {d: sum(bool(r[f"hit_{d}"]) for r in sub) for d in DIMS}
            lines.append(
                f"| {model} | {n} | {c['T']/n:.0%} | {c['R']/n:.0%} | {c['B']/n:.0%} | {c['D']/n:.0%} | "
                f"{sum(bool(r['hit_cell']) for r in sub)}/{n} |"
            )
    lines += ["", "## 实测值", "", "| 目标格 | 模型 | 序号 | BPM | 脉冲清晰度 | 频谱质心 Hz | 动态范围 dB | 时长 s |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['target_cell']} | {r['model']} | {r['track_idx']} | {r['bpm']} | {r['pulse']} | "
            f"{r['centroid_hz']} | {r['dr_db']} | {r['duration_sec']} |"
        )
    text = "\n".join(lines) + "\n"
    SUMMARY_MD.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells", nargs="+", default=DEFAULT_CELLS)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="只打印提示词和剩余额度，不提交任务")
    ap.add_argument("--summarize-only", action="store_true", help="不联网，只用已有明细重写汇总")
    args = ap.parse_args()

    bad = [c for c in args.cells if c not in rules.ALL_CELLS]
    if bad:
        raise SystemExit(f"无效格子：{bad}")

    if args.summarize_only:
        with LOG_CSV.open(encoding="utf-8-sig") as f:
            saved = list(csv.DictReader(f))
        for r in saved:  # CSV 里是文本，还原成数值和布尔
            r["track_idx"] = int(r["track_idx"])
            for k in ("hit_T", "hit_R", "hit_B", "hit_D", "hit_cell"):
                r[k] = r[k] == "True"
        saved.sort(key=lambda r: (args.cells.index(r["target_cell"]), args.models.index(r["model"]), r["track_idx"]))
        print(write_summary(saved, args.cells, args.models))
        return

    config = gm.get_config()
    api_key = config.get("SUNO_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("缺少 SUNO_API_KEY（.env）")
    gm.POLL_SECONDS = 15

    start = credits(api_key)
    print(f"剩余额度：{start}；计划任务 {len(args.cells) * len(args.models)} 个，每个出 2 首")
    themes = make_themes(config, args.cells)
    for cell, (theme, _title, prompt) in themes.items():
        print(f"\n[{cell}] 主题：{theme}\n  提示词：{prompt}")
    if args.dry_run:
        return

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [Job(m, c, *themes[c][:2], themes[c][2]) for c in args.cells for m in args.models]
    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {}
        for job in jobs:
            if credits(api_key) < MIN_CREDITS:
                print("额度不足，停止提交。")
                break
            futs[pool.submit(run_job, api_key, job)] = job
        for fut in as_completed(futs):
            job = futs[fut]
            try:
                rows = fut.result()
            except Exception as err:  # noqa: BLE001 - 单个任务失败不应中断其余任务
                print(f"[{job.cell} / {job.model}] 失败：{err}")
                continue
            append_rows(rows)
            all_rows.extend(rows)
            for r in rows:
                print(f"[{job.cell} / {job.model}] 第{r['track_idx']}首 -> {r['measured_cell']} "
                      f"(BPM {r['bpm']}, 脉冲 {r['pulse']}, 质心 {r['centroid_hz']}, 动态 {r['dr_db']})")

    all_rows.sort(key=lambda r: (args.cells.index(r["target_cell"]), args.models.index(r["model"]), r["track_idx"]))
    print("\n" + write_summary(all_rows, args.cells, args.models))
    end = credits(api_key)
    print(f"剩余额度：{end}（本次消耗 {start - end}）")
    print(f"明细：{LOG_CSV}\n汇总：{SUMMARY_MD}")


if __name__ == "__main__":
    main()
