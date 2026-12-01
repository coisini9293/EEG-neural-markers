"""按固定分档规则，为 54 个格子各选一首并做响度归一化，打包成 zip。

关键口径：**分档以响度归一化之后的复测值为准**，因为受试者听到的就是归一化后的文件。
（动态范围的统计只取逐帧 RMS 大于 -50 dBFS 的有效段，改变整体增益会改变哪些帧算有效段，
所以归一化前后的 D 值并不相同，不能直接沿用归一化前的审计表。）

输入：
- 旧库 108 首（results/suno_acoustic_audit/all_108_tracks_acoustic_features.csv）
- 新补生成的曲目（data/exp2_v2_music/generation_log.csv）

步骤：
1. 把曲目池里每一首都线性归一化到 -22.5 dBFS（有效段逐帧 RMS 均值），再复测四个分档量。
2. 用固定切点（exp2_param_rules）按复测值分档。
3. 每个格子选一首：优先时长 50–120 秒，其次余量得分高，再次实测 BPM 更接近 60/80，
   再次时长更接近 60 秒；响度偏差与峰值须通过复核。
4. 写 manifest_54.csv，并把入选曲目 + 清单 + 规则文档打包。

运行：
    conda run -n exp2music python code/analysis/build_exp2_54_music.py
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp2_param_rules as rules  # noqa: E402

ROOT = HERE.parents[1]
AUDIT_CSV = ROOT / "results" / "suno_acoustic_audit" / "all_108_tracks_acoustic_features.csv"
OUT_DIR = ROOT / "data" / "exp2_v2_music"
GEN_LOG = OUT_DIR / "generation_log.csv"
POOL_NORM_DIR = OUT_DIR / "pool_normalized"
POOL_CACHE = OUT_DIR / "pool_normalized_features.csv"
NORM_DIR = OUT_DIR / "normalized"
MANIFEST = OUT_DIR / "manifest_54.csv"
RULES_DOC = ROOT / "docs" / "补充实验阶段相关" / "实验二音乐参数档次划分规则.md"
ZIP_DIR = ROOT / "data" / "archives"
ZIP_STEM = "实验二新规则音乐包_20261129"

PREF_DURATION = (50.0, 120.0)
LOUDNESS_TOL_DB = 0.10   # 归一化后与 -22.5 的允许偏差
PEAK_LIMIT_DBFS = -1.0   # 峰值不得高于此值
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/opt/ffmpeg@4/bin/ffmpeg"


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def norm_path_of(rel_path: str) -> Path:
    return POOL_NORM_DIR / (hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:16] + ".mp3")


def ffmpeg_gain(src: Path, dst: Path, gain_db: float) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(src), "-af", f"volume={gain_db:.3f}dB",
         "-map_metadata", "-1", "-c:a", "libmp3lame", "-b:a", "192k", str(dst)],
        check=True,
    )


def normalize_one(job: tuple[str, float]) -> dict:
    """线性增益归一化一首；偏差超容差则再校正一次。返回归一化后的复测值（在子进程里跑）。"""
    rel_path, pre_rms = job
    src = ROOT / rel_path
    dst = norm_path_of(rel_path)
    gain = rules.TARGET_RMS_DB - pre_rms
    ffmpeg_gain(src, dst, gain)
    m = rules.measure_mp3(dst)
    if abs(m["mean_rms_db"] - rules.TARGET_RMS_DB) > LOUDNESS_TOL_DB:
        gain += rules.TARGET_RMS_DB - m["mean_rms_db"]
        ffmpeg_gain(src, dst, gain)
        m = rules.measure_mp3(dst)
    return {"rel_path": rel_path, "gain_db": round(gain, 3), **{f"post_{k}": v for k, v in m.items()}}


def load_raw_pool() -> pd.DataFrame:
    old = pd.read_csv(AUDIT_CSV, encoding="utf-8-sig")
    parts = [pd.DataFrame({
        "source": "old_108", "rel_path": old["rel_path"], "orig_label": old["cond"],
        "pre_duration_sec": old["duration_sec"], "pre_bpm": old["bpm_tempogram_45_110"],
        "pre_pulse": old["rhythm_pulse_clarity"], "pre_centroid_hz": old["spectral_centroid_mean_hz"],
        "pre_dr_db": old["dynamic_range_p95_p10_db"], "pre_mean_rms_db": old["mean_rms_db"],
    })]
    if GEN_LOG.exists():
        gen = pd.read_csv(GEN_LOG, encoding="utf-8-sig")
        parts.append(pd.DataFrame({
            "source": "new_generated", "rel_path": gen["file"], "orig_label": gen["target_cell"],
            "pre_duration_sec": gen["duration_sec"], "pre_bpm": gen["bpm"], "pre_pulse": gen["pulse"],
            "pre_centroid_hz": gen["centroid_hz"], "pre_dr_db": gen["dr_db"], "pre_mean_rms_db": gen["mean_rms_db"],
        }))
    return pd.concat(parts, ignore_index=True)


def build_normalized_pool(workers: int = 4) -> pd.DataFrame:
    """把池里每一首归一化并复测；结果缓存，只处理新增曲目。"""
    raw = load_raw_pool()
    cache = pd.read_csv(POOL_CACHE, encoding="utf-8-sig") if POOL_CACHE.exists() else pd.DataFrame(columns=["rel_path"])
    done = {p for p in cache["rel_path"] if norm_path_of(p).exists()}
    todo = [(r.rel_path, float(r.pre_mean_rms_db)) for r in raw.itertuples() if r.rel_path not in done]
    print(f"曲目池 {len(raw)} 首，待归一化并复测 {len(todo)} 首（已缓存 {len(done)} 首）", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            new_rows = []
            for i, row in enumerate(pool.map(normalize_one, todo, chunksize=2), start=1):
                new_rows.append(row)
                if i % 20 == 0 or i == len(todo):
                    print(f"  已处理 {i}/{len(todo)}", flush=True)
        cache = pd.concat([cache[cache["rel_path"].isin(done)], pd.DataFrame(new_rows)], ignore_index=True)
        cache.to_csv(POOL_CACHE, index=False, encoding="utf-8-sig")
    pool = raw.merge(cache, on="rel_path", how="inner")
    feats = pool[["post_bpm", "post_pulse", "post_centroid_hz", "post_dr_db"]].to_numpy()
    pool["pre_cell"] = [rules.classify(*r) for r in pool[["pre_bpm", "pre_pulse", "pre_centroid_hz", "pre_dr_db"]].to_numpy()]
    pool["cell"] = [rules.classify(*r) for r in feats]
    pool["margin_score"] = [rules.margin_score(*r) for r in feats]
    pool["boundary"] = [rules.is_boundary(*r) for r in feats]
    pool["loud_ok"] = (pool["post_mean_rms_db"] - rules.TARGET_RMS_DB).abs() <= LOUDNESS_TOL_DB
    pool["peak_ok"] = pool["post_peak_dbfs"] <= PEAK_LIMIT_DBFS
    return pool


def ranked_candidates(pool: pd.DataFrame, cell: str) -> pd.DataFrame:
    sub = pool[(pool["cell"] == cell) & pool["loud_ok"] & pool["peak_ok"]].copy()
    if sub.empty:
        return sub
    target = rules.target_bpm_of(cell)
    sub["in_pref_dur"] = sub["post_duration_sec"].between(*PREF_DURATION)
    sub["bpm_gap"] = (sub["post_bpm"] - target).abs()
    sub["dur_gap"] = (sub["post_duration_sec"] - 60.0).abs()
    return sub.sort_values(["in_pref_dur", "margin_score", "bpm_gap", "dur_gap"], ascending=[False, False, True, True])


def main() -> None:
    pool = build_normalized_pool()
    occupied = set(pool["cell"])
    missing = [c for c in rules.ALL_CELLS if c not in occupied]
    shift = int((pool["cell"] != pool["pre_cell"]).sum())
    print(f"占据格子 {len(occupied)}/54；归一化前后归属发生变化的曲目 {shift}/{len(pool)} 首")
    if missing:
        print(f"警告：仍有 {len(missing)} 个格子没有曲目，将只打包已有格子：{missing}")

    if NORM_DIR.exists():
        shutil.rmtree(NORM_DIR)
    NORM_DIR.mkdir(parents=True)

    rows = []
    for cell in [c for c in rules.ALL_CELLS if c in occupied]:
        cands = ranked_candidates(pool, cell)
        if cands.empty:
            print(f"  [{cell}] 有曲目但响度/峰值复核都未过，视为缺格")
            missing.append(cell)
            continue
        c = cands.iloc[0]
        dst = NORM_DIR / f"{cell}.mp3"
        shutil.copy2(norm_path_of(c["rel_path"]), dst)
        rows.append({
            "cell": cell,
            "file": f"music/{cell}.mp3",
            "source": c["source"],
            "original_file": c["rel_path"],
            "original_label": c["orig_label"],
            "label_changed": c["orig_label"] != cell,
            "n_candidates_in_cell": int((pool["cell"] == cell).sum()),
            "pre_cell": c["pre_cell"],
            "pre_duration_sec": c["pre_duration_sec"], "pre_bpm": c["pre_bpm"], "pre_pulse": c["pre_pulse"],
            "pre_centroid_hz": c["pre_centroid_hz"], "pre_dr_db": c["pre_dr_db"], "pre_mean_rms_db": c["pre_mean_rms_db"],
            "gain_db": c["gain_db"],
            "post_duration_sec": c["post_duration_sec"], "post_bpm": c["post_bpm"], "post_pulse": c["post_pulse"],
            "post_centroid_hz": c["post_centroid_hz"], "post_dr_db": c["post_dr_db"],
            "post_mean_rms_db": c["post_mean_rms_db"], "post_overall_rms_dbfs": c["post_overall_rms_dbfs"],
            "post_peak_dbfs": c["post_peak_dbfs"],
            "margin_score": round(float(c["margin_score"]), 2), "boundary": bool(c["boundary"]),
            "original_md5": md5_of(ROOT / c["rel_path"]), "normalized_md5": md5_of(dst),
        })
        print(f"{cell}: {c['source']:<13} 增益 {c['gain_db']:+.2f} dB → 响度 {c['post_mean_rms_db']}  峰值 {c['post_peak_dbfs']}  "
              f"{'边界曲' if c['boundary'] else ''}")

    man = pd.DataFrame(rows)
    man.to_csv(MANIFEST, index=False, encoding="utf-8-sig")
    missing = sorted(set(missing), key=rules.ALL_CELLS.index)

    ZIP_DIR.mkdir(parents=True, exist_ok=True)
    for old in ZIP_DIR.glob(f"{ZIP_STEM}_*.zip"):
        old.unlink()
    zip_path = ZIP_DIR / f"{ZIP_STEM}_{len(man)}首.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for cell in man["cell"]:
            zf.write(NORM_DIR / f"{cell}.mp3", f"music/{cell}.mp3")
        zf.write(MANIFEST, "manifest_54.csv")
        if RULES_DOC.exists():
            zf.write(RULES_DOC, "分档规则.md")
        zf.writestr("README.txt", readme_text(man, missing))
    print(f"\n已写入 {MANIFEST}\n已打包 {zip_path}（{zip_path.stat().st_size / 1e6:.1f} MB）")
    print(f"来源：{man['source'].value_counts().to_dict()}；标签被改动：{int(man['label_changed'].sum())} 首；边界曲：{int(man['boundary'].sum())} 首")
    print(f"归一化后响度 {man['post_mean_rms_db'].min()} ~ {man['post_mean_rms_db'].max()} dBFS；最高峰值 {man['post_peak_dbfs'].max()} dBFS")
    print(f"缺格：{missing}")


def readme_text(man: pd.DataFrame, missing: list[str]) -> str:
    gap = (
        f"\n【未完成】54 个格子中有 {len(missing)} 个尚无符合规则的曲目：{', '.join(missing)}。\n"
        if missing else ""
    )
    return (
        f"实验二新规则音乐包（{len(man)}/54 个格子）\n"
        "====================\n"
        f"music/<组合码>.mp3  {len(man)} 首，文件名是按【归一化后实测参数】归类的组合码（如 T1R3B2D1），不是 Suno 提示词标签。\n"
        "manifest_54.csv     每首的来源、原标签、实测值（归一化前后）、增益、响度、峰值、md5。\n"
        "分档规则.md          T/R/B/D 的实测量、固定切点、选曲与归一化规则。\n\n"
        "响度：线性增益归一化，使有效段逐帧 RMS(dBFS) 均值 = -22.5，不压缩、不限幅，播放设备音量档全程固定。\n"
        "说明：Suno 的生成并不严格按提示词控制参数，因此本批音乐的组合码均以实测值为准；\n"
        f"其中 {int(man['label_changed'].sum())} 首的实测组合与原提示词标签不同。\n"
        + gap
    )


if __name__ == "__main__":
    main()
