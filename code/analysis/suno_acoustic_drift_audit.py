"""Suno 生成音乐（54 条件 × 2 轨 = 108 首）声学特征提取与偏移审计脚本。

输出文件（保存在 results/suno_acoustic_audit/）：
1. all_108_tracks_acoustic_features.csv  —— 每首歌的实测 BPM、动态范围、频谱质心、节奏规则度与响度
2. condition_54_pair_drift.csv           —— 同 prompt 双轨（_1 vs _2）随机漂移明细
3. suno_drift_summary.json               —— 目标一致性、跨参数耦合（串扰）、同 prompt 随机漂移汇总指标
4. suno_drift_overview.png               —— 声学实测分布与 4×5 跨参数耦合热图
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import librosa
import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
STAGE2_DIR = ROOT / "data" / "stage2"
AB_MUSIC_DIR = ROOT / "data" / "archives" / "eeg_lab_AB_complete" / "eeg_lab" / "music"
EXP2_VALID_CSV = (
    ROOT
    / "results"
    / "results_pack_20261116_162815"
    / "results"
    / "exp2_analysis"
    / "exp2_all_conditions_recomputed.csv"
)
OUT_DIR = ROOT / "results" / "suno_acoustic_audit"

SAMPLE_RATE = 22050
ACTIVE_DB_THRESHOLD = -50.0  # 排除淡入淡出近静音段，防止动态范围虚高
BPM_MIN = 45.0
BPM_MAX = 110.0

# 经声学偏移审计筛选出的 L9 正交代表库（R/B/D 严格正交、T 为 5:4 平衡、9 首实测 BPM 误差均 <= 4 BPM、且 B 与 D 组均值单调）
L9_CONDITIONS = {
    "T2R1B1D2",
    "T1R1B2D3",
    "T1R1B3D1",
    "T2R2B1D3",
    "T2R2B2D1",
    "T1R2B3D2",
    "T1R3B1D1",
    "T1R3B2D2",
    "T2R3B3D3",
}


@dataclass(frozen=True)
class TrackAcousticMetrics:
    cond: str
    track_slot: str
    filename: str
    rel_path: str
    T_level: int
    R_level: int
    B_level: int
    D_level: int
    target_bpm: int
    duration_sec: float
    active_ratio: float
    bpm_raw_default: float
    bpm_folded_45_110: float
    bpm_tempogram_45_110: float
    bpm_error_signed: float
    bpm_error_abs: float
    mean_rms_db: float
    dynamic_range_p95_p10_db: float
    dynamic_range_p95_p05_db: float
    rms_db_std: float
    crest_factor_db: float
    spectral_centroid_mean_hz: float
    spectral_centroid_median_hz: float
    spectral_centroid_std_hz: float
    spectral_rolloff85_mean_hz: float
    rhythm_pulse_clarity: float
    beat_ioi_cv: float
    onset_rate_hz: float
    md5: str
    in_ab_pack: bool
    is_valid_exp2: bool
    in_L9_library: bool


def parse_condition_code(cond: str) -> tuple[int, int, int, int]:
    m = re.match(r"^T(\d)R(\d)B(\d)D(\d)$", cond)
    if not m:
        raise ValueError(f"无法解析条件码: {cond}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))


def parse_track_slot(filename: str) -> str:
    m = re.search(r"[_-]([12])(?:_[0-9a-f-]{8,})?\.mp3$", filename, re.IGNORECASE)
    if m:
        return f"track_{m.group(1)}"
    return "track_unknown"


def fold_bpm_into_range(bpm: float, lo: float = BPM_MIN, hi: float = BPM_MAX) -> float:
    if not np.isfinite(bpm) or bpm <= 0:
        return float("nan")
    val = float(bpm)
    while val > hi:
        val /= 2.0
    while val < lo:
        val *= 2.0
    return val


def estimate_tempogram_bpm(
    onset_env: np.ndarray, sr: int, hop_length: int = 512, lo: float = BPM_MIN, hi: float = BPM_MAX
) -> tuple[float, float]:
    # 用纯 NumPy 计算起始包络的归一化自相关（避免 numba gufunc 在 macOS 上的段错误）
    env = onset_env.astype(np.float64) - np.mean(onset_env)
    n_env = len(env)
    if n_env < 32:
        return float("nan"), float("nan")
    n_fft = 1 << (2 * n_env - 1).bit_length()
    spec = np.fft.rfft(env, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:n_env]
    if ac[0] <= 1e-12:
        return float("nan"), float("nan")
    ac_norm = ac / ac[0]

    # 仅考虑有统计意义的滞后（最多 10 秒，最少 0.25 秒）
    fps = sr / float(hop_length)
    lags = np.arange(1, min(n_env // 2, int(round(10.0 * fps))))
    bpms = 60.0 * fps / lags
    vals = ac_norm[lags]

    mask_target = (bpms >= lo) & (bpms <= hi)
    if np.any(mask_target):
        sub_vals = vals[mask_target]
        sub_bpms = bpms[mask_target]
        best_bpm = float(sub_bpms[int(np.argmax(sub_vals))])
    else:
        best_bpm = float("nan")

    # 脉冲清晰度：45~180 BPM 区间内的最大归一化自相关峰值（0~1）
    mask_pulse = (bpms >= 45.0) & (bpms <= 180.0)
    pulse_clarity = float(np.max(vals[mask_pulse])) if np.any(mask_pulse) else float("nan")
    return best_bpm, pulse_clarity


def extract_single_track(
    mp3_path_str: str,
    cond: str,
    ab_hashes: set[str],
    valid_conds: set[str],
) -> dict[str, Any]:
    """提取单首 mp3 的声学指标。"""
    mp3_path = Path(mp3_path_str)
    t_lvl, r_lvl, b_lvl, d_lvl = parse_condition_code(cond)
    target_bpm = 60 if t_lvl == 1 else 80

    raw_bytes = mp3_path.read_bytes()
    file_md5 = hashlib.md5(raw_bytes).hexdigest()

    y, sr = librosa.load(str(mp3_path), sr=SAMPLE_RATE, mono=True)
    duration_sec = float(len(y) / sr)

    hop_length = 512
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_length)[0]
    rms_db = librosa.amplitude_to_db(rms + 1e-10, ref=1.0)

    active_mask = rms_db > ACTIVE_DB_THRESHOLD
    if int(np.sum(active_mask)) < 10:
        active_mask = np.ones_like(rms_db, dtype=bool)
    active_ratio = float(np.mean(active_mask))
    active_rms_db = rms_db[active_mask]

    mean_rms_db = float(np.mean(active_rms_db))
    dr_p95_p10 = float(np.percentile(active_rms_db, 95) - np.percentile(active_rms_db, 10))
    dr_p95_p05 = float(np.percentile(active_rms_db, 95) - np.percentile(active_rms_db, 5))
    rms_db_std = float(np.std(active_rms_db))

    peak_amp = float(np.max(np.abs(y))) if len(y) > 0 else 1e-10
    overall_rms = float(np.sqrt(np.mean(y**2))) if len(y) > 0 else 1e-10
    crest_factor_db = float(20.0 * np.log10(max(peak_amp, 1e-10) / max(overall_rms, 1e-10)))

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=hop_length, roll_percent=0.85)[0]
    active_cent = centroid[active_mask]
    active_roll = rolloff[active_mask]

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    tempo_raw_arr = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=hop_length)
    bpm_raw = float(tempo_raw_arr[0]) if len(tempo_raw_arr) > 0 else float("nan")
    bpm_folded = fold_bpm_into_range(bpm_raw)
    bpm_tg, pulse_clarity = estimate_tempogram_bpm(onset_env, sr=sr, hop_length=hop_length)

    # 起始事件密度与相邻起始间隔变异系数（CV，替代易触发 numba 崩溃的 beat_track）
    onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=hop_length)
    onset_rate_hz = float(len(onset_frames) / max(duration_sec, 1e-6))
    if len(onset_frames) >= 4:
        onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop_length)
        ioi = np.diff(onset_times)
        beat_ioi_cv = float(np.std(ioi) / max(np.mean(ioi), 1e-9))
    else:
        beat_ioi_cv = float("nan")

    metrics = TrackAcousticMetrics(
        cond=cond,
        track_slot=parse_track_slot(mp3_path.name),
        filename=mp3_path.name,
        rel_path=str(mp3_path.relative_to(ROOT)),
        T_level=t_lvl,
        R_level=r_lvl,
        B_level=b_lvl,
        D_level=d_lvl,
        target_bpm=target_bpm,
        duration_sec=round(duration_sec, 2),
        active_ratio=round(active_ratio, 4),
        bpm_raw_default=round(bpm_raw, 2),
        bpm_folded_45_110=round(bpm_folded, 2),
        bpm_tempogram_45_110=round(bpm_tg, 2),
        bpm_error_signed=round(bpm_tg - target_bpm, 2),
        bpm_error_abs=round(abs(bpm_tg - target_bpm), 2),
        mean_rms_db=round(mean_rms_db, 2),
        dynamic_range_p95_p10_db=round(dr_p95_p10, 2),
        dynamic_range_p95_p05_db=round(dr_p95_p05, 2),
        rms_db_std=round(rms_db_std, 2),
        crest_factor_db=round(crest_factor_db, 2),
        spectral_centroid_mean_hz=round(float(np.mean(active_cent)), 1),
        spectral_centroid_median_hz=round(float(np.median(active_cent)), 1),
        spectral_centroid_std_hz=round(float(np.std(active_cent)), 1),
        spectral_rolloff85_mean_hz=round(float(np.mean(active_roll)), 1),
        rhythm_pulse_clarity=round(pulse_clarity, 4),
        beat_ioi_cv=round(beat_ioi_cv, 4) if np.isfinite(beat_ioi_cv) else float("nan"),
        onset_rate_hz=round(onset_rate_hz, 3),
        md5=file_md5,
        in_ab_pack=file_md5 in ab_hashes,
        is_valid_exp2=cond in valid_conds,
        in_L9_library=cond in L9_CONDITIONS,
    )
    return asdict(metrics)


def eta_squared_oneway(df: pd.DataFrame, factor_col: str, value_col: str) -> float:
    sub = df[[factor_col, value_col]].dropna()
    if len(sub) < 3:
        return float("nan")
    grand_mean = sub[value_col].mean()
    ss_total = float(((sub[value_col] - grand_mean) ** 2).sum())
    if ss_total <= 1e-12:
        return 0.0
    ss_between = 0.0
    for _, grp in sub.groupby(factor_col):
        ss_between += len(grp) * (grp[value_col].mean() - grand_mean) ** 2
    return float(ss_between / ss_total)


def plot_overview(df: pd.DataFrame, eta_df: pd.DataFrame, out_path: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))

    # 1. T -> BPM (tempogram)
    ax = axes[0, 0]
    t_groups = [df[df["T_level"] == k]["bpm_tempogram_45_110"].dropna() for k in [1, 2]]
    ax.boxplot(t_groups, tick_labels=["T1 (60 BPM)", "T2 (80 BPM)"], showmeans=True)
    ax.axhline(60, color="#1f77b4", linestyle="--", alpha=0.5, label="目标 60")
    ax.axhline(80, color="#ff7f0e", linestyle="--", alpha=0.5, label="目标 80")
    ax.set_ylabel("实测 BPM (45–110 区间)")
    ax.set_title("速度目标 T vs 实测 BPM")
    ax.legend(fontsize=8)

    # 2. B -> Spectral Centroid
    ax = axes[0, 1]
    b_groups = [df[df["B_level"] == k]["spectral_centroid_mean_hz"].dropna() for k in [1, 2, 3]]
    ax.boxplot(b_groups, tick_labels=["B1 (暗20)", "B2 (中50)", "B3 (亮80)"], showmeans=True)
    ax.set_ylabel("频谱质心均值 (Hz)")
    ax.set_title("明亮度目标 B vs 实测频谱质心")

    # 3. D -> Dynamic Range
    ax = axes[0, 2]
    d_groups = [df[df["D_level"] == k]["dynamic_range_p95_p10_db"].dropna() for k in [1, 2, 3]]
    ax.boxplot(d_groups, tick_labels=["D1 (低20)", "D2 (中50)", "D3 (高80)"], showmeans=True)
    ax.set_ylabel("动态范围 P95–P10 (dB)")
    ax.set_title("动态目标 D vs 实测动态范围")

    # 4. R -> Rhythm Pulse Clarity
    ax = axes[1, 0]
    r_groups = [df[df["R_level"] == k]["rhythm_pulse_clarity"].dropna() for k in [1, 2, 3]]
    ax.boxplot(r_groups, tick_labels=["R1 (低20)", "R2 (中50)", "R3 (高80)"], showmeans=True)
    ax.set_ylabel("脉冲清晰度 (0–1)")
    ax.set_title("节奏规律目标 R vs 脉冲清晰度")

    # 5. Baseline Mean Loudness across all 108 tracks
    ax = axes[1, 1]
    ax.hist(df["mean_rms_db"].dropna(), bins=18, color="#4C78A8", edgecolor="white")
    ax.set_xlabel("平均 RMS 响度 (dBFS)")
    ax.set_ylabel("曲目数")
    ax.set_title(
        f"响度分布 (均值 {df['mean_rms_db'].mean():.1f} dB, 跨度 {df['mean_rms_db'].max()-df['mean_rms_db'].min():.1f} dB)"
    )

    # 6. Cross-parameter coupling heatmap (eta^2)
    ax = axes[1, 2]
    im = ax.imshow(eta_df.to_numpy(dtype=float), cmap="YlOrRd", vmin=0.0, vmax=0.5)
    ax.set_xticks(range(len(eta_df.columns)))
    ax.set_xticklabels(eta_df.columns, rotation=25, ha="right", fontsize=9)
    ax.set_yticks(range(len(eta_df.index)))
    ax.set_yticklabels(eta_df.index, fontsize=10)
    for i in range(eta_df.shape[0]):
        for j in range(eta_df.shape[1]):
            val = eta_df.iloc[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color="white" if val > 0.25 else "black",
                fontsize=9,
            )
    ax.set_title(r"Prompt 因子 × 实测声学特征 解释方差 ($\eta^2$)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Suno 54 条件（108 首音频）声学实测与偏移审计总览", fontsize=14, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ab_hashes: set[str] = set()
    if AB_MUSIC_DIR.exists():
        for f in AB_MUSIC_DIR.glob("*.mp3"):
            ab_hashes.add(hashlib.md5(f.read_bytes()).hexdigest())

    valid_conds: set[str] = set()
    if EXP2_VALID_CSV.exists():
        valid_conds = set(pd.read_csv(EXP2_VALID_CSV)["cond"].tolist())

    tasks: list[tuple[str, str]] = []
    for cdir in sorted(STAGE2_DIR.iterdir()):
        if not cdir.is_dir() or not cdir.name.startswith("T"):
            continue
        adir = cdir / "a"
        if not adir.exists():
            continue
        for mp3 in sorted(adir.glob("*.mp3")):
            tasks.append((str(mp3), cdir.name))

    print(f"准备分析 {len(tasks)} 个 mp3 文件（单进程稳定模式）...")
    records: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for done, (mp3_s, cond) in enumerate(tasks, start=1):
        try:
            records.append(extract_single_track(mp3_s, cond, ab_hashes, valid_conds))
        except Exception as exc:
            errors.append({"cond": cond, "file": mp3_s, "error": str(exc)})
        if done % 15 == 0 or done == len(tasks):
            print(f"  已完成 {done}/{len(tasks)} ({time.time() - t_start:.1f}s)")

    if errors:
        print("提取出错文件:", errors)

    df = pd.DataFrame(records).sort_values(["cond", "track_slot", "filename"]).reset_index(drop=True)
    csv_all = OUT_DIR / "all_108_tracks_acoustic_features.csv"
    df.to_csv(csv_all, index=False, encoding="utf-8-sig")

    # 同 prompt 双轨随机漂移统计（_1 vs _2）
    pair_rows: list[dict[str, Any]] = []
    for cond, grp in df.groupby("cond"):
        if len(grp) < 2:
            continue
        g = grp.sort_values("track_slot").reset_index(drop=True)
        r1, r2 = g.iloc[0], g.iloc[1]
        pair_rows.append(
            {
                "cond": cond,
                "T_level": int(r1["T_level"]),
                "R_level": int(r1["R_level"]),
                "B_level": int(r1["B_level"]),
                "D_level": int(r1["D_level"]),
                "bpm_tg_1": float(r1["bpm_tempogram_45_110"]),
                "bpm_tg_2": float(r2["bpm_tempogram_45_110"]),
                "diff_bpm_tg": round(abs(float(r1["bpm_tempogram_45_110"]) - float(r2["bpm_tempogram_45_110"])), 2),
                "diff_bpm_folded": round(abs(float(r1["bpm_folded_45_110"]) - float(r2["bpm_folded_45_110"])), 2),
                "cent_1_hz": float(r1["spectral_centroid_mean_hz"]),
                "cent_2_hz": float(r2["spectral_centroid_mean_hz"]),
                "diff_centroid_hz": round(
                    abs(float(r1["spectral_centroid_mean_hz"]) - float(r2["spectral_centroid_mean_hz"])), 1
                ),
                "dr_1_db": float(r1["dynamic_range_p95_p10_db"]),
                "dr_2_db": float(r2["dynamic_range_p95_p10_db"]),
                "diff_dr_db": round(
                    abs(float(r1["dynamic_range_p95_p10_db"]) - float(r2["dynamic_range_p95_p10_db"])), 2
                ),
                "diff_rms_db": round(abs(float(r1["mean_rms_db"]) - float(r2["mean_rms_db"])), 2),
                "diff_pulse_clarity": round(
                    abs(float(r1["rhythm_pulse_clarity"]) - float(r2["rhythm_pulse_clarity"])), 4
                ),
            }
        )
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(OUT_DIR / "condition_54_pair_drift.csv", index=False, encoding="utf-8-sig")

    # 计算 4×5 跨参数耦合矩阵 (eta^2 与 Spearman rho)
    factors = [("T_level", "T (速度)"), ("R_level", "R (规律)"), ("B_level", "B (明亮)"), ("D_level", "D (动态)")]
    features = [
        ("bpm_tempogram_45_110", "BPM(tg)"),
        ("rhythm_pulse_clarity", "脉冲清晰度"),
        ("spectral_centroid_mean_hz", "频谱质心"),
        ("dynamic_range_p95_p10_db", "动态范围"),
        ("mean_rms_db", "平均响度"),
    ]
    eta_mat = pd.DataFrame(index=[f[1] for f in factors], columns=[m[1] for m in features], dtype=float)
    rho_mat = pd.DataFrame(index=[f[1] for f in factors], columns=[m[1] for m in features], dtype=float)
    for fcol, flbl in factors:
        for mcol, mlbl in features:
            eta_mat.loc[flbl, mlbl] = round(eta_squared_oneway(df, fcol, mcol), 4)
            sub = df[[fcol, mcol]].dropna()
            rho, _ = stats.spearmanr(sub[fcol], sub[mcol])
            rho_mat.loc[flbl, mlbl] = round(float(rho), 4)

    plot_overview(df, eta_mat, OUT_DIR / "suno_drift_overview.png")

    # 汇总关键统计量
    def group_stats(col_f: str, col_v: str) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for lvl, grp in df.groupby(col_f):
            s = grp[col_v].dropna()
            out[str(lvl)] = {
                "n": int(len(s)),
                "mean": round(float(s.mean()), 2),
                "median": round(float(s.median()), 2),
                "std": round(float(s.std()), 2),
                "min": round(float(s.min()), 2),
                "max": round(float(s.max()), 2),
            }
        return out

    # BPM 命中率：在目标 BPM ±5 / ±10 范围内比例
    bpm_within_5 = float((df["bpm_error_abs"] <= 5.0).mean())
    bpm_within_10 = float((df["bpm_error_abs"] <= 10.0).mean())
    t1_bpm = df[df["T_level"] == 1]["bpm_tempogram_45_110"]
    t2_bpm = df[df["T_level"] == 2]["bpm_tempogram_45_110"]
    bpm_t1_within_10 = float((df[df["T_level"] == 1]["bpm_error_abs"] <= 10.0).mean())
    bpm_t2_within_10 = float((df[df["T_level"] == 2]["bpm_error_abs"] <= 10.0).mean())
    # 也看 folded BPM 命中率
    folded_err = (df["bpm_folded_45_110"] - df["target_bpm"]).abs()

    l9_sub = df[df["in_L9_library"]].sort_values(["cond", "track_slot"])[
        [
            "cond",
            "track_slot",
            "filename",
            "in_ab_pack",
            "target_bpm",
            "bpm_tempogram_45_110",
            "bpm_folded_45_110",
            "dynamic_range_p95_p10_db",
            "spectral_centroid_mean_hz",
            "rhythm_pulse_clarity",
            "mean_rms_db",
        ]
    ]

    summary = {
        "n_tracks": int(len(df)),
        "n_conditions": int(df["cond"].nunique()),
        "errors": errors,
        "elapsed_sec": round(time.time() - t_start, 2),
        "bpm_audit": {
            "by_T_tempogram": group_stats("T_level", "bpm_tempogram_45_110"),
            "by_T_folded": group_stats("T_level", "bpm_folded_45_110"),
            "by_T_raw": group_stats("T_level", "bpm_raw_default"),
            "tempogram_mae_bpm": round(float(df["bpm_error_abs"].mean()), 2),
            "tempogram_median_ae_bpm": round(float(df["bpm_error_abs"].median()), 2),
            "tempogram_within_5bpm_rate": round(bpm_within_5, 4),
            "tempogram_within_10bpm_rate": round(bpm_within_10, 4),
            "t1_within_10bpm_rate": round(bpm_t1_within_10, 4),
            "t2_within_10bpm_rate": round(bpm_t2_within_10, 4),
            "folded_mae_bpm": round(float(folded_err.mean()), 2),
            "folded_within_10bpm_rate": round(float((folded_err <= 10.0).mean()), 4),
            "t2_minus_t1_mean_tg_bpm": round(float(t2_bpm.mean() - t1_bpm.mean()), 2),
        },
        "brightness_audit": {
            "by_B_centroid_hz": group_stats("B_level", "spectral_centroid_mean_hz"),
            "by_B_rolloff85_hz": group_stats("B_level", "spectral_rolloff85_mean_hz"),
        },
        "dynamics_audit": {
            "by_D_dr_p95_p10_db": group_stats("D_level", "dynamic_range_p95_p10_db"),
            "by_D_rms_std_db": group_stats("D_level", "rms_db_std"),
            "by_D_crest_db": group_stats("D_level", "crest_factor_db"),
        },
        "rhythm_audit": {
            "by_R_pulse_clarity": group_stats("R_level", "rhythm_pulse_clarity"),
            "by_R_onset_rate_hz": group_stats("R_level", "onset_rate_hz"),
            "by_R_beat_ioi_cv": group_stats("R_level", "beat_ioi_cv"),
        },
        "loudness_audit": {
            "mean_rms_db": round(float(df["mean_rms_db"].mean()), 2),
            "std_rms_db": round(float(df["mean_rms_db"].std()), 2),
            "min_rms_db": round(float(df["mean_rms_db"].min()), 2),
            "max_rms_db": round(float(df["mean_rms_db"].max()), 2),
            "span_rms_db": round(float(df["mean_rms_db"].max() - df["mean_rms_db"].min()), 2),
        },
        "within_prompt_stochastic_drift": {
            "n_pairs": int(len(pair_df)),
            "diff_bpm_tg_mean": round(float(pair_df["diff_bpm_tg"].mean()), 2),
            "diff_bpm_tg_median": round(float(pair_df["diff_bpm_tg"].median()), 2),
            "diff_bpm_tg_max": round(float(pair_df["diff_bpm_tg"].max()), 2),
            "diff_centroid_hz_mean": round(float(pair_df["diff_centroid_hz"].mean()), 1),
            "diff_centroid_hz_median": round(float(pair_df["diff_centroid_hz"].median()), 1),
            "diff_centroid_hz_max": round(float(pair_df["diff_centroid_hz"].max()), 1),
            "diff_dr_db_mean": round(float(pair_df["diff_dr_db"].mean()), 2),
            "diff_dr_db_median": round(float(pair_df["diff_dr_db"].median()), 2),
            "diff_dr_db_max": round(float(pair_df["diff_dr_db"].max()), 2),
            "diff_rms_db_mean": round(float(pair_df["diff_rms_db"].mean()), 2),
            "diff_rms_db_max": round(float(pair_df["diff_rms_db"].max()), 2),
            "diff_pulse_clarity_mean": round(float(pair_df["diff_pulse_clarity"].mean()), 4),
        },
        "cross_factor_eta_squared": eta_mat.to_dict(),
        "cross_factor_spearman_rho": rho_mat.to_dict(),
        "l9_tracks": l9_sub.to_dict(orient="records"),
    }

    (OUT_DIR / "suno_drift_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"全部完成！用时 {time.time() - t_start:.1f}s，输出目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
