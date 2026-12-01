"""
L9 补充实验完整分析（严格对齐项目重筛后的 5 核心神经标志 + EEG_Core4 + 多权重 + 20 种子框架）。

默认分析 S01–S09 全部完整会话（全员 open 眼态；BIBD：每首 M1–M9 各 3 次跨人观测，
每人 3 首代表曲 + 1 轮静默；共 9 人 × 4 轮 = 36 轮）。

与前期阶段（FACED 123 人 + 实验 1 + 实验 2 54 条件重算）保持 100% 统一口径：
1. 频带定义：delta(1-4), theta(4-8), alpha(8-14), beta(14-30), gamma(30-47) Hz；
2. 预处理：24-bit 字节序自动检测与无损还原 -> 单点 SPI 毛刺中值插值 ->
   50 Hz 陷波 + 1-47 Hz 零相位带通 -> 坏道/冗余通道(|r|>0.995)清洗；
3. 功率估计：2 s 无重叠窗 Welch PSD，取窗间中位数（与 03_exp2_multiweight_and_seeds.py 一致）；
4. 5 个重筛核心神经标志及实证安抚方向：
   - beta/alpha  (-1, 下降)
   - theta/alpha (-1, 下降，FACED + 实验1 实证方向)
   - alpha_rel   (+1, 上升)
   - gamma/alpha (-1, 下降)
   - gamma/beta  (-1, 下降)
   另附：alpha_db (10*log10 alpha, +1) 与 log10(各比值) 的线性对称变化量；
5. 综合分与多权重（与实验 2 同步）：
   - EEG_Core4: beta/alpha, theta/alpha, alpha_rel, gamma/alpha 改善得分(0-100)等权均值
   - W1_EEG_Core4, W2_EEG70_Subj30, W3_EEG50_Subj50, W4_EEG30_Subj70
   - 另补充对称版 EEG_Core4_LogZ（基于 4 指标方向化 log 变化率均值，不截断负值，更适合音乐 vs 静默配对比较）；
6. 多维度输出：
   - 被试内配对：音乐 3 轮均值 vs 静默（逐标志、逐时间窗 0-30s / 10-40s / 30-60s / 0-60s）
   - 20 种子时间窗子采样稳定性检验（音乐 vs 静默 + T/R/B/D 因子最优水平胜出率）
   - L9 曲目排名 & T/R/B/D 被试内居中因子主效应，并与实验 2（54 条件）对照
   - 主客观（EEG vs STAI-6）相关性检验
   - 完整 30 特征扩展验证（与 FACED + 实验1 + 实验2 一致性对照）
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data"
OUT_DIR = ROOT / "results" / "l9_full_analysis"

FS = 250.0
WIN_SAMPLES = int(FS * 2)
EPS = 1e-30
N_SEEDS = 20
CH_COLS = [f"CH{i}" for i in range(1, 17)]

BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 14.0),
    "beta": (14.0, 30.0),
    "gamma": (30.0, 47.0),
}

# FACED + 实验1 共同验证的 5 个核心神经标志及其安抚方向（-1=下降，+1=上升）
CORE_MARKERS: dict[str, int] = {
    "beta/alpha": -1,
    "theta/alpha": -1,
    "alpha_rel": +1,
    "gamma/alpha": -1,
    "gamma/beta": -1,
}

# 额外跟踪的单频段对数能量指标
EXTRA_MARKERS: dict[str, int] = {
    "alpha_db": +1,
}

ALL_MARKERS: dict[str, int] = {**CORE_MARKERS, **EXTRA_MARKERS}

WINDOWS: dict[str, tuple[float, float]] = {
    "prim_10_40": (10.0, 40.0),
    "early_0_30": (0.0, 30.0),
    "late_30_60": (30.0, 60.0),
    "full_0_60": (0.0, 60.0),
}


def trapz(y: np.ndarray, x: np.ndarray | None = None, axis: int = -1) -> np.ndarray | float:
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return fn(y, axis=axis) if x is None else fn(y, x, axis=axis)


def configure_chinese_font() -> None:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for fam in ["Arial Unicode MS", "STHeiti", "Heiti TC", "Songti SC", "PingFang HK", "PingFang SC", "Hiragino Sans GB"]:
        if fam in installed:
            plt.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False


def parse_factors(code: str) -> dict[str, str | None]:
    m = re.match(r"(T\d)(R\d)(B\d)(D\d)", code or "")
    if not m:
        return {"T": None, "R": None, "B": None, "D": None}
    return {"T": m.group(1), "R": m.group(2), "B": m.group(3), "D": m.group(4)}


def maybe_swap_int24_endian(x_int: np.ndarray) -> tuple[np.ndarray, bool]:
    probe = x_int[: min(5000, len(x_int)), :4].astype(np.int64)
    dx_orig = float(np.median(np.std(np.diff(probe, axis=0), axis=0)))
    raw24_p = probe & 0xFFFFFF
    sw_p = ((raw24_p & 0xFF) << 16) | (((raw24_p >> 8) & 0xFF) << 8) | ((raw24_p >> 16) & 0xFF)
    sw_p = np.where(sw_p >= 0x800000, sw_p - 0x1000000, sw_p).astype(np.float64)
    dx_swap = float(np.median(np.std(np.diff(sw_p, axis=0), axis=0)))
    if dx_orig > 50.0 * max(dx_swap, 1.0):
        raw24 = x_int.astype(np.int64) & 0xFFFFFF
        sw = ((raw24 & 0xFF) << 16) | (((raw24 >> 8) & 0xFF) << 8) | ((raw24 >> 16) & 0xFF)
        sw = np.where(sw >= 0x800000, sw - 0x1000000, sw).astype(np.float64)
        return sw, True
    return x_int.astype(np.float64), False


def preprocess_and_clean_channels(x_raw: np.ndarray, fs: float = FS) -> tuple[np.ndarray, list[int], dict]:
    """Despike + 50 Hz notch + 1-47 Hz bandpass + dead/clip/duplicate(|r|>0.995) QC."""
    n_samples, n_ch = x_raw.shape
    b_notch, a_notch = signal.iirnotch(50.0, 30.0, fs)
    sos_bp = signal.butter(4, [1.0, 47.0], btype="bandpass", fs=fs, output="sos")

    x_bp = np.zeros_like(x_raw, dtype=np.float64)
    candidate_chs: list[int] = []
    spike_counts: list[int] = []
    snrs_db: list[float] = []
    clip_fracs: list[float] = []

    for c in range(n_ch):
        x = x_raw[:, c]
        clip_frac = float(np.mean(np.abs(x) >= 8388600))
        clip_fracs.append(clip_frac)

        med5 = signal.medfilt(x, kernel_size=5)
        resid = np.abs(x - med5)
        mad = float(np.median(resid)) + 1e-6
        mask = resid > max(15.0 * mad, 20000.0)
        spike_counts.append(int(np.sum(mask)))

        xc = x.copy()
        if np.any(mask):
            idx = np.arange(n_samples)
            xc[mask] = np.interp(idx[mask], idx[~mask], x[~mask])

        xf = signal.sosfiltfilt(sos_bp, signal.filtfilt(b_notch, a_notch, xc - np.mean(xc)))
        x_bp[:, c] = xf

        f_w, p_w = signal.welch(xf, fs=fs, nperseg=1024)
        p_alpha = float(trapz(p_w[(f_w >= 8) & (f_w <= 14)], f_w[(f_w >= 8) & (f_w <= 14)]))
        p_hf = float(trapz(p_w[(f_w >= 35) & (f_w <= 45)], f_w[(f_w >= 35) & (f_w <= 45)]))
        snrs_db.append(float(10.0 * np.log10((p_alpha + 1e-12) / (p_hf + 1e-12))))

        if clip_frac <= 0.05 and float(np.std(xf)) > 1e-3:
            candidate_chs.append(c)

    # Deduplicate channels with |r| > 0.995 (aligned with 03_exp2_multiweight_and_seeds.py)
    good_chs: list[int] = []
    if len(candidate_chs) >= 2:
        sub = x_bp[:, candidate_chs]
        corr = np.corrcoef(sub.T)
        for i_local, orig_c in enumerate(candidate_chs):
            is_dup = False
            for prev_c in good_chs:
                j_local = candidate_chs.index(prev_c)
                r = corr[i_local, j_local]
                if np.isfinite(r) and abs(r) > 0.995:
                    is_dup = True
                    break
            if not is_dup:
                good_chs.append(orig_c)
    else:
        good_chs = candidate_chs

    qc = {
        "n_samples": n_samples,
        "candidate_channels": len(candidate_chs),
        "good_channels": len(good_chs),
        "max_clip_frac": float(max(clip_fracs)),
        "mean_spike_pct": float(np.mean(spike_counts) / n_samples * 100.0),
        "median_snr_db": float(np.median(snrs_db)),
        "min_snr_db": float(np.min(snrs_db)),
    }
    return x_bp, good_chs, qc


def extract_2s_window_band_powers(seg: np.ndarray, fs: float = FS) -> dict[str, np.ndarray]:
    """2s non-overlapping Welch PSD band power per window (aligned with Stage 2)."""
    n_win = len(seg) // WIN_SAMPLES
    if n_win < 1:
        return {}
    trimmed = seg[: n_win * WIN_SAMPLES].reshape(n_win, WIN_SAMPLES, seg.shape[1])
    band_wins = {b: np.zeros(n_win, dtype=np.float64) for b in BANDS}
    for w in range(n_win):
        f, pxx = signal.welch(trimmed[w], fs=fs, nperseg=WIN_SAMPLES, axis=0)
        mean_pxx = np.mean(pxx, axis=1)
        for b, (lo, hi) in BANDS.items():
            m = (f >= lo) & (f <= hi)
            band_wins[b][w] = float(max(float(trapz(mean_pxx[m], f[m])), EPS))
    return band_wins


def markers_from_band_wins(
    band_wins: dict[str, np.ndarray],
    win_indices: np.ndarray | None = None,
) -> dict[str, float]:
    """Aggregate 2s window powers by median and compute all core markers."""
    bp: dict[str, float] = {}
    for b, arr in band_wins.items():
        sub = arr[win_indices] if win_indices is not None else arr
        bp[b] = float(np.median(sub))
    total = sum(bp.values()) + EPS
    return {
        "delta": bp["delta"],
        "theta": bp["theta"],
        "alpha": bp["alpha"],
        "beta": bp["beta"],
        "gamma": bp["gamma"],
        "alpha_rel": bp["alpha"] / total,
        "alpha_db": float(10.0 * np.log10(max(bp["alpha"], EPS))),
        "beta/alpha": bp["beta"] / max(bp["alpha"], EPS),
        "theta/alpha": bp["theta"] / max(bp["alpha"], EPS),
        "gamma/alpha": bp["gamma"] / max(bp["alpha"], EPS),
        "gamma/beta": bp["gamma"] / max(bp["beta"], EPS),
    }


def compute_marker_change(pre: float, post: float, expected_sign: int, is_db: bool = False) -> dict[str, float | bool]:
    """Compute raw delta, % change, directional log-ratio, 0-100 score, and soothing hit."""
    delta = post - pre
    if is_db:
        # alpha_db is already in dB (10*log10); directional improvement in dB
        dir_log = delta * expected_sign
        pct_raw = delta / (abs(pre) + EPS) * 100.0
    else:
        pct_raw = delta / (abs(pre) + EPS) * 100.0
        dir_log = float(np.log(max(post, EPS) / max(pre, EPS))) * expected_sign
    improve_pct = pct_raw * expected_sign
    score_0_100 = float(np.clip(improve_pct, 0.0, 100.0))
    return {
        "delta": float(delta),
        "pct": float(pct_raw),
        "improve_pct": float(improve_pct),
        "dir_log": float(dir_log),  # >0 = 朝安抚方向改善（无截断、对称）
        "score": score_0_100,       # 0-100（与实验 2 一致）
        "soothing": bool(improve_pct > 0),
    }


def score_round_from_markers(
    m_pre: dict[str, float],
    m_post: dict[str, float],
    stai_pre: float | None,
    stai_post: float | None,
) -> dict[str, float | bool | None]:
    rec: dict[str, float | bool | None] = {}
    for mk, exp_s in ALL_MARKERS.items():
        safe = mk.replace("/", "_")
        res = compute_marker_change(m_pre[mk], m_post[mk], exp_s, is_db=(mk == "alpha_db"))
        rec[f"{safe}_pre"] = m_pre[mk]
        rec[f"{safe}_post"] = m_post[mk]
        rec[f"{safe}_delta"] = res["delta"]
        rec[f"{safe}_pct"] = res["pct"]
        rec[f"{safe}_dir_log"] = res["dir_log"]
        rec[f"{safe}_score"] = res["score"]
        rec[f"{safe}_soothing"] = res["soothing"]

    core4_keys = ["beta_alpha", "theta_alpha", "alpha_rel", "gamma_alpha"]
    core5_keys = ["beta_alpha", "theta_alpha", "alpha_rel", "gamma_alpha", "gamma_beta"]
    rec["eeg_core4_score"] = float(np.mean([rec[f"{k}_score"] for k in core4_keys]))
    rec["eeg_core5_score"] = float(np.mean([rec[f"{k}_score"] for k in core5_keys]))
    # 对称无截断综合分：4 核心标志方向化 log 变化率均值（正值 = 越安抚）
    rec["eeg_core4_dir_log"] = float(np.mean([rec[f"{k}_dir_log"] for k in core4_keys]))
    rec["eeg_core5_dir_log"] = float(np.mean([rec[f"{k}_dir_log"] for k in core5_keys]))
    # 5 指标中朝安抚方向命中的个数（0..5）
    rec["core5_hits"] = int(sum(bool(rec[f"{k}_soothing"]) for k in core5_keys))
    rec["core4_hits"] = int(sum(bool(rec[f"{k}_soothing"]) for k in core4_keys))

    if stai_pre is not None and stai_post is not None and stai_pre > 0:
        stai_delta = float(stai_post - stai_pre)
        stai_improve_pct = float((stai_pre - stai_post) / stai_pre * 100.0)
        stai_score = float(np.clip(stai_improve_pct, 0.0, 100.0))
    else:
        stai_delta = np.nan
        stai_improve_pct = np.nan
        stai_score = np.nan

    rec["stai_delta"] = stai_delta
    rec["stai_improve_pct"] = stai_improve_pct
    rec["stai_score"] = stai_score

    # 多权重（与 03_exp2_multiweight_and_seeds.py 相同）
    c4 = float(rec["eeg_core4_score"])
    rec["W1_EEG_Core4"] = c4
    rec["W2_EEG70_Subj30"] = 0.7 * c4 + 0.3 * stai_score if np.isfinite(stai_score) else np.nan
    rec["W3_EEG50_Subj50"] = 0.5 * c4 + 0.5 * stai_score if np.isfinite(stai_score) else np.nan
    rec["W4_EEG30_Subj70"] = 0.3 * c4 + 0.7 * stai_score if np.isfinite(stai_score) else np.nan
    return rec


def analyze_subject(run_dir: Path) -> tuple[dict[str, list[dict]], dict, dict]:
    """Return (window_name -> round_rows), win_cache for 20-seed bootstrap, run_info."""
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    sess = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
    df = pd.read_csv(run_dir / "eeg_raw16ch.csv")

    ts = df["t_wall_ms"].to_numpy(dtype=np.float64)
    dur_s = (ts[-1] - ts[0]) / 1000.0
    fs_eff = len(df) / max(dur_s, 1e-6)

    x_int = df[CH_COLS].to_numpy(dtype=np.int64)
    x_raw, swapped = maybe_swap_int24_endian(x_int)
    x_bp, good_chs, qc = preprocess_and_clean_channels(x_raw, fs=FS)

    round_lookup = {r["round_index"]: r for r in sess["rounds"]}
    rows_by_win: dict[str, list[dict]] = {w: [] for w in WINDOWS}
    win_cache: dict[tuple[str, int], dict] = {}

    for r_idx in sorted(round_lookup.keys()):
        r_meta = round_lookup[r_idx]
        g_base = df[(df["round_index"] == r_idx) & (df["phase"] == "pre_baseline")]
        g_stim = df[(df["round_index"] == r_idx) & (df["phase"] == "stimulus")]
        if g_base.empty or g_stim.empty:
            continue

        # 去掉每段首尾 1s 瞬态（30s 基线留 28s = 14 个 2s 窗）
        t_base = (g_base["t_perf_ms"].to_numpy() - g_base["t_perf_ms"].iloc[0]) / 1000.0
        idx_base = g_base.index[(t_base >= 1.0) & (t_base <= t_base[-1] - 1.0)].to_numpy()
        if len(idx_base) < WIN_SAMPLES * 2:
            idx_base = g_base.index.to_numpy()
        base_wins = extract_2s_window_band_powers(x_bp[idx_base][:, good_chs])
        m_base = markers_from_band_wins(base_wins)

        t_stim = (g_stim["t_perf_ms"].to_numpy() - g_stim["t_perf_ms"].iloc[0]) / 1000.0
        stai_pre = (r_meta.get("stai_pre") or {}).get("total")
        stai_post = (r_meta.get("stai_post") or {}).get("total")
        factors = parse_factors(r_meta["condition_code"])

        stim_wins_map: dict[str, dict[str, np.ndarray]] = {}
        for wname, (w0, w1) in WINDOWS.items():
            idx_w = g_stim.index[(t_stim >= w0) & (t_stim <= w1)].to_numpy()
            if len(idx_w) < WIN_SAMPLES:
                continue
            w_pow = extract_2s_window_band_powers(x_bp[idx_w][:, good_chs])
            stim_wins_map[wname] = w_pow
            m_post = markers_from_band_wins(w_pow)
            scored = score_round_from_markers(m_base, m_post, stai_pre, stai_post)
            rows_by_win[wname].append({
                "subject_id": meta["subject_id"],
                "eye_state": meta["eye_state"],
                "round_index": r_idx,
                "slot_id": r_meta["slot_id"],
                "condition_code": r_meta["condition_code"],
                "condition_type": r_meta["condition_type"],
                "track_title": r_meta["track_title"],
                "T": factors["T"],
                "R": factors["R"],
                "B": factors["B"],
                "D": factors["D"],
                "stai_pre": stai_pre,
                "stai_post": stai_post,
                **scored,
            })

        win_cache[(meta["subject_id"], r_idx)] = {
            "subject_id": meta["subject_id"],
            "round_index": r_idx,
            "slot_id": r_meta["slot_id"],
            "condition_code": r_meta["condition_code"],
            "condition_type": r_meta["condition_type"],
            **factors,
            "stai_pre": stai_pre,
            "stai_post": stai_post,
            "base_wins": base_wins,
            "stim_wins": stim_wins_map,
        }

    run_info = {
        "subject_id": meta["subject_id"],
        "run_id": meta["run_id"],
        "schedule_slot": meta["schedule_slot"],
        "eye_state": meta["eye_state"],
        "fs_effective_hz": round(fs_eff, 2),
        "duration_sec": round(dur_s, 2),
        "endian_swapped": swapped,
        "qc": qc,
    }
    return rows_by_win, win_cache, run_info


def paired_music_vs_silence(df: pd.DataFrame) -> pd.DataFrame:
    """Subject-level paired comparison: Music(3 rounds mean) vs Silence(1 round)."""
    metrics = [
        ("beta_alpha_dir_log", "β/α 方向化改善(log)"),
        ("theta_alpha_dir_log", "θ/α 方向化改善(log)"),
        ("alpha_rel_dir_log", "α_rel 方向化改善(log)"),
        ("gamma_alpha_dir_log", "γ/α 方向化改善(log)"),
        ("gamma_beta_dir_log", "γ/β 方向化改善(log)"),
        ("alpha_db_dir_log", "α_dB 方向化改善(dB)"),
        ("eeg_core4_dir_log", "EEG_Core4 对称综合(log)"),
        ("eeg_core5_dir_log", "EEG_Core5 对称综合(log)"),
        ("eeg_core4_score", "EEG_Core4 评分(0-100)"),
        ("eeg_core5_score", "EEG_Core5 评分(0-100)"),
        ("core5_hits", "5标志命中数(0-5)"),
        ("W1_EEG_Core4", "W1 纯脑电"),
        ("W2_EEG70_Subj30", "W2 脑电70/问卷30"),
        ("W3_EEG50_Subj50", "W3 脑电50/问卷50"),
        ("W4_EEG30_Subj70", "W4 脑电30/问卷70"),
        ("stai_improve_pct", "STAI 改善率(%)"),
        ("stai_delta", "ΔSTAI (越低越好)"),
    ]
    rows = []
    for col, label in metrics:
        sub_diffs = []
        m_vals = []
        s_vals = []
        for sid, g in df.groupby("subject_id", sort=True):
            gm = g[g["condition_type"] == "music"][col].dropna()
            gs = g[g["condition_type"] == "silence"][col].dropna()
            if gm.empty or gs.empty:
                continue
            mv = float(gm.mean())
            sv = float(gs.mean())
            m_vals.append(mv)
            s_vals.append(sv)
            sub_diffs.append(mv - sv)
        arr_d = np.array(sub_diffs, dtype=float)
        # 对于 stai_delta 越低越好；其余所有指标都是越高越安抚！
        higher_is_better = (col != "stai_delta")
        n_music_better = int(np.sum(arr_d > 0)) if higher_is_better else int(np.sum(arr_d < 0))
        p_val = np.nan
        if len(arr_d) >= 5 and not np.allclose(arr_d, 0):
            try:
                _, p_val = wilcoxon(arr_d)
            except ValueError:
                p_val = np.nan
        rows.append({
            "metric": col,
            "label": label,
            "higher_is_better": higher_is_better,
            "n_subjects": len(arr_d),
            "music_mean": float(np.mean(m_vals)),
            "silence_mean": float(np.mean(s_vals)),
            "diff_mean": float(np.mean(arr_d)),
            "diff_median": float(np.median(arr_d)),
            "n_music_better": n_music_better,
            "music_better_rate": float(n_music_better / max(len(arr_d), 1)),
            "wilcoxon_p": float(p_val) if np.isfinite(p_val) else np.nan,
        })
    return pd.DataFrame(rows)


def factor_main_effects(df: pd.DataFrame, score_cols: list[str]) -> pd.DataFrame:
    """Within-subject centered factor main effects on music rounds."""
    music = df[df["condition_type"] == "music"].copy()
    # Center each score within subject
    for col in score_cols:
        music[f"c_{col}"] = music[col] - music.groupby("subject_id")[col].transform("mean")

    rows = []
    for fac in ("T", "R", "B", "D"):
        for lvl, lg in music.groupby(fac, sort=True):
            rec: dict[str, object] = {
                "factor": fac,
                "level": lvl,
                "n_subjects": int(lg["subject_id"].nunique()),
                "n_obs": int(len(lg)),
            }
            for col in score_cols:
                rec[f"raw_{col}"] = float(lg[col].mean())
                rec[f"centered_{col}"] = float(lg[f"c_{col}"].mean())
            rows.append(rec)
    return pd.DataFrame(rows)


def run_20seed_stability(win_cache: dict, window_name: str = "prim_10_40") -> dict:
    """20-seed 70% window subsampling (aligned with Stage 2)."""
    rng_base = 20261122
    seed_music_better_counts: dict[str, list[int]] = {
        "beta_alpha_dir_log": [],
        "theta_alpha_dir_log": [],
        "alpha_rel_dir_log": [],
        "gamma_alpha_dir_log": [],
        "gamma_beta_dir_log": [],
        "eeg_core4_dir_log": [],
        "eeg_core4_score": [],
        "W3_EEG50_Subj50": [],
    }
    factor_winners: dict[str, dict[str, dict[str, int]]] = {
        scheme: {f: {} for f in ("T", "R", "B", "D")}
        for scheme in ("eeg_core4_dir_log", "W1_EEG_Core4", "W3_EEG50_Subj50")
    }

    for seed in range(N_SEEDS):
        rng = np.random.default_rng(rng_base + seed)
        s_rows = []
        for (_, _), item in win_cache.items():
            if window_name not in item["stim_wins"]:
                continue
            bw = item["base_wins"]
            sw = item["stim_wins"][window_name]
            n_b = len(bw["alpha"])
            n_s = len(sw["alpha"])
            idx_b = rng.choice(n_b, size=max(1, int(round(n_b * 0.7))), replace=False)
            idx_s = rng.choice(n_s, size=max(1, int(round(n_s * 0.7))), replace=False)
            m_pre = markers_from_band_wins(bw, idx_b)
            m_post = markers_from_band_wins(sw, idx_s)
            sc = score_round_from_markers(m_pre, m_post, item["stai_pre"], item["stai_post"])
            s_rows.append({
                "subject_id": item["subject_id"],
                "condition_type": item["condition_type"],
                "T": item["T"],
                "R": item["R"],
                "B": item["B"],
                "D": item["D"],
                **sc,
            })
        sdf = pd.DataFrame(s_rows)
        # Music vs silence hit count per seed
        pms = paired_music_vs_silence(sdf).set_index("metric")
        for col in seed_music_better_counts:
            seed_music_better_counts[col].append(int(pms.loc[col, "n_music_better"]))

        # Factor winner per seed (within-subject centered)
        fme = factor_main_effects(sdf, ["eeg_core4_dir_log", "W1_EEG_Core4", "W3_EEG50_Subj50"])
        for scheme in ("eeg_core4_dir_log", "W1_EEG_Core4", "W3_EEG50_Subj50"):
            for fac in ("T", "R", "B", "D"):
                sub = fme[fme["factor"] == fac]
                best_row = sub.loc[sub[f"centered_{scheme}"].idxmax()]
                lvl = str(best_row["level"])
                factor_winners[scheme][fac][lvl] = factor_winners[scheme][fac].get(lvl, 0) + 1

    return {
        "n_seeds": N_SEEDS,
        "window": window_name,
        "music_better_subject_count_mean": {
            k: round(float(np.mean(v)), 2) for k, v in seed_music_better_counts.items()
        },
        "factor_winner_counts_out_of_20": factor_winners,
    }


def make_overview_figure(
    df_prim: pd.DataFrame,
    pms_prim: pd.DataFrame,
    fme_prim: pd.DataFrame,
    out_png: Path,
) -> None:
    configure_chinese_font()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: 5 Core Markers + EEG_Core4 Music vs Silence (direction-aligned log change, >0 = calmer)
    ax = axes[0, 0]
    plot_cols = [
        ("beta_alpha_dir_log", "β/α ↓"),
        ("theta_alpha_dir_log", "θ/α ↓"),
        ("alpha_rel_dir_log", "α_rel ↑"),
        ("gamma_alpha_dir_log", "γ/α ↓"),
        ("gamma_beta_dir_log", "γ/β ↓"),
        ("eeg_core4_dir_log", "Core4均值"),
    ]
    pidx = pms_prim.set_index("metric")
    x = np.arange(len(plot_cols))
    w = 0.35
    m_means = [pidx.loc[c, "music_mean"] for c, _ in plot_cols]
    s_means = [pidx.loc[c, "silence_mean"] for c, _ in plot_cols]
    ax.bar(x - w / 2, m_means, width=w, color="#0F766E", label="音乐 3 轮均值")
    ax.bar(x + w / 2, s_means, width=w, color="#D97706", label="静默对照")
    ax.axhline(0, color="#6B7280", linewidth=0.9, linestyle="--")
    for i, (c, _) in enumerate(plot_cols):
        n_b = int(pidx.loc[c, "n_music_better"])
        n_t = int(pidx.loc[c, "n_subjects"])
        top_y = max(m_means[i], s_means[i], 0) + 0.04
        ax.text(i, top_y, f"音胜{n_b}/{n_t}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in plot_cols], fontsize=9)
    ax.set_ylabel("方向化改善量 (ln 比值，>0 = 朝安抚方向)")
    ax.set_title("A. 5 重筛核心标志：音乐 vs 静默（10–40s，S01–S06）", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Subject-level EEG_Core4_score vs STAI improvement (Music vs Silence)
    ax = axes[0, 1]
    subjs = sorted(df_prim["subject_id"].unique())
    sx = np.arange(len(subjs))
    m_c4 = [df_prim[(df_prim["subject_id"] == s) & (df_prim["condition_type"] == "music")]["eeg_core4_score"].mean() for s in subjs]
    s_c4 = [df_prim[(df_prim["subject_id"] == s) & (df_prim["condition_type"] == "silence")]["eeg_core4_score"].mean() for s in subjs]
    ax.bar(sx - w / 2, m_c4, width=w, color="#0F766E", label="音乐 EEG_Core4 (0–100)")
    ax.bar(sx + w / 2, s_c4, width=w, color="#D97706", label="静默 EEG_Core4 (0–100)")
    ax.set_xticks(sx)
    ax.set_xticklabels(subjs, fontsize=9.5)
    ax.set_ylabel("EEG_Core4 综合改善分（0–100，越高越安抚）")
    ax.set_title("B. 逐被试 EEG_Core4 综合分：音乐 vs 静默", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Factor main effects (within-subject centered EEG_Core4_dir_log vs W3)
    ax = axes[1, 0]
    flabels = fme_prim["level"].tolist()
    fx = np.arange(len(flabels))
    vals = fme_prim["centered_eeg_core4_dir_log"].to_numpy()
    cols = ["#0F766E" if v >= 0 else "#9CA3AF" for v in vals]
    ax.bar(fx, vals, color=cols, edgecolor="#1F2937", linewidth=0.5)
    ax.axhline(0, color="#6B7280", linewidth=0.9, linestyle="--")
    for sep in [1.5, 4.5, 7.5]:
        ax.axvline(sep, color="#D1D5DB", linestyle=":", linewidth=1.0)
    ax.set_xticks(fx)
    ax.set_xticklabels(flabels, fontsize=9)
    ax.set_ylabel("被试内居中 EEG_Core4 改善量（>0 更好）")
    ax.set_title("C. T/R/B/D 因子主效应（纯脑电 Core4，完全平衡 n=6）", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Track ranking (M1-M9 + SIL) on W1 (Pure EEG) vs W3 (50/50)
    ax = axes[1, 1]
    cond = (
        df_prim.groupby("slot_id", as_index=False)[["W1_EEG_Core4", "W3_EEG50_Subj50", "stai_score"]]
        .mean()
        .sort_values("W1_EEG_Core4", ascending=False)
    )
    cx = np.arange(len(cond))
    ax.bar(cx - w / 2, cond["W1_EEG_Core4"], width=w, color="#0F766E", label="W1 纯脑电 Core4")
    ax.bar(cx + w / 2, cond["W3_EEG50_Subj50"], width=w, color="#2563EB", label="W3 脑电50/STAI50")
    ax.set_xticks(cx)
    ax.set_xticklabels(cond["slot_id"], fontsize=9)
    ax.set_ylabel("综合评分（0–100，越高越安抚）")
    ax.set_title("D. 9 首 L9 曲目 + 静默排名（W1 纯脑电 vs W3 均衡）", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("L9 补充实验全指标分析（S01–S06，2×正交完全平衡，5 重筛核心标志）", fontsize=13, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exclude", nargs="*", default=[], help="Subject IDs to exclude (default: none; S01-S09 ready after splice)")
    args = parser.parse_args()
    exclude = set(args.exclude)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_dirs = sorted(DATA_ROOT.glob("S*/l9-*"))

    all_rows_by_win: dict[str, list[dict]] = {w: [] for w in WINDOWS}
    win_cache: dict = {}
    run_infos: list[dict] = []
    seen: set[str] = set()

    for rd in run_dirs:
        meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
        sess = json.loads((rd / "session.json").read_text(encoding="utf-8"))
        sid = meta["subject_id"]
        if sid in exclude:
            print(f"SKIP excluded subject: {sid} ({rd.name})")
            continue
        if sess.get("aborted") or len(sess.get("rounds") or []) < 4:
            print(f"SKIP aborted/incomplete: {rd.name}")
            continue
        if sid in seen:
            continue
        seen.add(sid)
        print(f"Analyzing {sid} ({rd.name}) ...")
        rbw, wc, info = analyze_subject(rd)
        for w, rows in rbw.items():
            all_rows_by_win[w].extend(rows)
        win_cache.update(wc)
        run_infos.append(info)

    dfs = {w: pd.DataFrame(rows) for w, rows in all_rows_by_win.items()}
    df_prim = dfs["prim_10_40"]

    # Export round-level tables
    for w, dfw in dfs.items():
        dfw.to_csv(OUT_DIR / f"rounds_{w}.csv", index=False, encoding="utf-8-sig")

    # Window-by-window music vs silence
    pms_by_win: dict[str, pd.DataFrame] = {}
    for w, dfw in dfs.items():
        pms = paired_music_vs_silence(dfw)
        pms.to_csv(OUT_DIR / f"music_vs_silence_{w}.csv", index=False, encoding="utf-8-sig")
        pms_by_win[w] = pms

    # Factor main effects (primary 10-40s and full 0-60s)
    score_cols = [
        "beta_alpha_dir_log",
        "theta_alpha_dir_log",
        "alpha_rel_dir_log",
        "gamma_alpha_dir_log",
        "gamma_beta_dir_log",
        "eeg_core4_dir_log",
        "W1_EEG_Core4",
        "W2_EEG70_Subj30",
        "W3_EEG50_Subj50",
        "W4_EEG30_Subj70",
        "stai_improve_pct",
    ]
    fme_prim = factor_main_effects(df_prim, score_cols)
    fme_prim.to_csv(OUT_DIR / "factor_effects_prim_10_40.csv", index=False, encoding="utf-8-sig")
    fme_full = factor_main_effects(dfs["full_0_60"], score_cols)
    fme_full.to_csv(OUT_DIR / "factor_effects_full_0_60.csv", index=False, encoding="utf-8-sig")

    # Condition (track) summary
    track_cols = [
        "beta_alpha_dir_log", "theta_alpha_dir_log", "alpha_rel_dir_log",
        "gamma_alpha_dir_log", "gamma_beta_dir_log",
        "eeg_core4_dir_log", "eeg_core4_score", "W1_EEG_Core4", "W3_EEG50_Subj50",
        "core5_hits", "stai_delta", "stai_improve_pct",
    ]
    cond_prim = df_prim.groupby(["slot_id", "condition_code", "condition_type"], as_index=False)[track_cols].mean()
    cond_prim["n_obs"] = df_prim.groupby(["slot_id", "condition_code", "condition_type"]).size().values
    cond_prim = cond_prim.sort_values("eeg_core4_dir_log", ascending=False)
    cond_prim.to_csv(OUT_DIR / "track_summary_prim_10_40.csv", index=False, encoding="utf-8-sig")

    # Direction hit rates across all music rounds vs silence rounds (like Stage 2 N=51 table)
    hit_rows = []
    for ctype in ("music", "silence"):
        sub = df_prim[df_prim["condition_type"] == ctype]
        for mk, exp_s in ALL_MARKERS.items():
            safe = mk.replace("/", "_")
            hits = int(sub[f"{safe}_soothing"].sum())
            n = len(sub)
            hit_rows.append({
                "condition_type": ctype,
                "marker": mk,
                "expected_dir": "down" if exp_s == -1 else "up",
                "hits": hits,
                "n_rounds": n,
                "hit_rate": round(hits / max(n, 1), 4),
                "median_pct": round(float(sub[f"{safe}_pct"].median()), 2),
                "mean_dir_log": round(float(sub[f"{safe}_dir_log"].mean()), 4),
            })
    df_hits = pd.DataFrame(hit_rows)
    df_hits.to_csv(OUT_DIR / "marker_hit_rates_prim_10_40.csv", index=False, encoding="utf-8-sig")

    # Objective-subjective correlation across music rounds and all rounds
    corr_rows = []
    n_all = len(df_prim)
    n_music = int((df_prim["condition_type"] == "music").sum())
    for scope, sub in [(f"all_{n_all}", df_prim), (f"music_{n_music}", df_prim[df_prim["condition_type"] == "music"])]:
        for col in [
            "beta_alpha_dir_log", "theta_alpha_dir_log", "alpha_rel_dir_log",
            "gamma_alpha_dir_log", "gamma_beta_dir_log",
            "eeg_core4_dir_log", "eeg_core4_score",
        ]:
            valid = sub[[col, "stai_improve_pct"]].dropna()
            r_p = float(np.corrcoef(valid[col], valid["stai_improve_pct"])[0, 1])
            rho, p_s = spearmanr(valid[col], valid["stai_improve_pct"])
            corr_rows.append({
                "scope": scope,
                "marker": col,
                "n": len(valid),
                "pearson_r_with_stai_improve": round(r_p, 3),
                "spearman_rho": round(float(rho), 3),
                "spearman_p": round(float(p_s), 4),
            })
    df_corr = pd.DataFrame(corr_rows)
    df_corr.to_csv(OUT_DIR / "obj_subj_corr_prim_10_40.csv", index=False, encoding="utf-8-sig")

    # 20-seed stability
    seeds_prim = run_20seed_stability(win_cache, "prim_10_40")
    seeds_early = run_20seed_stability(win_cache, "early_0_30")
    seeds_full = run_20seed_stability(win_cache, "full_0_60")

    # Figure
    make_overview_figure(df_prim, pms_by_win["prim_10_40"], fme_prim, OUT_DIR / "l9_full_overview.png")

    summary = {
        "included_subjects": [r["subject_id"] for r in run_infos],
        "excluded_subjects": sorted(exclude),
        "n_subjects": len(run_infos),
        "n_rounds": len(df_prim),
        "design_balance_check": {
            "counts_per_track": df_prim["slot_id"].value_counts().sort_index().to_dict(),
            "all_eye_states": sorted(df_prim["eye_state"].unique().tolist()),
        },
        "runs": run_infos,
        "marker_hit_rates_prim_10_40": hit_rows,
        "music_vs_silence_by_window": {
            w: pms_by_win[w].to_dict(orient="records") for w in WINDOWS
        },
        "factor_effects_prim_10_40": fme_prim.to_dict(orient="records"),
        "track_summary_prim_10_40": cond_prim.to_dict(orient="records"),
        "obj_subj_corr_prim_10_40": corr_rows,
        "seeds_20_prim_10_40": seeds_prim,
        "seeds_20_early_0_30": seeds_early,
        "seeds_20_full_0_60": seeds_full,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Console report
    print("\n================ 1. DESIGN & QC (S01–S09) ================")
    print("Tracks count:", summary["design_balance_check"]["counts_per_track"])
    print("Eye states:", summary["design_balance_check"]["all_eye_states"])
    for r in run_infos:
        q = r["qc"]
        print(
            f"  {r['subject_id']}: eye={r['eye_state']}, fs={r['fs_effective_hz']}Hz, "
            f"BE_swap={r['endian_swapped']}, ch={q['good_channels']}/{q['candidate_channels']}, "
            f"medSNR={q['median_snr_db']:.1f}dB, spike={q['mean_spike_pct']:.3f}%"
        )

    print("\n================ 2. 5 CORE MARKERS HIT RATES (10–40s) ================")
    print(df_hits.to_string(index=False))

    print("\n================ 3. MUSIC vs SILENCE ACROSS WINDOWS ================")
    for w in ("early_0_30", "prim_10_40", "late_30_60", "full_0_60"):
        print(f"\n--- Window: {w} ---")
        cols = ["metric", "music_mean", "silence_mean", "diff_mean", "n_music_better", "n_subjects", "wilcoxon_p"]
        show = pms_by_win[w][pms_by_win[w]["metric"].isin([
            "beta_alpha_dir_log", "theta_alpha_dir_log", "alpha_rel_dir_log",
            "gamma_alpha_dir_log", "gamma_beta_dir_log", "alpha_db_dir_log",
            "eeg_core4_dir_log", "eeg_core4_score", "W3_EEG50_Subj50", "stai_delta",
        ])][cols]
        print(show.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    print("\n================ 4. FACTOR MAIN EFFECTS (10–40s, within-subject centered) ================")
    print(fme_prim[[
        "factor", "level", "n_obs",
        "centered_beta_alpha_dir_log", "centered_theta_alpha_dir_log",
        "centered_alpha_rel_dir_log", "centered_gamma_alpha_dir_log",
        "centered_eeg_core4_dir_log", "centered_W1_EEG_Core4",
        "centered_W3_EEG50_Subj50", "centered_stai_improve_pct",
    ]].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    print("\n================ 5. TRACK RANKING (10–40s) ================")
    print(cond_prim[[
        "slot_id", "condition_code", "n_obs",
        "beta_alpha_dir_log", "theta_alpha_dir_log", "alpha_rel_dir_log",
        "gamma_alpha_dir_log", "eeg_core4_dir_log", "W1_EEG_Core4", "W3_EEG50_Subj50", "stai_delta",
    ]].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    print("\n================ 6. 20-SEED STABILITY (10–40s & 0–30s & 0–60s) ================")
    for tag, sd in [("prim_10_40", seeds_prim), ("early_0_30", seeds_early), ("full_0_60", seeds_full)]:
        print(f"  [{tag}] music_better_mean(/{len(run_infos)}):", sd["music_better_subject_count_mean"])
        print(f"  [{tag}] factor_winners W1:", sd["factor_winner_counts_out_of_20"]["W1_EEG_Core4"])
        print(f"  [{tag}] factor_winners Core4_log:", sd["factor_winner_counts_out_of_20"]["eeg_core4_dir_log"])
        print(f"  [{tag}] factor_winners W3:", sd["factor_winner_counts_out_of_20"]["W3_EEG50_Subj50"])

    print("\n================ 7. OBJ-SUBJ CORRELATION (10–40s) ================")
    print(df_corr.to_string(index=False))
    print(f"\nAll outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
