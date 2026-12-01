"""
Offline analysis pipeline for L9 orthogonal music vs silence EEG validation runs.

Automatically scans `data/S*/l9-*`, detects/repairs 24-bit LE->BE endianness
if needed (lossless bijection), removes isolated single-sample SPI glitches,
applies 50 Hz notch + 1-45 Hz zero-phase Butterworth bandpass, computes Welch
PSD band metrics (primary 10-40s window, full 0-60s window, and 10s time-course),
pairs with STAI-6, and exports CSV/JSON + overview figure to
`results/l9_pilot_analysis/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

def trapz(y, x=None, axis: int = -1):
    """numpy 1.x trapz / 2.x trapezoid compatibility."""
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    if x is None:
        return fn(y, axis=axis)
    return fn(y, x, axis=axis)


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data"
OUT_DIR = ROOT / "results" / "l9_pilot_analysis"
FS = 250.0
CH_COLS = [f"CH{i}" for i in range(1, 17)]


from matplotlib import font_manager

def configure_chinese_font() -> None:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for fam in ["Arial Unicode MS", "STHeiti", "Heiti TC", "Songti SC", "PingFang HK", "PingFang SC", "Hiragino Sans GB"]:
        if fam in installed:
            plt.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
            break
    else:
        # Fallback: directly register macOS system Chinese font if present
        for fpath in [
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
        ]:
            if Path(fpath).exists():
                font_manager.fontManager.addfont(fpath)
                prop = font_manager.FontProperties(fname=fpath)
                plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
                break
    plt.rcParams["axes.unicode_minus"] = False


def maybe_swap_int24_endian(x_int: np.ndarray) -> tuple[np.ndarray, bool, float, float]:
    """Check if 24-bit integer array was decoded with opposite endianness."""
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
        return sw, True, dx_orig, dx_swap
    return x_int.astype(np.float64), False, dx_orig, dx_swap


def preprocess_16ch(x_raw: np.ndarray, fs: float = FS) -> tuple[np.ndarray, list[int], dict]:
    """Despike isolated SPI glitches, apply 50 Hz notch + 1-45 Hz bandpass, QC channels."""
    n_samples, n_ch = x_raw.shape
    b_notch, a_notch = signal.iirnotch(50.0, 30.0, fs)
    sos_bp = signal.butter(4, [1.0, 45.0], btype="bandpass", fs=fs, output="sos")

    x_bp = np.zeros_like(x_raw, dtype=np.float64)
    good_chs: list[int] = []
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
        snr = float(10.0 * np.log10((p_alpha + 1e-12) / (p_hf + 1e-12)))
        snrs_db.append(snr)

        if clip_frac <= 0.05 and float(np.std(xf)) > 1e-3:
            good_chs.append(c)

    qc = {
        "n_samples": n_samples,
        "good_channels": len(good_chs),
        "max_clip_frac": max(clip_fracs),
        "mean_spike_pct": float(np.mean(spike_counts) / n_samples * 100.0),
        "median_snr_db": float(np.median(snrs_db)),
        "min_snr_db": float(np.min(snrs_db)),
        "max_snr_db": float(np.max(snrs_db)),
    }
    return x_bp, good_chs, qc


def compute_segment_features(seg: np.ndarray, fs: float = FS) -> dict[str, float]:
    """Compute Welch PSD band metrics averaged across healthy channels."""
    nperseg = min(512, len(seg))
    f, p = signal.welch(seg, fs=fs, nperseg=nperseg, axis=0)

    def bp(lo: float, hi: float) -> np.ndarray:
        m = (f >= lo) & (f <= hi)
        return trapz(p[m, :], f[m], axis=0)

    delta = bp(1.0, 4.0)
    theta = bp(4.0, 8.0)
    alpha = bp(8.0, 14.0)
    beta = bp(14.0, 30.0)
    gamma = bp(30.0, 45.0)
    total = delta + theta + alpha + beta + gamma + 1e-12

    ba_ch = beta / (alpha + 1e-12)
    tab_ch = (theta + alpha) / (beta + 1e-12)
    return {
        "beta_alpha": float(np.mean(ba_ch)),
        "beta_alpha_med": float(np.median(ba_ch)),
        "log_beta_alpha": float(np.mean(np.log(ba_ch + 1e-12))),
        "alpha_rel": float(np.mean(alpha / total)),
        "beta_rel": float(np.mean(beta / total)),
        "theta_rel": float(np.mean(theta / total)),
        "delta_rel": float(np.mean(delta / total)),
        "ta_over_beta": float(np.mean(tab_ch)),
    }


def parse_factors(condition_code: str) -> dict[str, str | None]:
    """Parse L9 condition code like T2R1B1D2 into factor levels."""
    if not condition_code or condition_code == "SIL":
        return {"T": None, "R": None, "B": None, "D": None}
    out: dict[str, str | None] = {"T": None, "R": None, "B": None, "D": None}
    for key in ("T", "R", "B", "D"):
        i = condition_code.find(key)
        if i >= 0 and i + 1 < len(condition_code) and condition_code[i + 1].isdigit():
            out[key] = f"{key}{condition_code[i + 1]}"
    return out


def analyze_run(run_dir: Path) -> tuple[list[dict], list[dict], dict] | None:
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    sess = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
    if sess.get("aborted"):
        print(f"  SKIP aborted: {run_dir.name}")
        return None
    if len(sess.get("rounds") or []) < 4:
        print(f"  SKIP incomplete rounds: {run_dir.name}")
        return None
    eeg_path = run_dir / "eeg_raw16ch.csv"
    if not eeg_path.exists() or eeg_path.stat().st_size < 1_000_000:
        print(f"  SKIP tiny/missing EEG: {run_dir.name}")
        return None
    df = pd.read_csv(eeg_path)

    ts = df["t_wall_ms"].to_numpy(dtype=np.float64)
    dur_s = (ts[-1] - ts[0]) / 1000.0
    fs_eff = len(df) / max(dur_s, 1e-6)

    x_int = df[CH_COLS].to_numpy(dtype=np.int64)
    x_raw, swapped, dx_orig, dx_swap = maybe_swap_int24_endian(x_int)
    x_bp, good_chs, qc = preprocess_16ch(x_raw, fs=FS)

    # Full-session average PSD for spectral verification plot
    f_psd, p_psd = signal.welch(x_bp[:, good_chs], fs=FS, nperseg=1024, axis=0)
    mean_psd = np.mean(p_psd, axis=1)

    round_lookup = {r["round_index"]: r for r in sess["rounds"]}
    round_rows: list[dict] = []
    timecourse_rows: list[dict] = []

    for r_idx in sorted(round_lookup.keys()):
        r_meta = round_lookup[r_idx]
        g_base = df[(df["round_index"] == r_idx) & (df["phase"] == "pre_baseline")]
        g_stim = df[(df["round_index"] == r_idx) & (df["phase"] == "stimulus")]
        if g_base.empty or g_stim.empty:
            continue

        t_stim = (g_stim["t_perf_ms"].to_numpy() - g_stim["t_perf_ms"].iloc[0]) / 1000.0
        idx_base = g_base.index.to_numpy()
        idx_prim = g_stim.index[(t_stim >= 10.0) & (t_stim <= 40.0)].to_numpy()
        idx_full = g_stim.index.to_numpy()

        f_base = compute_segment_features(x_bp[idx_base][:, good_chs])
        f_prim = compute_segment_features(x_bp[idx_prim][:, good_chs])
        f_full = compute_segment_features(x_bp[idx_full][:, good_chs])

        stai_pre = (r_meta.get("stai_pre") or {}).get("total")
        stai_post = (r_meta.get("stai_post") or {}).get("total")
        delta_stai = (stai_post - stai_pre) if (stai_pre is not None and stai_post is not None) else None
        factors = parse_factors(r_meta["condition_code"])

        round_rows.append({
            "subject_id": meta["subject_id"],
            "run_id": meta["run_id"],
            "schedule_slot_actual": meta["schedule_slot"],
            "eye_state": meta["eye_state"],
            "round_index": r_idx,
            "slot_id": r_meta["slot_id"],
            "condition_code": r_meta["condition_code"],
            "condition_type": r_meta["condition_type"],
            "track_title": r_meta["track_title"],
            "factor_T": factors["T"],
            "factor_R": factors["R"],
            "factor_B": factors["B"],
            "factor_D": factors["D"],
            "base_ba": f_base["beta_alpha"],
            "stim10_40_ba": f_prim["beta_alpha"],
            "delta_ba_10_40": f_prim["beta_alpha"] - f_base["beta_alpha"],
            "delta_ba_med_10_40": f_prim["beta_alpha_med"] - f_base["beta_alpha_med"],
            "delta_log_ba_10_40": f_prim["log_beta_alpha"] - f_base["log_beta_alpha"],
            "stim0_60_ba": f_full["beta_alpha"],
            "delta_ba_0_60": f_full["beta_alpha"] - f_base["beta_alpha"],
            "delta_log_ba_0_60": f_full["log_beta_alpha"] - f_base["log_beta_alpha"],
            "base_alpha_rel": f_base["alpha_rel"],
            "stim10_40_alpha_rel": f_prim["alpha_rel"],
            "delta_alpha_rel_10_40": f_prim["alpha_rel"] - f_base["alpha_rel"],
            "delta_alpha_rel_0_60": f_full["alpha_rel"] - f_base["alpha_rel"],
            "base_beta_rel": f_base["beta_rel"],
            "delta_beta_rel_10_40": f_prim["beta_rel"] - f_base["beta_rel"],
            "delta_ta_beta_10_40": f_prim["ta_over_beta"] - f_base["ta_over_beta"],
            "stai_pre": stai_pre,
            "stai_post": stai_post,
            "delta_stai": delta_stai,
        })

        # 10-second binned time-course across stimulus (0-60s) relative to pre_baseline
        for w0 in range(0, 60, 10):
            w1 = w0 + 10
            m_win = (t_stim >= w0) & (t_stim < w1)
            if int(np.sum(m_win)) < 512:
                continue
            fw = compute_segment_features(x_bp[g_stim.index[m_win].to_numpy()][:, good_chs])
            timecourse_rows.append({
                "subject_id": meta["subject_id"],
                "eye_state": meta["eye_state"],
                "round_index": r_idx,
                "slot_id": r_meta["slot_id"],
                "condition_code": r_meta["condition_code"],
                "condition_type": r_meta["condition_type"],
                "t_mid": w0 + 5,
                "delta_ba": fw["beta_alpha"] - f_base["beta_alpha"],
                "delta_log_ba": fw["log_beta_alpha"] - f_base["log_beta_alpha"],
                "delta_alpha_rel": fw["alpha_rel"] - f_base["alpha_rel"],
            })

    run_info = {
        "subject_id": meta["subject_id"],
        "run_id": meta["run_id"],
        "schedule_slot_actual": meta["schedule_slot"],
        "eye_state": meta["eye_state"],
        "fs_effective_hz": round(fs_eff, 2),
        "duration_sec": round(dur_s, 2),
        "endian_swapped_le_to_be": swapped,
        "dx_std_before_swap": round(dx_orig, 1),
        "dx_std_after_swap": round(dx_swap, 1),
        "qc": qc,
        "psd_freqs": f_psd,
        "psd_mean": mean_psd,
    }
    return round_rows, timecourse_rows, run_info


def make_figure(
    df_rounds: pd.DataFrame,
    df_subj: pd.DataFrame,
    df_tc: pd.DataFrame,
    run_infos: list[dict],
    out_png: Path,
) -> None:
    configure_chinese_font()
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.0), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")

    colors = {"music": "#0F766E", "silence": "#B45309"}

    # Panel A: Per-round Δ(β/α) (10-40s primary window)
    ax = axes[0, 0]
    labels = [f"{r.subject_id}-R{r.round_index}\n{r.slot_id}" for r in df_rounds.itertuples()]
    vals = df_rounds["delta_ba_10_40"].to_numpy()
    bar_cols = [colors[t] for t in df_rounds["condition_type"]]
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, color=bar_cols, width=0.62, edgecolor="#1F2937", linewidth=0.6)
    ax.axhline(0, color="#6B7280", linewidth=0.9, linestyle="--")
    for b, v in zip(bars, vals):
        y_txt = v + (0.04 if v >= 0 else -0.07)
        ax.text(b.get_x() + b.get_width() / 2, y_txt, f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.5, rotation=45, ha="right")
    ax.set_ylabel("Δ(β/α)  [刺激 10–40s − 基线]")
    ax.set_title("A. 逐轮客观唤醒变化 Δ(β/α)（越低越安抚）", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Subject-level paired comparison (Music Mean vs Silence) on Δlog(β/α) & Δ(β/α) 0-60s & ΔSTAI
    ax = axes[0, 1]
    sx = np.arange(len(df_subj))
    w = 0.28
    b1 = ax.bar(sx - w / 2, df_subj["music_delta_log_ba_10_40"], width=w, color="#0F766E", edgecolor="#1F2937", linewidth=0.6, label="音乐 3 轮均值 Δlog(β/α)")
    b2 = ax.bar(sx + w / 2, df_subj["sil_delta_log_ba_10_40"], width=w, color="#D97706", edgecolor="#1F2937", linewidth=0.6, label="静默对照 Δlog(β/α)")
    ax.axhline(0, color="#6B7280", linewidth=0.9, linestyle="--")
    for bars_grp in (b1, b2):
        for b in bars_grp:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:+.2f}", ha="center", va="bottom", fontsize=9)
    if len(df_subj) <= 3:
        for i, r in enumerate(df_subj.itertuples()):
            top_y = max(r.music_delta_log_ba_10_40, r.sil_delta_log_ba_10_40) + 0.13
            ax.text(
                i,
                top_y,
                f"ΔSTAI: 音乐 {r.music_delta_stai:+.1f} vs 静默 {r.sil_delta_stai:+.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F3F4F6", edgecolor="#D1D5DB"),
            )
    y_hi = max(df_subj["music_delta_log_ba_10_40"].max(), df_subj["sil_delta_log_ba_10_40"].max(), 0.2)
    y_lo = min(df_subj["music_delta_log_ba_10_40"].min(), df_subj["sil_delta_log_ba_10_40"].min(), -0.05)
    ax.set_ylim(y_lo - 0.08, y_hi + (0.30 if len(df_subj) <= 3 else 0.12))
    ax.set_xticks(sx)
    ax.set_xticklabels([f"{r.subject_id} ({r.eye_state})" for r in df_subj.itertuples()], fontsize=9.5)
    ax.set_ylabel("Δlog(β/α)  [10–40 s 主窗，越低越安抚]")
    n_better = int((df_subj["diff_music_minus_sil_log_ba_10_40"] < 0).sum())
    ax.set_title(
        f"B. 被试内配对：音乐均值 vs 静默（{n_better}/{len(df_subj)} 音乐更低）",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: 60s stimulus time-course of Δlog(β/α) (Music vs Silence)
    ax = axes[1, 0]
    ax.axvspan(10, 40, color="#0F766E", alpha=0.08, label="主分析窗 (10–40 s)")
    n_music = int((df_tc["condition_type"] == "music").sum() // max(df_tc["t_mid"].nunique(), 1))
    n_sil = int((df_tc["condition_type"] == "silence").sum() // max(df_tc["t_mid"].nunique(), 1))
    for ctype, label, col, ls in [
        ("music", f"音乐均值 (n={n_music} 轮)", "#0F766E", "-"),
        ("silence", f"静默均值 (n={n_sil} 轮)", "#B45309", "--"),
    ]:
        sub = df_tc[df_tc["condition_type"] == ctype]
        grp = sub.groupby("t_mid")["delta_log_ba"].agg(["mean", "sem"]).reset_index()
        ax.plot(grp["t_mid"], grp["mean"], marker="o", linewidth=2.0, linestyle=ls, color=col, label=label)
        ax.fill_between(grp["t_mid"], grp["mean"] - grp["sem"], grp["mean"] + grp["sem"], color=col, alpha=0.15)
    ax.axhline(0, color="#6B7280", linewidth=0.8, linestyle=":")
    ax.set_xlabel("刺激时间 (s)")
    ax.set_ylabel("Δlog(β/α)  [相对各自基线]")
    ax.set_title("C. 60 s 刺激期 10 s 分段动态演化（Δlog(β/α)）", fontsize=11, fontweight="bold")
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel D: Welch PSD Verification
    ax = axes[1, 1]
    palette = ["#0F766E", "#2563EB", "#7C3AED", "#DC2626", "#CA8A04", "#DB2777", "#0891B2", "#4B5563"]
    for idx, info in enumerate(run_infos):
        f = info["psd_freqs"]
        p = info["psd_mean"]
        m = (f >= 1.0) & (f <= 45.0)
        p_norm = p[m] / (trapz(p[m], f[m]) + 1e-12)
        ax.semilogy(
            f[m],
            p_norm,
            linewidth=1.5,
            color=palette[idx % len(palette)],
            label=f"{info['subject_id']} ({info['eye_state']}, SNR={info['qc']['median_snr_db']:.1f})",
        )
    ax.axvspan(8, 14, color="#10B981", alpha=0.10, label="α (8–14 Hz)")
    ax.axvspan(14, 30, color="#F59E0B", alpha=0.08, label="β (14–30 Hz)")
    ax.set_xlabel("频率 (Hz)")
    ax.set_ylabel("归一化功率谱密度 (1/Hz)")
    ax.set_title("D. 16 通道均值 Welch PSD（1/f 与眼态 α 峰）", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7)
    ax.grid(alpha=0.25)

    subj_ids = ",".join(sorted({info["subject_id"] for info in run_infos}))
    fig.suptitle(
        f"L9 补充实验预分析总览（n={len(run_infos)}：{subj_ids}）",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def factor_level_summary(df_rounds: pd.DataFrame) -> pd.DataFrame:
    """Within-subject centered factor means for music rounds only."""
    music = df_rounds[df_rounds["condition_type"] == "music"].copy()
    rows: list[dict] = []
    for factor in ("factor_T", "factor_R", "factor_B", "factor_D"):
        for sid, g in music.groupby("subject_id"):
            g = g.copy()
            g["c_log_ba"] = g["delta_log_ba_10_40"] - g["delta_log_ba_10_40"].mean()
            g["c_ba"] = g["delta_ba_10_40"] - g["delta_ba_10_40"].mean()
            g["c_stai"] = g["delta_stai"] - g["delta_stai"].mean()
            for level, lg in g.groupby(factor):
                if level is None or (isinstance(level, float) and np.isnan(level)):
                    continue
                rows.append({
                    "factor": factor.replace("factor_", ""),
                    "level": level,
                    "subject_id": sid,
                    "n_rounds": len(lg),
                    "mean_delta_log_ba_10_40": float(lg["delta_log_ba_10_40"].mean()),
                    "centered_delta_log_ba_10_40": float(lg["c_log_ba"].mean()),
                    "mean_delta_ba_10_40": float(lg["delta_ba_10_40"].mean()),
                    "centered_delta_ba_10_40": float(lg["c_ba"].mean()),
                    "mean_delta_stai": float(lg["delta_stai"].mean()),
                    "centered_delta_stai": float(lg["c_stai"].mean()),
                })
    by_subj = pd.DataFrame(rows)
    agg = (
        by_subj.groupby(["factor", "level"], as_index=False)
        .agg(
            n_subjects=("subject_id", "nunique"),
            n_obs=("n_rounds", "sum"),
            mean_centered_log_ba=("centered_delta_log_ba_10_40", "mean"),
            sem_centered_log_ba=("centered_delta_log_ba_10_40", "sem"),
            mean_centered_ba=("centered_delta_ba_10_40", "mean"),
            mean_centered_stai=("centered_delta_stai", "mean"),
            mean_raw_log_ba=("mean_delta_log_ba_10_40", "mean"),
            mean_raw_stai=("mean_delta_stai", "mean"),
        )
        .sort_values(["factor", "level"])
    )
    return by_subj, agg


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_dirs = sorted(DATA_ROOT.glob("S*/l9-*"))
    if not run_dirs:
        raise FileNotFoundError(f"No runs found under {DATA_ROOT}/S*/l9-*")

    all_rounds: list[dict] = []
    all_tc: list[dict] = []
    run_infos: list[dict] = []
    seen_subjects: set[str] = set()

    for rd in run_dirs:
        print(f"Analyzing {rd.parent.name}/{rd.name} ...")
        result = analyze_run(rd)
        if result is None:
            continue
        r_rows, tc_rows, info = result
        sid = info["subject_id"]
        if sid in seen_subjects:
            print(f"  SKIP duplicate subject already analyzed: {sid} ({rd.name})")
            continue
        seen_subjects.add(sid)
        all_rounds.extend(r_rows)
        all_tc.extend(tc_rows)
        run_infos.append(info)

    df_rounds = pd.DataFrame(all_rounds)
    df_tc = pd.DataFrame(all_tc)

    # Subject-level Music Mean vs Silence summary
    subj_rows = []
    for sid, g in df_rounds.groupby("subject_id", sort=True):
        gm = g[g["condition_type"] == "music"]
        gs = g[g["condition_type"] == "silence"]
        if gs.empty or gm.empty:
            continue
        subj_rows.append({
            "subject_id": sid,
            "eye_state": g["eye_state"].iloc[0],
            "n_music_rounds": len(gm),
            "music_delta_ba_10_40": float(gm["delta_ba_10_40"].mean()),
            "sil_delta_ba_10_40": float(gs["delta_ba_10_40"].mean()),
            "diff_music_minus_sil_ba_10_40": float(gm["delta_ba_10_40"].mean() - gs["delta_ba_10_40"].mean()),
            "music_delta_log_ba_10_40": float(gm["delta_log_ba_10_40"].mean()),
            "sil_delta_log_ba_10_40": float(gs["delta_log_ba_10_40"].mean()),
            "diff_music_minus_sil_log_ba_10_40": float(gm["delta_log_ba_10_40"].mean() - gs["delta_log_ba_10_40"].mean()),
            "music_delta_ba_0_60": float(gm["delta_ba_0_60"].mean()),
            "sil_delta_ba_0_60": float(gs["delta_ba_0_60"].mean()),
            "diff_music_minus_sil_ba_0_60": float(gm["delta_ba_0_60"].mean() - gs["delta_ba_0_60"].mean()),
            "music_delta_alpha_rel_10_40": float(gm["delta_alpha_rel_10_40"].mean()),
            "sil_delta_alpha_rel_10_40": float(gs["delta_alpha_rel_10_40"].mean()),
            "music_delta_stai": float(gm["delta_stai"].mean()),
            "sil_delta_stai": float(gs["delta_stai"].mean()),
            "diff_music_minus_sil_stai": float(gm["delta_stai"].mean() - gs["delta_stai"].mean()),
            "mean_base_alpha_rel": float(g["base_alpha_rel"].mean()),
            "mean_base_ba": float(g["base_ba"].mean()),
        })
    df_subj = pd.DataFrame(subj_rows)
    factor_by_subj, factor_agg = factor_level_summary(df_rounds)

    # Paired Wilcoxon music vs silence (subject-level)
    from scipy.stats import wilcoxon

    wilcox_stats: dict = {}
    if len(df_subj) >= 5:
        for metric, col in [
            ("delta_log_ba_10_40", "diff_music_minus_sil_log_ba_10_40"),
            ("delta_ba_10_40", "diff_music_minus_sil_ba_10_40"),
            ("delta_stai", "diff_music_minus_sil_stai"),
        ]:
            diffs = df_subj[col].to_numpy(dtype=float)
            try:
                stat, p = wilcoxon(diffs)
                wilcox_stats[metric] = {
                    "n": int(len(diffs)),
                    "median_diff_music_minus_sil": float(np.median(diffs)),
                    "mean_diff_music_minus_sil": float(np.mean(diffs)),
                    "wilcoxon_stat": float(stat),
                    "p_value": float(p),
                    "n_music_lower": int(np.sum(diffs < 0)),
                }
            except ValueError as exc:
                wilcox_stats[metric] = {"error": str(exc)}

    # Save CSVs & JSON
    df_rounds.to_csv(OUT_DIR / "round_level_metrics.csv", index=False)
    df_subj.to_csv(OUT_DIR / "subject_music_vs_silence.csv", index=False)
    df_tc.to_csv(OUT_DIR / "stimulus_timecourse_10s.csv", index=False)
    factor_by_subj.to_csv(OUT_DIR / "factor_by_subject.csv", index=False)
    factor_agg.to_csv(OUT_DIR / "factor_level_summary.csv", index=False)

    valid_corr = df_rounds.dropna(subset=["delta_ba_10_40", "delta_log_ba_10_40", "delta_stai"])
    r_ba_stai = float(np.corrcoef(valid_corr["delta_ba_10_40"], valid_corr["delta_stai"])[0, 1]) if len(valid_corr) >= 3 else float("nan")
    r_logba_stai = float(np.corrcoef(valid_corr["delta_log_ba_10_40"], valid_corr["delta_stai"])[0, 1]) if len(valid_corr) >= 3 else float("nan")

    summary_json = {
        "n_subjects": len(run_infos),
        "n_rounds": len(df_rounds),
        "caveats": [
            "S09 会话标签已强制改写为 S09 排班（M2/SIL/M9/M4）；实际采集时播放的是 S01 曲序（M1/SIL/M3/M2）。条件码归因请谨慎。",
            "S07、S08 尚未采集。",
        ],
        "runs": [{k: v for k, v in info.items() if not k.startswith("psd_")} for info in run_infos],
        "subject_music_vs_silence": subj_rows,
        "wilcoxon_music_vs_silence": wilcox_stats,
        "objective_subjective_corr": {
            "n_rounds": int(len(valid_corr)),
            "r_delta_ba_vs_delta_stai": r_ba_stai,
            "r_delta_log_ba_vs_delta_stai": r_logba_stai,
        },
        "by_condition": df_rounds.groupby(["slot_id", "condition_code", "condition_type"], as_index=False)[
            ["delta_ba_10_40", "delta_log_ba_10_40", "delta_ba_0_60", "delta_alpha_rel_10_40", "delta_stai"]
        ].mean().to_dict(orient="records"),
        "factor_level_summary": factor_agg.to_dict(orient="records"),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8")

    out_png = OUT_DIR / "l9_pilot_overview.png"
    make_figure(df_rounds, df_subj, df_tc, run_infos, out_png)

    # Print readable tables to stdout
    print("=== RUN QC SUMMARY ===")
    for info in run_infos:
        print(
            f"  {info['subject_id']} (slot={info['schedule_slot_actual']}, eye={info['eye_state']}): "
            f"fs={info['fs_effective_hz']} Hz, dur={info['duration_sec']}s, "
            f"BE_swap={info['endian_swapped_le_to_be']}, good_ch={info['qc']['good_channels']}/16, "
            f"med_SNR={info['qc']['median_snr_db']:.1f} dB, spike={info['qc']['mean_spike_pct']:.3f}%"
        )

    print("\n=== ROUND-LEVEL RESULTS (10-40s PRIMARY WINDOW & 0-60s FULL) ===")
    cols = [
        "subject_id", "round_index", "slot_id", "condition_code",
        "base_ba", "stim10_40_ba", "delta_ba_10_40", "delta_log_ba_10_40",
        "delta_ba_0_60", "delta_alpha_rel_10_40", "stai_pre", "stai_post", "delta_stai",
    ]
    print(df_rounds[cols].to_string(index=False, float_format=lambda v: f"{v:+.3f}" if abs(v) < 10 else f"{v:.1f}"))

    print("\n=== SUBJECT-LEVEL PAIRED: MUSIC MEAN vs SILENCE ===")
    print(df_subj[[
        "subject_id", "eye_state", "mean_base_alpha_rel",
        "music_delta_ba_10_40", "sil_delta_ba_10_40", "diff_music_minus_sil_ba_10_40",
        "music_delta_log_ba_10_40", "sil_delta_log_ba_10_40", "diff_music_minus_sil_log_ba_10_40",
        "music_delta_stai", "sil_delta_stai", "diff_music_minus_sil_stai",
    ]].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    if wilcox_stats:
        print("\n=== WILCOXON MUSIC − SILENCE (subject-level) ===")
        for metric, st in wilcox_stats.items():
            print(f"  {metric}: {st}")

    print("\n=== CONDITION-LEVEL MEAN ===")
    cond_df = df_rounds.groupby(["slot_id", "condition_code", "condition_type"], as_index=False)[
        ["delta_ba_10_40", "delta_log_ba_10_40", "delta_ba_0_60", "delta_alpha_rel_10_40", "delta_stai"]
    ].mean()
    print(cond_df.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    print("\n=== FACTOR-LEVEL (within-subject centered) ===")
    print(factor_agg.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    print(f"\n=== OBJECTIVE-SUBJECTIVE CORRELATION (n={len(valid_corr)} rounds) ===")
    print(f"  r(delta_ba_10_40, delta_stai)     = {r_ba_stai:+.3f}")
    print(f"  r(delta_log_ba_10_40, delta_stai) = {r_logba_stai:+.3f}")
    print(f"\nSaved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
