"""仅用两份 Useful Results 重算阶段一指标，并重画论文相关图。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "analysis"))

from stage1_data import (  # noqa: E402
    FS,
    STAGE1_CHANNELS,
    STAGE1_FILES,
    STAGE1_MUSIC,
    STAGE1_MUSIC_CN,
    WINDOW_SAMPLES,
)

OUT_FIG = PROJECT_ROOT / "docs" / "论文稿件" / "LaTeX" / "figures"
OUT_DATA = PROJECT_ROOT / "docs" / "数据分析报告" / "阶段一" / "阶段一_两被试_神经标志"
BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}


def setup_font() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": [
                "PingFang SC",
                "Heiti SC",
                "Arial Unicode MS",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "#F7F3EA",
            "axes.grid": True,
            "grid.alpha": 0.28,
        }
    )


def find_positive_segments(labels: np.ndarray) -> tuple[tuple[int, int], ...]:
    active = np.asarray(labels) == 1
    changes = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return tuple(zip(starts.tolist(), ends.tolist(), strict=True))


def select_late(data: np.ndarray) -> np.ndarray:
    if len(data) < WINDOW_SAMPLES:
        raise ValueError(f"不足 30 秒：{len(data)/FS:.1f}")
    return np.asarray(data[-WINDOW_SAMPLES:], dtype=np.float64)


def compute_markers(data: np.ndarray) -> dict[str, float]:
    centered = data - np.mean(data, axis=0, keepdims=True)
    freqs, psd = welch(
        centered,
        fs=FS,
        nperseg=FS * 2,
        noverlap=FS,
        axis=0,
        detrend="constant",
        scaling="density",
    )
    powers = {}
    for name, (low, high) in BANDS.items():
        mask = (freqs >= low) & (freqs < high)
        powers[name] = float(np.mean(np.trapz(psd[mask], freqs[mask], axis=0)))
    eps = np.finfo(float).tiny
    alpha = max(powers["alpha"], eps)
    return {
        "beta_alpha": powers["beta"] / alpha,
        "theta_alpha": powers["theta"] / alpha,
        "alpha_log": float(np.log10(alpha)),
    }


def load_pairs() -> pd.DataFrame:
    rows = []
    for subject, path in STAGE1_FILES:
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, usecols=["label", *STAGE1_CHANNELS])
        segments = find_positive_segments(frame["label"].to_numpy())
        if len(segments) < 8:
            raise ValueError(f"{subject} 段数不足: {len(segments)}")
        eeg = frame.loc[:, STAGE1_CHANNELS].to_numpy(dtype=np.float64)
        for index, music in enumerate(STAGE1_MUSIC):
            pre = compute_markers(select_late(eeg[slice(*segments[index * 2])]))
            post = compute_markers(select_late(eeg[slice(*segments[index * 2 + 1])]))
            rows.append(
                {
                    "subject": subject,
                    "music": music,
                    "music_cn": STAGE1_MUSIC_CN[music],
                    "beta_alpha_pre": pre["beta_alpha"],
                    "beta_alpha_post": post["beta_alpha"],
                    "theta_alpha_pre": pre["theta_alpha"],
                    "theta_alpha_post": post["theta_alpha"],
                    "alpha_log_pre": pre["alpha_log"],
                    "alpha_log_post": post["alpha_log"],
                    "delta_beta_alpha": post["beta_alpha"] - pre["beta_alpha"],
                    "delta_theta_alpha": post["theta_alpha"] - pre["theta_alpha"],
                    "delta_alpha_log": post["alpha_log"] - pre["alpha_log"],
                }
            )
    return pd.DataFrame(rows)


def summarize_by_music(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n_subj = pairs["subject"].nunique()
    for music, subset in pairs.groupby("music", sort=False):
        dba = subset["delta_beta_alpha"]
        dta = subset["delta_theta_alpha"]
        dal = subset["delta_alpha_log"]
        relax = (
            (dba < 0) & (dta > 0) & (dal > 0)
        )
        rows.append(
            {
                "music": music,
                "music_cn": STAGE1_MUSIC_CN[str(music)],
                "n": int(len(subset)),
                "mean_delta_beta_alpha": float(dba.mean()),
                "n_beta_down": int((dba < 0).sum()),
                "mean_delta_theta_alpha": float(dta.mean()),
                "n_theta_up": int((dta > 0).sum()),
                "mean_delta_alpha_log": float(dal.mean()),
                "n_alpha_up": int((dal > 0).sum()),
                "n_relax_pattern": int(relax.sum()),
                "n_subjects": n_subj,
            }
        )
    return pd.DataFrame(rows)


def plot_marker_deltas(pairs: pd.DataFrame, path: Path) -> None:
    """Δβ/α 与 Δα_log 按音乐分组。"""
    setup_font()
    musics = list(STAGE1_MUSIC)
    x = np.arange(len(musics))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharex=True)
    specs = [
        ("delta_beta_alpha", r"$\Delta\beta/\alpha$", "#1B365D"),
        ("delta_alpha_log", r"$\Delta\alpha_{\log}$", "#3D6B5A"),
    ]
    subjects = list(pairs["subject"].unique())
    markers = ["o", "s", "^", "D"]
    for ax, (col, title, color) in zip(axes, specs, strict=True):
        means = [pairs.loc[pairs.music == m, col].mean() for m in musics]
        ax.bar(x, means, color=color, alpha=0.55, width=0.55, label="均值")
        for i, sid in enumerate(subjects):
            ys = [
                float(pairs.loc[(pairs.subject == sid) & (pairs.music == m), col].iloc[0])
                for m in musics
            ]
            ax.plot(
                x,
                ys,
                marker=markers[i % len(markers)],
                linewidth=1.5,
                label=sid,
            )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x, [STAGE1_MUSIC_CN[m] for m in musics])
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("自采实验1（两份）：音乐相对诱发的指标变化", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_three_markers_trend(pairs: pd.DataFrame, path: Path) -> None:
    setup_font()
    musics = list(STAGE1_MUSIC)
    x = np.arange(len(musics))
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), sharex=True)
    cols = [
        ("delta_beta_alpha", r"$\Delta\beta/\alpha$", "#1B365D"),
        ("delta_theta_alpha", r"$\Delta\theta/\alpha$", "#A65D2E"),
        ("delta_alpha_log", r"$\Delta\alpha_{\log}$", "#3D6B5A"),
    ]
    subjects = list(pairs["subject"].unique())
    for ax, (col, title, color) in zip(axes, cols, strict=True):
        means = [pairs.loc[pairs.music == m, col].mean() for m in musics]
        ax.plot(x, means, color=color, marker="o", linewidth=2.5, label="均值", zorder=3)
        for sid in subjects:
            ys = [
                float(pairs.loc[(pairs.subject == sid) & (pairs.music == m), col].iloc[0])
                for m in musics
            ]
            ax.plot(x, ys, marker="o", linewidth=1.2, alpha=0.75, label=sid)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x, [STAGE1_MUSIC_CN[m] for m in musics], rotation=15)
        ax.set_title(title)
        ax.legend(fontsize=7)
    fig.suptitle("阶段一（两份自采）：三指标 Δ 趋势", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_markers_bars(summary: pd.DataFrame, path: Path) -> None:
    setup_font()
    musics = summary["music_cn"].tolist()
    x = np.arange(len(musics))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    ax.bar(x - w, summary["mean_delta_beta_alpha"], width=w, label=r"均值$\Delta\beta/\alpha$", color="#1B365D")
    ax.bar(x, summary["mean_delta_theta_alpha"], width=w, label=r"均值$\Delta\theta/\alpha$", color="#A65D2E")
    ax.bar(x + w, summary["mean_delta_alpha_log"], width=w, label=r"均值$\Delta\alpha_{\log}$", color="#3D6B5A")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, musics)
    ax.set_title("阶段一（两份自采）三神经指标均值柱状对比")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_subject_stages(pairs: pd.DataFrame, out_dir: Path) -> None:
    """每位被试八段：诱发/音乐绝对值折线。"""
    setup_font()
    for subject in pairs["subject"].unique():
        sub = pairs[pairs["subject"] == subject]
        # build stage sequence
        labels = []
        ba, ta, al = [], [], []
        for _, row in sub.iterrows():
            labels.append(f"诱发-{row['music_cn']}")
            ba.append(row["beta_alpha_pre"])
            ta.append(row["theta_alpha_pre"])
            al.append(row["alpha_log_pre"])
            labels.append(row["music_cn"])
            ba.append(row["beta_alpha_post"])
            ta.append(row["theta_alpha_post"])
            al.append(row["alpha_log_post"])
        x = np.arange(len(labels))
        fig, axes = plt.subplots(3, 1, figsize=(9, 6.2), sharex=True)
        for ax, vals, title, color in zip(
            axes,
            [ba, ta, al],
            [r"$\beta/\alpha$", r"$\theta/\alpha$", r"$\alpha_{\log}$"],
            ["#1B365D", "#A65D2E", "#3D6B5A"],
            strict=True,
        ):
            ax.plot(x, vals, marker="o", color=color, linewidth=2)
            ax.set_ylabel(title)
            ax.grid(True, alpha=0.3)
        axes[-1].set_xticks(x, labels, rotation=30, ha="right")
        fig.suptitle(f"自采 {subject} 阶段神经指标", y=0.98)
        fig.tight_layout()
        fig.savefig(out_dir / f"self_{subject}_stage_markers.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def latex_table_rows(summary: pd.DataFrame) -> str:
    n = int(summary["n_subjects"].iloc[0])
    lines = []
    for _, row in summary.iterrows():
        lines.append(
            f"{row['music_cn']} & ${row['mean_delta_beta_alpha']:+.2f}$ & "
            f"${int(row['n_beta_down'])}/{n}$ & "
            f"${row['mean_delta_theta_alpha']:+.2f}$ & "
            f"${int(row['n_theta_up'])}/{n}$ & "
            f"${row['mean_delta_alpha_log']:+.2f}$ & "
            f"${int(row['n_relax_pattern'])}/{n}$ \\\\"
        )
    return "\n".join(lines)


def main() -> None:
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs()
    summary = summarize_by_music(pairs)
    pairs.to_csv(OUT_DATA / "paired_marker_deltas.csv", index=False)
    summary.to_csv(OUT_DATA / "marker_summary_by_music.csv", index=False)

    plot_marker_deltas(pairs, OUT_FIG / "fig_marker_deltas.png")
    plot_three_markers_trend(pairs, OUT_FIG / "fig_stage1_three_markers_trend.png")
    plot_markers_bars(summary, OUT_FIG / "fig_stage1_markers_bars.png")
    plot_subject_stages(pairs, OUT_FIG)

    meta = {
        "subjects": [sid for sid, _ in STAGE1_FILES],
        "files": [str(path.name) for _, path in STAGE1_FILES],
        "n_pairs": int(len(pairs)),
        "bands_hz": BANDS,
        "latex_table_rows": latex_table_rows(summary),
        "by_music": summary.to_dict(orient="records"),
    }
    (OUT_DATA / "marker_summary.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print("figures ->", OUT_FIG)


if __name__ == "__main__":
    main()
