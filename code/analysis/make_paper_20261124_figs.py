"""论文配图：只读本地最新结果，输出 SVG 与同内容 PDF。

数据：
- results/cross_experiment/stage1_recomputed_markers.csv
- results/exp2_analysis/exp2_all_conditions_recomputed.csv
- results/l9_full_analysis/rounds_*.csv
- results/l9_full_analysis/factor_effects_prim_10_40.csv
- results/l9_full_analysis/l9_acoustic_vs_eeg_ranking.csv
- results/l9_full_analysis/marker_hit_rates_prim_10_40.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "materials" / "论文" / "figures"
sys.path.insert(0, str(ROOT / "code" / "analysis"))

from make_faced_screening_fig import (  # noqa: E402
    configure_font,
    draw_direction_fig,
    draw_stability_fig,
    load_whole_summary,
)

INK = "#1F2933"
TEAL = "#0F6E6E"
CLAY = "#B45309"
SLATE = "#94A3B8"
GRID = "#E6E8EB"
MUSIC_ORDER = ["pop", "lofi", "classical", "meditation"]
MUSIC_CN = {
    "pop": "激进流行",
    "lofi": "轻电子",
    "classical": "古典钢琴",
    "meditation": "正念冥想",
}


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_structure() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.15))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    blocks = [
        (0.3, "实验一", "频谱标志筛选", "FACED 123 人\n30 个频谱标志\n自采 3 份核对", TEAL),
        (4.2, "实验二", "四因素全因子", "54 个参数组合\n脑电综合分 W1\n听后段中位 115 秒", "#1D4E89"),
        (8.1, "实验三", "短时聆听对照", "9 人 × 3 曲\n每人 1 轮静默\n刺激 60 秒", CLAY),
    ]
    for x, title, subtitle, body, color in blocks:
        ax.add_patch(
            plt.Rectangle((x, 1.15), 3.5, 4.35, facecolor="white", edgecolor=color, linewidth=1.4)
        )
        ax.add_patch(plt.Rectangle((x, 4.55), 3.5, 0.95, facecolor=color, edgecolor=color))
        ax.text(x + 1.75, 5.02, title, ha="center", va="center", color="white", fontsize=12, fontweight="bold")
        ax.text(x + 1.75, 4.15, subtitle, ha="center", va="center", color=color, fontsize=9)
        ax.text(x + 1.75, 2.55, body, ha="center", va="center", color=INK, fontsize=9, linespacing=1.45)
    for x in (3.8, 7.7):
        ax.annotate("", xy=(x + 0.35, 3.3), xytext=(x, 3.3), arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 1.2})
    ax.text(6, 0.45, "三项实验都记录诱发后的脑电。等长静默设在实验三。时长各自独立。", ha="center", color=SLATE, fontsize=8.5)
    _save(fig, "fig_study_structure")


def fig_stage1_timeline() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 1.55))
    segs = [
        (0, 5, "游戏诱发\n5 分钟", "#1D4E89"),
        (5, 0.5, "休息\n30 秒", SLATE),
        (5.5, 3, "音乐\n3 分钟", TEAL),
        (8.5, 1, "轮间\n60 秒", "#E8EEF2"),
    ]
    for start, width, label, color in segs:
        ax.barh(0, width, left=start, height=0.55, color=color, edgecolor="white")
        if width < 1:
            ax.text(start + width / 2, 0.48, "休息 30 秒", ha="center", va="bottom", fontsize=7.5, color=INK)
        else:
            ax.text(start + width / 2, 0, label, ha="center", va="center", fontsize=8, color="white" if color != "#E8EEF2" else INK)
    ax.set_xlim(0, 9.5)
    ax.set_ylim(-0.7, 0.85)
    ax.axis("off")
    ax.text(0, -0.55, "16 通道全程连续记录。每段音乐与紧邻的游戏段相减。", fontsize=8, color=SLATE)
    _save(fig, "fig_stage1_timeline")


def fig_stage1_people() -> None:
    df = pd.read_csv(ROOT / "results" / "cross_experiment" / "stage1_five_markers.csv")
    metrics = [
        ("delta_beta_alpha", r"$\Delta\beta/\alpha$"),
        ("delta_theta_alpha", r"$\Delta\theta/\alpha$"),
        ("delta_alpha_rel", r"$\Delta\alpha_{\mathrm{rel}}$"),
        ("delta_gamma_alpha", r"$\Delta\gamma/\alpha$"),
        ("delta_gamma_beta", r"$\Delta\gamma/\beta$"),
    ]
    colors = {"S02": TEAL, "S03": "#1D4E89", "S04": CLAY}
    short = {
        "pop": "激进\n流行",
        "lofi": "轻\n电子",
        "classical": "古典\n钢琴",
        "meditation": "正念\n冥想",
    }
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.8), sharex=True)
    flat = list(axes.ravel())
    x = np.arange(len(MUSIC_ORDER))
    for ax, (col, title) in zip(flat, metrics):
        for subject, g in df.groupby("subject"):
            g = g.set_index("music").loc[MUSIC_ORDER]
            ax.plot(x, g[col], marker="o", color=colors[subject], label=subject, linewidth=1.3, markersize=4.5)
        ax.axhline(0, color=SLATE, linewidth=0.7)
        ax.set_title(title, fontsize=11, color=INK)
        _style_ax(ax)
        ax.set_xticks(x)
        ax.set_xticklabels([short[m] for m in MUSIC_ORDER], fontsize=7.5)
    for ax in (axes[0, 0], axes[0, 1]):
        ax.tick_params(labelbottom=False)
    flat[0].set_ylabel("音乐 − 前段游戏", fontsize=9)
    flat[3].set_ylabel("音乐 − 前段游戏", fontsize=9)
    flat[5].axis("off")
    handles = [Line2D([0], [0], color=colors[s], marker="o", label=s) for s in ("S02", "S03", "S04")]
    flat[5].legend(handles=handles, loc="center", frameon=False, fontsize=10)
    fig.tight_layout()
    _save(fig, "fig_stage1_three_records")


def fig_stage2_directions() -> None:
    df = pd.read_csv(ROOT / "results" / "exp2_analysis" / "exp2_all_conditions_recomputed.csv")
    rows = [
        (r"$\beta/\alpha$ 下降", int(df.beta_alpha_soothing.sum())),
        (r"$\theta/\alpha$ 下降", int(df.theta_alpha_soothing.sum())),
        (r"$\alpha_{\mathrm{rel}}$ 上升", int(df.alpha_rel_soothing.sum())),
        (r"$\gamma/\alpha$ 下降", int(df.gamma_alpha_soothing.sum())),
        (r"$\gamma/\beta$ 下降", int(df.gamma_beta_soothing.sum())),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    y = np.arange(len(rows))[::-1]
    vals = [n / 54 * 100 for _, n in rows]
    ax.barh(y, vals, color=TEAL, height=0.62, zorder=2)
    ax.axvline(50, color=SLATE, linestyle="--", linewidth=0.8)
    for yi, (label, n) in zip(y, rows):
        ax.text(n / 54 * 100 + 1.2, yi, f"{n}/54", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 78)
    ax.set_xlabel("54 个条件中朝 FACED 安抚方向变化的比例（%）", fontsize=9)
    _style_ax(ax)
    ax.set_title("54 个条件朝筛选方向变化的比例。虚线为 50%。", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    _save(fig, "fig_stage2_directions")


def fig_stage2_w1() -> None:
    df = pd.read_csv(ROOT / "results" / "exp2_analysis" / "exp2_all_conditions_recomputed.csv")
    spec = [
        ("T", ["T1", "T2"], ["慢速 60", "中速 80"]),
        ("R", ["R1", "R2", "R3"], ["低", "中", "高"]),
        ("B", ["B1", "B2", "B3"], ["暗", "中", "亮"]),
        ("D", ["D1", "D2", "D3"], ["小", "中", "大"]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.7), sharey=True)
    for ax, (fac, levels, labels) in zip(axes, spec):
        means = [df.loc[df[fac] == lv, "W1_EEG_Core4"].mean() for lv in levels]
        ns = [int((df[fac] == lv).sum()) for lv in levels]
        ax.bar(np.arange(len(levels)), means, color=TEAL, width=0.72, zorder=2)
        for i, (m, n) in enumerate(zip(means, ns)):
            ax.text(i, m + 0.4, f"{m:.1f}\nn={n}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_xticks(np.arange(len(levels)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(fac, fontsize=11, color=INK)
        _style_ax(ax)
        ax.set_ylim(0, 24)
    axes[0].set_ylabel("W1 均值（0–100）", fontsize=9)
    fig.suptitle("实验二 W1 的水平均值", fontsize=11, color=INK, y=1.02)
    fig.tight_layout()
    _save(fig, "fig_stage2_w1")


def _subject_means(path: Path, col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    rows = []
    for subject, g in df.groupby("subject_id"):
        music = g.loc[g.condition_type == "music", col].mean()
        silence = g.loc[g.condition_type == "silence", col].mean()
        rows.append({"subject": subject, "music": music, "silence": silence, "diff": music - silence})
    return pd.DataFrame(rows).sort_values("subject")


def fig_l9_theta() -> None:
    prim = _subject_means(ROOT / "results/l9_full_analysis/rounds_prim_10_40.csv", "theta_alpha_dir_log")
    late = _subject_means(ROOT / "results/l9_full_analysis/rounds_late_30_60.csv", "theta_alpha_dir_log")
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.2), sharey=True)
    for ax, frame, title in (
        (axes[0], prim, "主窗 10–40 秒"),
        (axes[1], late, "后半段 30–60 秒"),
    ):
        x = np.arange(len(frame))
        for i, row in enumerate(frame.itertuples()):
            color = TEAL if row.diff > 0 else CLAY
            ax.plot([i, i], [row.silence, row.music], color=color, linewidth=1.2, zorder=2)
            ax.scatter([i], [row.silence], color=SLATE, s=22, zorder=3)
            ax.scatter([i], [row.music], color=color, s=28, zorder=3)
        n_better = int((frame["diff"] > 0).sum())
        ax.axhline(0, color=GRID, linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(frame["subject"], fontsize=8)
        ax.set_title(f"{title}：{n_better}/9 人音乐更高", fontsize=10, color=INK)
        _style_ax(ax)
    axes[0].set_ylabel(r"$\theta/\alpha$ 方向化对数变化（>0 为下降）", fontsize=8.5)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=SLATE, label="本人的静默轮"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, label="本人 3 首音乐的均值"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.08), fontsize=8.5)
    fig.tight_layout()
    _save(fig, "fig_l9_theta_subjects")


def fig_l9_hits() -> None:
    df = pd.read_csv(ROOT / "results/l9_full_analysis/marker_hit_rates_prim_10_40.csv")
    order = ["theta/alpha", "alpha_rel", "beta/alpha", "gamma/alpha", "gamma/beta"]
    labels = [r"$\theta/\alpha\downarrow$", r"$\alpha_{rel}\uparrow$", r"$\beta/\alpha\downarrow$", r"$\gamma/\alpha\downarrow$", r"$\gamma/\beta\downarrow$"]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    x = np.arange(len(order))
    music, silence = [], []
    for marker in order:
        m = df[(df.marker == marker) & (df.condition_type == "music")].iloc[0]
        s = df[(df.marker == marker) & (df.condition_type == "silence")].iloc[0]
        music.append(m.hit_rate * 100)
        silence.append(s.hit_rate * 100)
    ax.bar(x - 0.18, music, width=0.36, color=TEAL, label="音乐轮 n=27", zorder=2)
    ax.bar(x + 0.18, silence, width=0.36, color=SLATE, label="静默轮 n=9", zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("朝安抚方向的轮次比例（%）", fontsize=9)
    ax.set_title("实验三主窗 10–40 秒。轮次来自 9 名受试者。", loc="left", fontsize=10, color=INK)
    _style_ax(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    _save(fig, "fig_l9_hit_rates")


def fig_l9_replication() -> None:
    exp = pd.read_csv(ROOT / "results/exp2_analysis/exp2_all_conditions_recomputed.csv").set_index("cond")
    ac = pd.read_csv(ROOT / "results/l9_full_analysis/l9_acoustic_vs_eeg_ranking.csv")
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.axhline(0, color=GRID, linewidth=0.8)
    ax.scatter(ac.exp2_W1, ac.eeg_core4_dir_log, s=36, color=TEAL, zorder=3)
    for row in ac.itertuples():
        ax.text(row.exp2_W1 + 1.2, row.eeg_core4_dir_log, row.slot_id, fontsize=8, color=INK)
    # silence reference from track summary is not in this file; drawn from known column only
    ax.set_xlabel("阶段二 W1（0–100，54 条件里的该条件）", fontsize=9)
    ax.set_ylabel("实验三 Core4（10–40 秒，3 人次均值）", fontsize=9)
    ax.set_title("9 首的秩相关 ρ = 0.72。曲目之间共用受试者。", loc="left", fontsize=10, color=INK)
    _style_ax(ax)
    fig.tight_layout()
    _ = exp
    _save(fig, "fig_l9_replication")


def fig_l9_factors() -> None:
    df = pd.read_csv(ROOT / "results/l9_full_analysis/factor_effects_prim_10_40.csv")
    names = {
        "T1": "慢速", "T2": "中速",
        "R1": "低", "R2": "中", "R3": "高",
        "B1": "暗", "B2": "中", "B3": "亮",
        "D1": "小", "D2": "中", "D3": "大",
    }
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.8), sharey=False)
    for ax, fac in zip(axes, ["T", "R", "B", "D"]):
        sub = df[df.factor == fac].iloc[::-1]
        y = np.arange(len(sub))
        vals = sub.centered_eeg_core4_dir_log.to_numpy()
        colors = [TEAL if v > 0 else CLAY for v in vals]
        ax.barh(y, vals, color=colors, height=0.62, zorder=2)
        for yi, v in zip(y, vals):
            ax.text(v + (0.02 if v >= 0 else -0.02), yi, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=7, color=INK)
        ax.axvline(0, color=INK, linewidth=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{names[lv]} {lv}\n{int(n)}次 / {int(p)}人" for lv, n, p in zip(sub.level, sub.n_obs, sub.n_subjects)], fontsize=7)
        ax.set_title(fac, fontsize=11, color=INK)
        ax.set_xlim(-0.36, 0.36)
        _style_ax(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.grid(axis="y", visible=False)
    axes[0].set_xlabel("")
    fig.suptitle("被试内去均值后的 Core4。同一人贡献多次。", fontsize=11, color=INK, y=1.03)
    fig.tight_layout()
    _save(fig, "fig_l9_factors")


def fig_l9_bpm() -> None:
    ac = pd.read_csv(ROOT / "results/l9_full_analysis/l9_acoustic_vs_eeg_ranking.csv")
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    colors = ["#1D4E89" if str(c).startswith("T2") else TEAL for c in ac.cond]
    ax.scatter(ac.bpm, ac.eeg_core4_dir_log, c=colors, s=42, zorder=3)
    ax.axhline(0, color=GRID, linewidth=0.8)
    for row in ac.itertuples():
        ax.text(row.bpm + 0.35, row.eeg_core4_dir_log, row.slot_id, fontsize=8, color=INK)
    ax.set_xlabel("实测 BPM", fontsize=9)
    ax.set_ylabel("实验三 Core4", fontsize=9)
    ax.set_title("9 首歌。Pearson r = 0.76，Spearman ρ = 0.70。", loc="left", fontsize=10, color=INK)
    _style_ax(ax)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, label="目标 60 BPM"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#1D4E89", label="目标 80 BPM"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, "fig_l9_bpm")


def main() -> None:
    configure_font()
    plt.rcParams["font.size"] = 10
    data = load_whole_summary()
    draw_direction_fig(data)
    draw_stability_fig(data)
    fig_structure()
    fig_stage1_timeline()
    fig_stage1_people()
    fig_stage2_directions()
    fig_stage2_w1()
    fig_l9_hits()
    fig_l9_theta()
    fig_l9_replication()
    fig_l9_factors()
    fig_l9_bpm()
    print("wrote figures to", OUT)


if __name__ == "__main__":
    main()
