"""2026-11-25 论文图。只读本次重算和已有声学表。

输出 SVG（字体不转曲线）和同内容 PDF，供 main.tex 编译。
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_faced_screening_fig import configure_font  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "materials" / "论文" / "figures"
NEW = ROOT / "results" / "self_eeg_20261125"
AC_PATH = ROOT / "results" / "suno_acoustic_audit" / "all_108_tracks_acoustic_features.csv"

INK = "#1F2933"
TEAL = "#0F6E6E"
BLUE = "#1D4E89"
CLAY = "#B45309"
SLATE = "#94A3B8"
GRID = "#E6E8EB"
MUSIC_ORDER = ["激进流行", "轻电子", "古典钢琴", "正念冥想"]
L9_TRACK = {
    "M1": ("T2R1B1D2", "track_1"),
    "M2": ("T1R1B2D3", "track_2"),
    "M3": ("T1R1B3D1", "track_1"),
    "M4": ("T2R2B1D3", "track_2"),
    "M5": ("T2R2B2D1", "track_1"),
    "M6": ("T1R2B3D2", "track_2"),
    "M7": ("T1R3B1D1", "track_2"),
    "M8": ("T1R3B2D2", "track_1"),
    "M9": ("T2R3B3D3", "track_1"),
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


def _person_diff(frame: pd.DataFrame, col: str, music_higher_is_soothing: bool = True) -> pd.DataFrame:
    rows = []
    for subject, g in frame.groupby("subject_id"):
        music = float(g.loc[g.condition_type == "music", col].mean())
        silence = float(g.loc[g.condition_type == "silence", col].mean())
        diff = music - silence
        better = diff > 0 if music_higher_is_soothing else diff < 0
        rows.append({"subject": subject, "music": music, "silence": silence, "diff": diff, "better": better})
    return pd.DataFrame(rows).sort_values("subject")


def fig_structure() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.35))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    blocks = [
        (0.25, "实验一", "选出神经标志", "FACED 123 人\n30 个频谱标志\n自采 3 人核对方向", TEAL),
        (4.25, "实验二", "量化 54 种风格", "1 名受试者\n54 个条件\n综合分 W1", BLUE),
        (8.25, "实验三", "静默对照", "另 9 名男性\n每人 3 曲 + 1 轮静默\n刺激 60 秒", CLAY),
    ]
    for x, title, subtitle, body, color in blocks:
        ax.add_patch(plt.Rectangle((x, 1.2), 3.5, 4.5, facecolor="white", edgecolor=color, linewidth=1.4))
        ax.add_patch(plt.Rectangle((x, 4.7), 3.5, 1.0, facecolor=color, edgecolor=color))
        ax.text(x + 1.75, 5.2, title, ha="center", va="center", color="white", fontsize=12, fontweight="bold")
        ax.text(x + 1.75, 4.22, subtitle, ha="center", va="center", color=color, fontsize=9)
        ax.text(x + 1.75, 2.6, body, ha="center", va="center", color=INK, fontsize=9, linespacing=1.45)
    for x in (3.75, 7.75):
        ax.annotate(
            "",
            xy=(x + 0.45, 3.4),
            xytext=(x, 3.4),
            arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 1.2},
        )
    ax.text(
        6,
        0.48,
        "三次诱发都是游戏诱发。",
        ha="center",
        color=SLATE,
        fontsize=8,
    )
    _save(fig, "fig_study_structure")


def fig_stage1_timeline() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 1.7))
    segs = [
        (0, 5, "游戏诱发\n5 分钟", BLUE),
        (5, 0.5, "休息", SLATE),
        (5.5, 3, "音乐\n3 分钟", TEAL),
        (8.5, 1, "轮间\n60 秒", "#E8EEF2"),
    ]
    for start, width, label, color in segs:
        ax.barh(0, width, left=start, height=0.55, color=color, edgecolor="white")
        text_color = "white" if color in {BLUE, TEAL} else INK
        ax.text(start + width / 2, 0, label, ha="center", va="center", fontsize=8, color=text_color)
    ax.set_xlim(0, 9.5)
    ax.set_ylim(-0.75, 0.7)
    ax.axis("off")
    ax.text(0, -0.58, "四轮顺序固定。比较每段音乐最后 30 秒和它前面那段游戏的最后 30 秒。", fontsize=8, color=SLATE)
    _save(fig, "fig_stage1_timeline")


def fig_stage1_people() -> None:
    df = pd.read_csv(NEW / "exp1_contrasts.csv")
    metrics = [
        ("beta_alpha_dir_log", r"$\beta/\alpha$"),
        ("theta_alpha_dir_log", r"$\theta/\alpha$"),
        ("alpha_rel_dir_log", r"$\alpha_{\mathrm{rel}}$"),
        ("gamma_alpha_dir_log", r"$\gamma/\alpha$"),
        ("gamma_beta_dir_log", r"$\gamma/\beta$"),
        ("alpha_db_dir_log", r"绝对 $\alpha$"),
    ]
    colors = {"S02": TEAL, "S03": BLUE, "S04": CLAY}
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 4.9), sharex=True)
    x = np.arange(len(MUSIC_ORDER))
    for ax, (col, title) in zip(axes.ravel(), metrics):
        for subject, g in df.groupby("subject_id"):
            g = g.set_index("music").loc[MUSIC_ORDER]
            ax.plot(x, g[col], marker="o", color=colors[subject], label=subject, linewidth=1.3, markersize=4.5)
        ax.axhline(0, color=SLATE, linewidth=0.7)
        ax.set_title(title, fontsize=11, color=INK, pad=4)
        _style_ax(ax)
        ax.set_xticks(x)
        ax.set_xticklabels(["激进\n流行", "轻电子", "古典\n钢琴", "正念\n冥想"], fontsize=7.5)
    axes[0, 0].set_ylabel("方向化对数变化", fontsize=8.5)
    axes[1, 0].set_ylabel("方向化对数变化", fontsize=8.5)
    handles = [Line2D([0], [0], color=colors[s], marker="o", label=s) for s in ("S02", "S03", "S04")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04), fontsize=9)
    fig.tight_layout()
    _save(fig, "fig_stage1_three_records")


def fig_stage2_directions() -> None:
    df = pd.read_csv(NEW / "exp2_conditions.csv")
    rows = [
        (r"$\theta/\alpha$ 下降", int(df.theta_alpha_soothing.sum())),
        (r"$\beta/\alpha$ 下降", int(df.beta_alpha_soothing.sum())),
        (r"$\alpha_{\mathrm{rel}}$ 上升", int(df.alpha_rel_soothing.sum())),
        (r"$\gamma/\alpha$ 下降", int(df.gamma_alpha_soothing.sum())),
        (r"$\gamma/\beta$ 下降", int(df.gamma_beta_soothing.sum())),
        (r"绝对 $\alpha$ 上升", int(df.alpha_db_soothing.sum())),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 3.15))
    y = np.arange(len(rows))[::-1]
    vals = [n / 54 * 100 for _, n in rows]
    ax.barh(y, vals, color=TEAL, height=0.62, zorder=2)
    ax.axvline(50, color=SLATE, linestyle="--", linewidth=0.8)
    for yi, (_label, n) in zip(y, rows):
        ax.text(n / 54 * 100 + 1.3, yi, f"{n}/54", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([label for label, _n in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("54 个条件中朝该方向变化的比例（%）", fontsize=9)
    _style_ax(ax)
    fig.tight_layout()
    _save(fig, "fig_stage2_directions")


def fig_stage2_w1() -> None:
    df = pd.read_csv(NEW / "exp2_conditions.csv")
    spec = [
        ("T", ["T1", "T2"], ["慢速 60", "中速 80"]),
        ("R", ["R1", "R2", "R3"], ["低", "中", "高"]),
        ("B", ["B1", "B2", "B3"], ["暗", "中", "亮"]),
        ("D", ["D1", "D2", "D3"], ["小", "中", "大"]),
    ]
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 4, figsize=(7.5, 3.15), sharey=True)
    for ax, (fac, levels, labels) in zip(axes, spec):
        for i, lv in enumerate(levels):
            vals = df.loc[df[fac] == lv, "W1_EEG_Core4"].to_numpy()
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals, s=12, color=TEAL, alpha=0.75, zorder=3)
            ax.hlines(float(np.mean(vals)), i - 0.28, i + 0.28, color=INK, linewidth=1.3, zorder=4)
        ax.set_xticks(np.arange(len(levels)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(f"{fac}（各 {int((df[fac] == levels[0]).sum())} 个条件）", fontsize=9, color=INK)
        _style_ax(ax)
        ax.set_ylim(-3, 100)
    axes[0].set_ylabel("W1（0–100）", fontsize=9)
    fig.tight_layout()
    _save(fig, "fig_stage2_w1")


def fig_l9_people() -> None:
    prim = pd.read_csv(NEW / "exp3_rounds.csv")
    prim = prim[prim.window == "prim_10_40"]
    frame = _person_diff(prim, "theta_alpha_dir_log")
    fig, ax = plt.subplots(figsize=(6.8, 3.35))
    x = np.arange(len(frame))
    for i, row in enumerate(frame.itertuples()):
        color = TEAL if row.better else CLAY
        ax.plot([i, i], [row.silence, row.music], color=color, linewidth=1.3, zorder=2)
        ax.scatter([i], [row.silence], color=SLATE, s=26, zorder=3)
        ax.scatter([i], [row.music], color=color, s=32, zorder=3)
    n_better = int(frame.better.sum())
    ax.axhline(0, color=GRID, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(frame["subject"], fontsize=8)
    ax.set_ylabel(r"$\theta/\alpha$ 方向化对数变化", fontsize=9)
    ax.set_title(f"主窗 10–40 秒：{n_better}/9 人的音乐均值高于本人静默", loc="left", fontsize=10, color=INK)
    _style_ax(ax)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=SLATE, markersize=6, label="本人的静默"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, markersize=6, label="本人 3 首音乐的均值"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    _save(fig, "fig_l9_theta_subjects")


def fig_l9_people_counts() -> None:
    prim = pd.read_csv(NEW / "exp3_rounds.csv")
    prim = prim[prim.window == "prim_10_40"]
    rows = [
        (r"$\theta/\alpha$", "theta_alpha_dir_log", True),
        (r"$\beta/\alpha$", "beta_alpha_dir_log", True),
        (r"$\alpha_{\mathrm{rel}}$", "alpha_rel_dir_log", True),
        (r"$\gamma/\alpha$", "gamma_alpha_dir_log", True),
        (r"$\gamma/\beta$", "gamma_beta_dir_log", True),
        (r"绝对 $\alpha$", "alpha_db_dir_log", True),
        ("四项综合", "eeg_core4_dir_log", True),
        ("问卷下降", "stai_delta", False),
    ]
    labels, counts = [], []
    for label, col, higher in rows:
        frame = _person_diff(prim, col, higher)
        labels.append(label)
        counts.append(int(frame.better.sum()))
    fig, ax = plt.subplots(figsize=(6.8, 3.25))
    y = np.arange(len(labels))[::-1]
    colors = [TEAL if n >= 5 else CLAY for n in counts]
    ax.barh(y, counts, color=colors, height=0.62, zorder=2)
    ax.axvline(4.5, color=SLATE, linestyle="--", linewidth=0.8)
    for yi, n in zip(y, counts):
        ax.text(n + 0.12, yi, f"{n}/9", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 9.6)
    ax.set_xlabel("音乐均值比本人静默更朝安抚方向的人数", fontsize=9)
    _style_ax(ax)
    fig.tight_layout()
    _save(fig, "fig_l9_hit_rates")


def _song_table() -> pd.DataFrame:
    prim = pd.read_csv(NEW / "exp3_rounds.csv")
    prim = prim[(prim.window == "prim_10_40") & (prim.condition_type == "music")]
    songs = (
        prim.groupby(["slot_id", "condition_code"], as_index=False)
        .agg(core4=("eeg_core4_dir_log", "mean"), theta=("theta_alpha_dir_log", "mean"))
    )
    w1 = pd.read_csv(NEW / "exp2_conditions.csv").set_index("cond")["W1_EEG_Core4"]
    songs["w1"] = songs.condition_code.map(w1)
    ac = pd.read_csv(AC_PATH)
    bpm = []
    for slot, (cond, track) in L9_TRACK.items():
        hit = ac[(ac.cond == cond) & (ac.track_slot == track)].iloc[0]
        bpm.append({"slot_id": slot, "bpm": float(hit.bpm_tempogram_45_110)})
    songs = songs.merge(pd.DataFrame(bpm), on="slot_id")
    return songs.sort_values("slot_id")


def fig_l9_replication() -> None:
    songs = _song_table()
    rho = float(songs.core4.corr(songs.w1, method="spearman"))
    fig, ax = plt.subplots(figsize=(5.5, 4.05))
    ax.axhline(0, color=GRID, linewidth=0.8)
    ax.scatter(songs.w1, songs.core4, s=36, color=TEAL, zorder=3)
    nudge = {"M2": (2.2, -0.045), "M5": (2.2, 0.035), "M7": (2.2, -0.02)}
    for row in songs.itertuples():
        dx, dy = nudge.get(row.slot_id, (1.8, 0.012))
        ax.text(row.w1 + dx, row.core4 + dy, row.slot_id, fontsize=8, color=INK, va="center")
    ax.set_xlim(-2, 100)
    ax.set_xlabel("实验二该条件的 W1（0–100，1 名受试者）", fontsize=9)
    ax.set_ylabel("实验三 Core4（10–40 秒，3 人均值）", fontsize=9)
    ax.set_title(f"9 首歌的 Spearman ρ = {rho:.2f}", loc="left", fontsize=10, color=INK)
    _style_ax(ax)
    fig.tight_layout()
    _save(fig, "fig_l9_replication")


def fig_l9_factors() -> None:
    prim = pd.read_csv(NEW / "exp3_rounds.csv")
    music = prim[(prim.window == "prim_10_40") & (prim.condition_type == "music")].copy()
    music["centered"] = music.eeg_core4_dir_log - music.groupby("subject_id").eeg_core4_dir_log.transform("mean")
    names = {
        "T1": "慢速", "T2": "中速",
        "R1": "低", "R2": "中", "R3": "高",
        "B1": "暗", "B2": "中", "B3": "亮",
        "D1": "小", "D2": "中", "D3": "大",
    }
    fig, axes = plt.subplots(1, 4, figsize=(7.5, 3.05), sharey=False)
    for ax, fac in zip(axes, ["T", "R", "B", "D"]):
        levels = sorted(music[fac].unique())
        means, labels = [], []
        for i, lv in enumerate(levels):
            g = music[music[fac] == lv]
            means.append(float(g.centered.mean()))
            labels.append(f"{names[lv]}\n{g.slot_id.nunique()} 首")
            jitter = np.linspace(-0.12, 0.12, len(g))
            ax.scatter(np.full(len(g), i) + jitter, g.centered, s=14, color=TEAL, alpha=0.8, zorder=3)
        for i, mean in enumerate(means):
            ax.hlines(mean, i - 0.28, i + 0.28, color=INK, linewidth=1.4, zorder=4)
        ax.axhline(0, color=SLATE, linewidth=0.7)
        ax.set_xticks(np.arange(len(levels)))
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_title(fac, fontsize=11, color=INK)
        _style_ax(ax)
    axes[0].set_ylabel("被试内去均值后的 Core4", fontsize=8)
    fig.tight_layout()
    _save(fig, "fig_l9_factors")


def fig_l9_bpm() -> None:
    songs = _song_table()
    rho = float(songs.bpm.corr(songs.core4, method="spearman"))
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    colors = [BLUE if str(c).startswith("T2") else TEAL for c in songs.condition_code]
    ax.scatter(songs.bpm, songs.core4, c=colors, s=42, zorder=3)
    ax.axhline(0, color=GRID, linewidth=0.8)
    for row in songs.itertuples():
        ax.text(row.bpm + 0.35, row.core4, row.slot_id, fontsize=8, color=INK)
    ax.set_xlabel("实测 BPM（tempogram）", fontsize=9)
    ax.set_ylabel("实验三 Core4（3 人均值）", fontsize=9)
    ax.set_title(f"9 首歌。Spearman ρ = {rho:.2f}", loc="left", fontsize=10, color=INK)
    _style_ax(ax)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, label="目标 60 BPM"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, label="目标 80 BPM"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.18, 1.0))
    fig.tight_layout()
    _save(fig, "fig_l9_bpm")


def main() -> None:
    configure_font()
    plt.rcParams["font.size"] = 10
    fig_structure()
    fig_stage1_timeline()
    fig_stage1_people()
    fig_stage2_directions()
    fig_stage2_w1()
    fig_l9_people_counts()
    fig_l9_people()
    fig_l9_replication()
    fig_l9_factors()
    fig_l9_bpm()
    print("wrote figures to", OUT)


if __name__ == "__main__":
    main()
