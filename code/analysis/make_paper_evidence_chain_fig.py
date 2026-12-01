"""论文图 1：研究结构总览。

设计原则（不套用他人版式）：
- 这篇论文的结构本身是「收敛」和「时间」：30→5、54→9，以及一次试次的先后。
- 因此图只做两件事：上行用字号表达收敛，下行用一条线表达时间。
- 不用信息卡、不用斜面点云、不用图标。颜色只标「留下的结果」和「静默」。

输出：
  materials/论文/figures/fig_evidence_chain.svg
  materials/论文/figures/zzz/fig_evidence_chain_preview.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "materials" / "论文" / "figures"
ZZZ = OUT_DIR / "zzz"
OUT_SVG = OUT_DIR / "fig_evidence_chain.svg"
OUT_PNG = ZZZ / "fig_evidence_chain_preview.png"

INK = "#1A1A1A"
GRAY = "#8B9099"
HAIR = "#D5D8DE"
ACCENT = "#1F6A72"  # 留下的结果
SILENCE = "#8C6A3D"  # 静默，唯一对照色


def configure_font() -> None:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    cjk = [f for f in ("PingFang SC", "Songti SC", "Heiti SC", "Arial Unicode MS") if f in installed]
    plt.rcParams["font.sans-serif"] = cjk + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["svg.fonttype"] = "none"
    for p in ("/System/Library/Fonts/PingFang.ttc",):
        if Path(p).exists():
            font_manager.fontManager.addfont(p)


def arrow(ax, x0: float, x1: float, y: float) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x0, y),
            (x1, y),
            arrowstyle="-|>",
            mutation_scale=9,
            lw=0.7,
            color=HAIR,
            zorder=2,
            shrinkA=2,
            shrinkB=2,
        )
    )


def reduction(ax, cx: float, y: float, left: str, right: str) -> None:
    """一组收敛：灰数字 → 强调数字。以 cx 为整组中心。"""
    ax.text(cx - 0.72, y, left, ha="center", va="center", fontsize=26, color=GRAY, zorder=3)
    arrow(ax, cx - 0.28, cx + 0.22, y)
    ax.text(cx + 0.62, y, right, ha="center", va="center", fontsize=26, color=ACCENT, zorder=3)


def main() -> None:
    configure_font()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ZZZ.mkdir(parents=True, exist_ok=True)

    if OUT_SVG.exists():
        archive = ZZZ / "fig_evidence_chain_v3_naturecopy.svg"
        if not archive.exists():
            OUT_SVG.replace(archive)

    fig, ax = plt.subplots(figsize=(11.4, 4.35), dpi=240)
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 4.35)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # —— 上行：三列收敛，靠对齐而不是框 ——
    cols = [2.05, 5.70, 9.35]
    kickers = ["标志", "刺激", "复核"]
    for x, k in zip(cols, kickers):
        ax.text(x, 3.95, k, ha="center", va="center", fontsize=9, color=GRAY, zorder=3)

    reduction(ax, cols[0], 3.28, "30", "5")
    reduction(ax, cols[1], 3.28, "54", "9")
    # 第三列不是「丢掉大部分」，而是人数 × 每曲次数
    ax.text(cols[2] - 0.55, 3.28, "9", ha="center", va="center", fontsize=26, color=INK, zorder=3)
    ax.text(cols[2] + 0.02, 3.22, "×", ha="center", va="center", fontsize=14, color=HAIR, zorder=3)
    ax.text(cols[2] + 0.55, 3.28, "3", ha="center", va="center", fontsize=26, color=ACCENT, zorder=3)

    # 留下的内容：一行字，不装进盒子
    ax.text(
        cols[0],
        2.62,
        "θ/α    α    γ/α    γ/β    β/α",
        ha="center",
        va="center",
        fontsize=9.5,
        color=ACCENT,
        zorder=3,
    )
    ax.text(
        cols[1],
        2.62,
        "T × R × B × D",
        ha="center",
        va="center",
        fontsize=10,
        color=INK,
        zorder=3,
    )
    ax.text(cols[2] - 0.42, 2.62, "音乐", ha="center", va="center", fontsize=10, color=ACCENT, zorder=3)
    ax.text(cols[2] + 0.08, 2.62, "/", ha="center", va="center", fontsize=10, color=HAIR, zorder=3)
    ax.text(cols[2] + 0.48, 2.62, "静默", ha="center", va="center", fontsize=10, color=SILENCE, zorder=3)

    # 来源小注，同一基线
    notes = [
        "FACED  n = 123\n20 种子 · 自采核对",
        "速度 · 节奏 · 音色 · 动态\n单人排序后取代表曲",
        "每人 3 曲 + 1 轮静默\n对应复现与特异性",
    ]
    for x, note in zip(cols, notes):
        ax.text(x, 2.05, note, ha="center", va="center", fontsize=7.4, color=GRAY, linespacing=1.35, zorder=3)

    # 列间只留白，加一条几乎看不见的分隔，帮助扫读
    for x in (3.85, 7.55):
        ax.plot([x, x], [1.72, 3.72], color="#EEF0F3", lw=0.6, zorder=1)

    # —— 下行：试次就是一条线 ——
    y = 1.05
    ax.plot([0.7, 10.7], [y, y], color=HAIR, lw=0.9, zorder=2, solid_capstyle="butt")

    ticks = [
        (1.7, "诱发", INK, ""),
        (5.7, "聆听或静默", ACCENT, "60 s"),
        (9.6, "评分", INK, "STAI-6"),
    ]
    for x, lab, color, sub in ticks:
        ax.plot([x, x], [y - 0.08, y + 0.08], color=color, lw=1.1, zorder=3, solid_capstyle="butt")
        ax.text(x, y + 0.32, lab, ha="center", va="center", fontsize=9, color=color, zorder=3)
        if sub:
            ax.text(x, y - 0.28, sub, ha="center", va="center", fontsize=7.2, color=GRAY, zorder=3)

    ax.text(
        5.7,
        0.28,
        "16 通道 EEG 全程连续记录，比较听前基线与开歌后的变化",
        ha="center",
        va="center",
        fontsize=7.4,
        color=GRAY,
        zorder=3,
    )

    fig.savefig(OUT_PNG, dpi=240, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    fig.savefig(OUT_SVG, format="svg", facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {OUT_SVG}")
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
