"""阶段一实验流程：单轮试次时间轴（出版级 SVG）。

参考 EEG/音乐论文常用写法：短正文 + 时间轴图，不重复四轮文字。
输出：
  materials/论文/figures/fig_stage1_trial_timeline.svg
  materials/论文/figures/zzz/fig_stage1_trial_timeline_preview.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "materials" / "论文" / "figures"
ZZZ = OUT_DIR / "zzz"
OUT_SVG = OUT_DIR / "fig_stage1_trial_timeline.svg"
OUT_PNG = ZZZ / "fig_stage1_trial_timeline_preview.png"

INK = "#1A1A1A"
GRAY = "#6B7280"
HAIR = "#D1D5DB"
EVOKE = "#B84A3A"
REST = "#9CA3AF"
MUSIC = "#1F6A72"
EEG = "#3B6EA5"


def configure_font() -> None:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    cjk = [f for f in ("PingFang SC", "Songti SC", "Heiti SC") if f in installed]
    plt.rcParams["font.sans-serif"] = cjk + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["svg.fonttype"] = "none"
    p = Path("/System/Library/Fonts/PingFang.ttc")
    if p.exists():
        font_manager.fontManager.addfont(str(p))


def main() -> None:
    configure_font()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ZZZ.mkdir(parents=True, exist_ok=True)

    # 时长（分钟）：5, 0.5, 3, 1 → 比例作图
    segs = [
        ("游戏诱发", "5 min", 5.0, EVOKE, "起止打标"),
        ("休息", "30 s", 0.5, REST, ""),
        ("音乐聆听", "3 min", 3.0, MUSIC, "起止打标"),
        ("轮间休息", "60 s", 1.0, REST, ""),
    ]
    total = sum(s[2] for s in segs)
    x0, usable = 0.55, 10.3
    y_bar = 1.55
    h = 0.55

    fig, ax = plt.subplots(figsize=(11.2, 3.2), dpi=240)
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(0.55, 2.85, "单轮试次", ha="left", va="center", fontsize=10, color=GRAY)

    x = x0
    for name, dur, mins, color, note in segs:
        w = usable * (mins / total)
        ax.add_patch(
            Rectangle((x, y_bar), w, h, facecolor=color, edgecolor="white", linewidth=1.0, zorder=3)
        )
        ax.text(x + w / 2, y_bar + h + 0.22, name, ha="center", va="center", fontsize=9.5, color=INK, zorder=4)
        ax.text(x + w / 2, y_bar + h / 2, dur, ha="center", va="center", fontsize=9, color="white", zorder=4)
        if note:
            ax.text(x + w / 2, y_bar - 0.22, note, ha="center", va="center", fontsize=7.2, color=GRAY, zorder=4)
        x += w

    # EEG 连续条
    ax.add_patch(
        FancyBboxPatch(
            (x0, 0.55),
            usable,
            0.28,
            boxstyle="round,pad=0.01,rounding_size=0.04",
            facecolor="#E8F1F8",
            edgecolor=EEG,
            linewidth=0.8,
            zorder=3,
        )
    )
    ax.text(
        x0 + usable / 2,
        0.69,
        "16 通道 EEG 连续记录",
        ha="center",
        va="center",
        fontsize=8.5,
        color=EEG,
        zorder=4,
    )

    ax.text(
        x0 + usable / 2,
        0.22,
        "重复 4 轮；音乐依次为激进流行、轻电子、古典钢琴、正念冥想",
        ha="center",
        va="center",
        fontsize=7.8,
        color=GRAY,
        zorder=4,
    )

    fig.savefig(OUT_PNG, dpi=240, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    fig.savefig(OUT_SVG, format="svg", facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Saved {OUT_SVG}")
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
