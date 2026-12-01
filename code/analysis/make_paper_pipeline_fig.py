"""绘制论文图 1：三阶段研究流程图（输出 docs/论文稿件/LaTeX/figures/fig_pipeline_3stage.png）。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT_PNG = ROOT / "docs" / "论文稿件" / "LaTeX" / "figures" / "fig_pipeline_3stage.png"

STAGES: list[tuple[str, str, list[str]]] = [
    (
        "阶段一",
        "神经标志筛选",
        ["FACED 123 人", "约 30 个频谱标志描述性筛选", "自采诱发—聆听方向核对", "→ 5 个候选标志"],
    ),
    (
        "阶段二",
        "参数化音乐扫描",
        ["T×R×B×D = 54 种组合", "AI 生成 + 响度归一", "条件级听前—听后比较", "→ 条件排序与 9 首代表曲"],
    ),
    (
        "阶段三",
        "L9 正交复核 + 静默对照",
        ["9 名受试者 × 4 轮", "3 首代表曲 + 1 轮等长静默", "每首代表曲 3 人次", "→ 静默特异性与跨人复核"],
    ),
]


def configure_font() -> None:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for fam in ("PingFang SC", "Songti SC", "STHeiti", "Heiti TC", "Arial Unicode MS"):
        if fam in installed:
            plt.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    configure_font()
    fig, ax = plt.subplots(figsize=(12.0, 3.6), dpi=220)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    box_w, box_h, y0 = 3.3, 2.9, 0.35
    xs = [0.25, 4.35, 8.45]
    for (tag, title, lines), x in zip(STAGES, xs):
        ax.add_patch(
            FancyBboxPatch(
                (x, y0), box_w, box_h,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor="#EEF4F5", edgecolor="#0F4C5C", linewidth=1.4,
            )
        )
        ax.text(x + box_w / 2, y0 + box_h - 0.38, f"{tag}  {title}",
                ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0F4C5C")
        for i, line in enumerate(lines):
            ax.text(x + box_w / 2, y0 + box_h - 0.95 - i * 0.48, line,
                    ha="center", va="center", fontsize=9.6,
                    color="#0F766E" if line.startswith("→") else "#1E293B")

    for x_from, x_to in ((xs[0] + box_w, xs[1]), (xs[1] + box_w, xs[2])):
        ax.add_patch(
            FancyArrowPatch(
                (x_from + 0.06, y0 + box_h / 2), (x_to - 0.06, y0 + box_h / 2),
                arrowstyle="-|>", mutation_scale=16, linewidth=1.6, color="#0F4C5C",
            )
        )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT_PNG, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
