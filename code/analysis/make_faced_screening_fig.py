"""FACED 30 标志 × 20 种子筛选图 → 两份独立 SVG。

输出（materials/论文/figures/）：
- fig_faced_30markers_direction.svg   # 原 A：方向比例 + 种子波动
- fig_faced_30markers_stability.svg   # 原 B：方向强度 × 种子一致率
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "results" / "faced_screening" / "faced_all_markers_screening.csv"
OUT_DIR = ROOT / "materials" / "论文" / "figures"
ZZZ = OUT_DIR / "zzz"
CORE = ["theta/alpha", "alpha_rel", "gamma/alpha", "gamma/beta", "beta/alpha"]
CORE_SET = set(CORE)

C_DOWN = "#0F766E"
C_UP = "#C2410C"
C_CORE_EDGE = "#0F172A"
C_GRID = "#E2E8F0"
C_REF = "#64748B"


def configure_font() -> None:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for fam in ("PingFang SC", "Songti SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"):
        if fam in installed:
            plt.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["svg.fonttype"] = "none"


def pretty_label(marker: str) -> str:
    mapping = {"delta": "δ", "theta": "θ", "alpha": "α", "beta": "β", "gamma": "γ"}
    s = marker
    if s.startswith("log10(") and s.endswith(")"):
        return f"log₁₀({pretty_label(s[len('log10('):-1])})"
    if s.endswith("_rel"):
        return f"{mapping.get(s[:-4], s[:-4])}_rel"
    if s.endswith("_db"):
        return f"{mapping.get(s[:-3], s[:-3])}_dB"
    if "/" in s:
        a, b = s.split("/", 1)
        return f"{mapping.get(a, a)}/{mapping.get(b, b)}"
    return mapping.get(s, s)


def load_whole_summary() -> pd.DataFrame:
    df = pd.read_csv(CSV)
    w = df[df["roi"] == "whole"].copy()
    rows = []
    for marker, g in w.groupby("marker"):
        direction = g["dominant_direction"].mode().iloc[0]
        rows.append(
            {
                "marker": marker,
                "label": pretty_label(marker),
                "mean_dom_prop": float(g["dominant_prop"].mean()),
                "seed_consistency": float(g["seed20_dir_consistency"].mean()),
                "seed_prop_min": float(g["seed20_prop_min"].min()),
                "seed_prop_max": float(g["seed20_prop_max"].max()),
                "soothing_up": "calm_higher" in direction,
                "is_core": marker in CORE_SET,
            }
        )
    return pd.DataFrame(rows).sort_values("mean_dom_prop", ascending=True).reset_index(drop=True)


def _legend_handles() -> list[Line2D]:
    return [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_DOWN, markersize=8, label="紧张态更高（安抚向↓）"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_UP, markersize=8, label="安抚态更高（安抚向↑）"),
        Line2D(
            [0], [0], marker="o", color="w", markerfacecolor=C_DOWN,
            markeredgecolor=C_CORE_EDGE, markersize=9, label="入选核心标志",
        ),
        Line2D([0], [0], color=C_DOWN, linewidth=1.8, label="20 种子比例波动范围"),
    ]


def draw_direction_fig(data: pd.DataFrame) -> Path:
    """方向比例 + 种子波动范围（原 A）。"""
    fig, ax = plt.subplots(figsize=(6.8, 8.6), dpi=300)
    fig.subplots_adjust(left=0.22, right=0.96, top=0.90, bottom=0.08)

    y = np.arange(len(data))
    for i, r in enumerate(data.itertuples()):
        col = C_UP if r.soothing_up else C_DOWN
        ax.hlines(
            i, r.seed_prop_min, r.seed_prop_max, colors=col,
            linewidth=2.0 if r.is_core else 1.1,
            alpha=0.95 if r.is_core else 0.40, zorder=2,
        )
        ax.scatter(
            r.mean_dom_prop, i,
            s=70 if r.is_core else 26, c=col,
            alpha=1.0 if r.is_core else 0.55,
            edgecolors=C_CORE_EDGE if r.is_core else "none",
            linewidths=1.1 if r.is_core else 0,
            zorder=4 if r.is_core else 3,
        )

    ax.axvline(0.5, color=C_REF, linestyle="--", linewidth=1.0, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(data["label"].tolist(), fontsize=9)
    for tick, is_core in zip(ax.get_yticklabels(), data["is_core"]):
        tick.set_fontweight("bold" if is_core else "normal")
        tick.set_color(C_CORE_EDGE if is_core else "#475569")
    ax.set_xlabel("主导方向比例（4 组对比均值；n = 123）", fontsize=10.5)
    ax.set_xlim(0.40, 0.88)
    ax.set_ylim(-1.0, len(data))
    ax.tick_params(axis="x", labelsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=C_GRID, linewidth=0.7, zorder=0)

    fig.suptitle(
        "FACED 全脑 30 个频谱标志的方向比例（n = 123）",
        fontsize=12, fontweight="bold", y=0.97,
    )
    fig.legend(
        handles=_legend_handles(), loc="upper center", ncol=2, fontsize=8.5,
        frameon=False, bbox_to_anchor=(0.58, 0.935), columnspacing=1.2, handletextpad=0.4,
    )
    fig.text(
        0.58, 0.015,
        "横线 = 20 次子采样（每次约 70% 被试）主导方向比例的最小–最大范围。",
        ha="center", fontsize=8, color="#64748B",
    )

    out = OUT_DIR / "fig_faced_30markers_direction.svg"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(ZZZ / "fig_faced_30markers_direction_preview.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def draw_stability_fig(data: pd.DataFrame) -> Path:
    """方向强度 × 种子一致率（原 B）。"""
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=300)
    fig.subplots_adjust(left=0.12, right=0.96, top=0.86, bottom=0.12)

    ax.set_xlim(0.48, 1.02)
    ax.set_ylim(0.28, 1.08)

    for r in data.itertuples():
        if r.is_core:
            continue
        col = C_UP if r.soothing_up else C_DOWN
        ax.scatter(r.mean_dom_prop, r.seed_consistency, s=36, c=col, alpha=0.40, edgecolors="none", zorder=2)

    core_rows = data[data["is_core"]].sort_values("mean_dom_prop", ascending=False).reset_index(drop=True)
    for k, r in enumerate(core_rows.itertuples(), start=1):
        col = C_UP if r.soothing_up else C_DOWN
        ax.scatter(
            r.mean_dom_prop, r.seed_consistency,
            s=110, c=col, edgecolors=C_CORE_EDGE, linewidths=1.2, zorder=5,
        )
        ax.text(
            r.mean_dom_prop, r.seed_consistency, str(k),
            ha="center", va="center", fontsize=9, fontweight="bold", color="white", zorder=6,
        )

    ax.axhline(0.9, color=C_REF, linestyle=":", linewidth=1.0, zorder=1, xmax=(0.80 - 0.48) / (1.02 - 0.48))
    ax.axvline(0.6, color=C_REF, linestyle=":", linewidth=1.0, zorder=1)
    ax.add_patch(
        Rectangle((0.60, 0.90), 0.20, 0.12, facecolor="#ECFDF5", edgecolor=C_DOWN, linewidth=0.9, alpha=0.45, zorder=0)
    )
    ax.text(0.70, 0.99, "优选区", ha="center", va="center", fontsize=9, color=C_DOWN, fontweight="bold")

    ax.add_patch(
        FancyBboxPatch(
            (0.825, 0.32), 0.18, 0.70,
            boxstyle="round,pad=0.01,rounding_size=0.012",
            facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.9,
            transform=ax.transData, zorder=3,
        )
    )
    ax.text(0.915, 0.97, "入选核心标志", ha="center", va="top", fontsize=9.5, fontweight="bold", color=C_CORE_EDGE, zorder=4)
    for k, r in enumerate(core_rows.itertuples(), start=1):
        yy = 0.90 - (k - 1) * 0.11
        col = C_UP if r.soothing_up else C_DOWN
        ax.scatter([0.845], [yy], s=78, c=col, edgecolors=C_CORE_EDGE, linewidths=1.0, zorder=5, clip_on=False)
        ax.text(0.845, yy, str(k), ha="center", va="center", fontsize=8, fontweight="bold", color="white", zorder=6)
        ax.text(
            0.865, yy,
            f"{r.label}   {r.mean_dom_prop:.2f} · {r.seed_consistency:.0%}",
            ha="left", va="center", fontsize=8.5, color=C_CORE_EDGE, zorder=4,
        )

    ax.set_xlabel("主导方向比例", fontsize=10.5)
    ax.set_ylabel("20 种子方向一致率", fontsize=10.5)
    ax.set_xticks([0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80])
    ax.tick_params(labelsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color=C_GRID, linewidth=0.6, zorder=0)
    ax.axvspan(0.815, 1.02, color="white", zorder=1, lw=0)

    fig.suptitle(
        "FACED 标志筛选：方向强度 × 20 种子稳定性",
        fontsize=12, fontweight="bold", y=0.97,
    )
    fig.legend(
        handles=_legend_handles()[:3], loc="upper center", ncol=3, fontsize=8.5,
        frameon=False, bbox_to_anchor=(0.5, 0.925), columnspacing=1.2, handletextpad=0.4,
    )
    fig.text(
        0.5, 0.02,
        "优选区：主导方向比例 ≥ 0.60 且 20 种子方向一致率 ≥ 0.90。",
        ha="center", fontsize=8, color="#64748B",
    )

    out = OUT_DIR / "fig_faced_30markers_stability.svg"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(ZZZ / "fig_faced_30markers_stability_preview.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    if not CSV.exists():
        raise FileNotFoundError(CSV)
    configure_font()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ZZZ.mkdir(parents=True, exist_ok=True)

    data = load_whole_summary()
    p1 = draw_direction_fig(data)
    p2 = draw_stability_fig(data)

    # 旧的合图挪进 zzz
    old = OUT_DIR / "fig_faced_30markers_seed20.svg"
    if old.exists():
        old.replace(ZZZ / "fig_faced_30markers_seed20_combined.svg")

    # 根目录只留两份 svg
    for p in OUT_DIR.iterdir():
        if p.is_file() and p.suffix.lower() == ".svg":
            if p.name not in {p1.name, p2.name}:
                p.replace(ZZZ / p.name)
        elif p.is_file() and p.name != ".DS_Store":
            p.replace(ZZZ / p.name)

    print(f"Saved {p1}")
    print(f"Saved {p2}")


if __name__ == "__main__":
    main()
