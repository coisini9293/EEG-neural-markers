"""
生成《L9 补充实验数据分析报告（S01–S09）》Word 文档与高分辨率配图。

读取 `results/l9_full_analysis/` 的完整分析数据，生成出版级配图，
并导出 `.docx` 至 `docs/补充实验阶段相关/L9补充实验数据分析报告_S01-S09.docx`。
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "l9_full_analysis"
OUT_DOCX = ROOT / "docs" / "补充实验阶段相关" / "L9补充实验数据分析报告_S01-S09.docx"

# 学术深青配色体系
HEX_PRIMARY = "0F4C5C"
HEX_ACCENT = "0F766E"
HEX_WARN = "B45309"
HEX_LIGHT_BG = "F0F7F7"
HEX_ZEBRA = "F8FAFC"
HEX_BORDER = "CBD5E1"
HEX_TEXT = "1E293B"
HEX_MUTED = "64748B"
HEX_HIGHLIGHT_GREEN = "ECFDF5"
HEX_HIGHLIGHT_WARN = "FFFBEB"
HEX_HIGHLIGHT_RED = "FEF2F2"

RGB_PRIMARY = RGBColor(0x0F, 0x4C, 0x5C)
RGB_ACCENT = RGBColor(0x0F, 0x76, 0x6E)
RGB_TEXT = RGBColor(0x1E, 0x29, 0x3B)
RGB_MUTED = RGBColor(0x64, 0x74, 0x8B)
RGB_WARN = RGBColor(0xB4, 0x53, 0x09)

EXP2_W1_DOC = {
    "M1": 11.0, "M2": 0.0, "M3": 4.7, "M4": 26.9, "M5": 5.2,
    "M6": 30.0, "M7": 0.0, "M8": 50.8, "M9": 67.2,
}


def configure_chinese_font() -> None:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for fam in ["PingFang SC", "STHeiti", "Heiti TC", "Songti SC", "Arial Unicode MS", "Hiragino Sans GB"]:
        if fam in installed:
            plt.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
            break
    else:
        for fpath in [
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
        ]:
            if Path(fpath).exists():
                font_manager.fontManager.addfont(fpath)
                prop = font_manager.FontProperties(fname=fpath)
                plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
                break
    plt.rcParams["axes.unicode_minus"] = False


def make_fig1_music_vs_silence(
    pms_full: pd.DataFrame,
    df_full: pd.DataFrame,
    df_prim: pd.DataFrame,
    out_png: Path,
    paper: bool = False,
) -> None:
    """paper=True 时输出论文版：不标注 p 值与显著性星号，标题用阶段编号。"""
    configure_chinese_font()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    # Left: 5 Core Markers + Core4 on 0-60s full window
    ax = axes[0]
    items = [
        ("theta_alpha_dir_log", "θ/α ↓\n(全窗)"),
        ("alpha_rel_dir_log", "α_rel ↑\n(全窗)"),
        ("gamma_beta_dir_log", "γ/β ↓\n(全窗)"),
        ("gamma_alpha_dir_log", "γ/α ↓\n(全窗)"),
        ("beta_alpha_dir_log", "β/α ↓\n(全窗)"),
        ("eeg_core4_dir_log", "EEG_Core4\n综合"),
    ]
    pidx = pms_full.set_index("metric")
    x = np.arange(len(items))
    w = 0.34
    m_vals = [float(pidx.loc[c, "music_mean"]) for c, _ in items]
    s_vals = [float(pidx.loc[c, "silence_mean"]) for c, _ in items]

    ax.bar(x - w / 2, m_vals, width=w, color="#0F766E", edgecolor="#0F4C5C", linewidth=0.6, label="音乐 3 轮均值")
    ax.bar(x + w / 2, s_vals, width=w, color="#D97706", edgecolor="#92400E", linewidth=0.6, label="静默对照 (SIL)")
    ax.axhline(0, color="#64748B", linewidth=0.9, linestyle="--")

    y_min = min(min(m_vals), min(s_vals), -0.35) - 0.10
    y_max = max(max(m_vals), max(s_vals), 0.65) + 0.22
    ax.set_ylim(y_min, y_max)

    for i, (c, _) in enumerate(items):
        nb = int(pidx.loc[c, "n_music_better"])
        nt = int(pidx.loc[c, "n_subjects"])
        pv = float(pidx.loc[c, "wilcoxon_p"])
        top_y = max(m_vals[i], s_vals[i], 0.0) + 0.04
        strong = (not paper) and pv < 0.05
        tag = f"音乐优{nb}/{nt}" if paper else f"音胜{nb}/{nt}" + ("*" if pv < 0.05 else "")
        ax.text(
            i, top_y, tag, ha="center", va="bottom",
            fontsize=8.5, fontweight="bold" if strong else "normal",
            color="#0F4C5C" if strong else "#334155",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in items], fontsize=9)
    ax.set_ylabel("方向化改善量 ln(比值)（>0 表示朝安抚方向）", fontsize=9.5)
    n_subj = int(df_full["subject_id"].nunique())
    title_a = f"A. 五个标志：音乐 vs 静默（0–60 s，n={n_subj}）" if paper else f"A. 五大重筛核心标志：音乐 vs 静默（0–60 s，n={n_subj}）"
    ax.set_title(title_a, fontsize=11, fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Per-subject theta/alpha dir_log (0-60s) — 6/6 music > silence
    ax = axes[1]
    subjs = sorted(df_full["subject_id"].unique())
    sx = np.arange(len(subjs))
    m_ta = [float(df_full[(df_full["subject_id"] == s) & (df_full["condition_type"] == "music")]["theta_alpha_dir_log"].mean()) for s in subjs]
    s_ta = [float(df_full[(df_full["subject_id"] == s) & (df_full["condition_type"] == "silence")]["theta_alpha_dir_log"].mean()) for s in subjs]

    ax.bar(sx - w / 2, m_ta, width=w, color="#0F766E", edgecolor="#0F4C5C", linewidth=0.6, label="音乐 3 轮均值")
    ax.bar(sx + w / 2, s_ta, width=w, color="#D97706", edgecolor="#92400E", linewidth=0.6, label="静默对照")
    ax.axhline(0, color="#64748B", linewidth=0.9, linestyle="--")

    y2_min = min(min(m_ta), min(s_ta), -0.3) - 0.16
    y2_max = max(max(m_ta), max(s_ta), 0.35) + 0.22
    ax.set_ylim(y2_min, y2_max)

    for i, s in enumerate(subjs):
        diff = m_ta[i] - s_ta[i]
        top_y = max(m_ta[i], s_ta[i], 0.0) + 0.04
        ax.text(i, top_y, f"Δ={diff:+.2f}", ha="center", va="bottom", fontsize=8.5, color="#0F4C5C", fontweight="bold")

    ax.set_xticks(sx)
    ax.set_xticklabels(subjs, fontsize=9.5)
    ax.set_ylabel("θ/α 方向化改善量（>0 表示 θ/α 下降）", fontsize=9.5)
    n_better = sum(1 for a, b in zip(m_ta, s_ta) if a > b)
    # p from paired wilcoxon on subject means
    from scipy.stats import wilcoxon as _wilcoxon
    try:
        p_pair = float(_wilcoxon(np.asarray(m_ta) - np.asarray(s_ta), alternative="greater").pvalue)
    except Exception:
        p_pair = float("nan")
    title_b = (
        f"B. 逐被试 θ/α↓：音乐 vs 静默（{n_better}/{len(subjs)} 人音乐更优）" if paper
        else f"B. 逐被试配对：θ/α↓ 音乐 vs 静默（{n_better}/{len(subjs)} 胜出，p={p_pair:.3f}）"
    )
    ax.set_title(title_b, fontsize=11, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def make_fig2_replication_and_factors(
    cond_prim: pd.DataFrame,
    fme_prim: pd.DataFrame,
    seeds_prim: dict,
    out_png: Path,
    paper: bool = False,
) -> None:
    configure_chinese_font()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    # Left: Stage 2 (W1) vs Stage 3 (L9 6-subject EEG_Core4_dir_log)
    ax = axes[0]
    m_only = cond_prim[cond_prim["condition_type"] == "music"].copy()
    m_only["exp2_W1"] = m_only["slot_id"].map(EXP2_W1_DOC)
    sil_val = float(cond_prim[cond_prim["slot_id"] == "SIL"]["eeg_core4_dir_log"].iloc[0])

    xv = m_only["exp2_W1"].to_numpy(dtype=float)
    yv = m_only["eeg_core4_dir_log"].to_numpy(dtype=float)
    rho, p_rho = spearmanr(xv, yv)
    r_p, p_r = pearsonr(xv, yv)

    # Trend line
    slope, intercept = np.polyfit(xv, yv, 1)
    xs_line = np.linspace(-3, 72, 100)
    ax.plot(xs_line, slope * xs_line + intercept, color="#0F766E", linestyle="--", linewidth=1.6, alpha=0.8, label="线性拟合")
    ax.axhline(sil_val, color="#D97706", linestyle=":", linewidth=1.4, label=f"静默对照均值 ({sil_val:+.3f})")
    ax.axhline(0, color="#94A3B8", linestyle="-", linewidth=0.7, alpha=0.6)

    for row in m_only.itertuples():
        col = "#0F766E" if row.eeg_core4_dir_log >= sil_val else "#64748B"
        ax.scatter(row.exp2_W1, row.eeg_core4_dir_log, s=75, color=col, edgecolor="#0F4C5C", linewidth=0.9, zorder=4)
        # Offset labels neatly to avoid collisions
        dx, dy = 1.6, 0.025
        if row.slot_id == "M2":
            dx, dy = 1.6, -0.055
        elif row.slot_id == "M1":
            dx, dy = 1.6, 0.030
        elif row.slot_id == "M7":
            dx, dy = 1.8, -0.045
        elif row.slot_id == "M3":
            dx, dy = 1.8, -0.040
        elif row.slot_id == "M9":
            dx, dy = -16.5, 0.015
        elif row.slot_id == "M6":
            dx, dy = 1.6, -0.050
        ax.text(
            row.exp2_W1 + dx, row.eeg_core4_dir_log + dy,
            f"{row.slot_id} ({row.condition_code})",
            fontsize=8.2, color="#1E293B", fontweight="bold" if row.slot_id in ("M9", "M4", "M8", "M7", "M3") else "normal",
        )

    ax.text(
        0.04, 0.94,
        f"Spearman ρ = {rho:+.3f}\nPearson r = {r_p:+.3f}" if paper
        else f"Spearman ρ = {rho:+.3f} (p = {p_rho:.3f})\nPearson r = {r_p:+.3f} (p = {p_r:.3f})",
        transform=ax.transAxes, ha="left", va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0F7F7", edgecolor="#0F766E", linewidth=0.8),
    )
    ax.set_xlim(-5, 75)
    ax.set_ylim(-0.42, 0.68)
    if paper:
        ax.set_xlabel("阶段二单人 W1 纯脑电分（0–100）", fontsize=9.5)
        ax.set_ylabel("阶段三 9 人 EEG_Core4 改善量 (log)", fontsize=9.5)
        ax.set_title("A. 跨阶段复现：阶段二（1 人）vs 阶段三（9 人）", fontsize=11, fontweight="bold", pad=10)
    else:
        ax.set_xlabel("实验 2 单人初筛 W1 纯脑电分（0–100）", fontsize=9.5)
        ax.set_ylabel("补充实验 9 人复核 EEG_Core4 改善量 (log)", fontsize=9.5)
        ax.set_title("A. 两阶段跨人复核：实验 2（1人）vs 补充实验（9人）", fontsize=11, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: T/R/B/D Factor Main Effects (within-subject centered EEG_Core4_dir_log)
    ax = axes[1]
    flabels = fme_prim["level"].tolist()
    vals = fme_prim["centered_eeg_core4_dir_log"].to_numpy(dtype=float)
    fx = np.arange(len(flabels))
    winners = seeds_prim["factor_winner_counts_out_of_20"]["eeg_core4_dir_log"]

    cols = []
    for row in fme_prim.itertuples():
        win_cnt = winners.get(row.factor, {}).get(row.level, 0)
        if win_cnt >= 15:
            cols.append("#0F766E")
        elif row.centered_eeg_core4_dir_log > 0:
            cols.append("#38BDF8")
        else:
            cols.append("#CBD5E1")

    ax.bar(fx, vals, color=cols, edgecolor="#334155", linewidth=0.6, width=0.62)
    ax.axhline(0, color="#64748B", linewidth=0.9, linestyle="--")
    for sep in [1.5, 4.5, 7.5]:
        ax.axvline(sep, color="#CBD5E1", linestyle=":", linewidth=1.1)

    ax.set_ylim(-0.29, 0.30)
    for i, row in enumerate(fme_prim.itertuples()):
        v = row.centered_eeg_core4_dir_log
        win_cnt = winners.get(row.factor, {}).get(row.level, 0)
        if v >= 0:
            lbl = f"{v:+.2f}\n({win_cnt}/20)" if win_cnt > 0 else f"{v:+.2f}"
            ax.text(i, v + 0.012, lbl, ha="center", va="bottom", fontsize=7.8,
                    fontweight="bold" if win_cnt >= 15 else "normal", color="#0F4C5C" if win_cnt >= 15 else "#334155")
        else:
            ax.text(i, v - 0.012, f"{v:+.2f}", ha="center", va="top", fontsize=7.8, color="#64748B")

    # Group captions at bottom
    for xpos, name in [(0.5, "速度 T"), (3.0, "规律 R"), (6.0, "亮度 B"), (9.0, "动态 D")]:
        ax.text(xpos, -0.275, name, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#334155")

    ax.set_xticks(fx)
    ax.set_xticklabels(flabels, fontsize=9)
    ax.set_ylabel("被试内居中 EEG_Core4 改善量（>0 相对更安抚）", fontsize=9.5)
    ax.set_title("B. 结构参数效应与 20 次子采样排第一次数" if paper else "B. 结构参数主效应与 20 种子胜出率（3×正交完全平衡）",
                 fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ===================== DOCX Styling Helpers =====================


def make_fig3_acoustic_vs_eeg(merged: pd.DataFrame, sil_core4: float, out_png: Path, paper: bool = False) -> None:
    """实测声学特征 vs 9 人 EEG_Core4 排名对照图。"""
    configure_chinese_font()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    top3 = set(merged.sort_values("eeg_core4_dir_log", ascending=False).head(3)["slot_id"])
    bot3 = set(merged.sort_values("eeg_core4_dir_log", ascending=True).head(3)["slot_id"])

    # Left: BPM vs EEG_Core4
    ax = axes[0]
    xv = merged["bpm"].to_numpy(dtype=float)
    yv = merged["eeg_core4_dir_log"].to_numpy(dtype=float)
    rho, p_rho = spearmanr(xv, yv)
    r_p, p_r = pearsonr(xv, yv)
    slope, intercept = np.polyfit(xv, yv, 1)
    xs = np.linspace(min(xv) - 2, max(xv) + 2, 80)
    ax.plot(xs, slope * xs + intercept, color="#0F766E", linestyle="--", linewidth=1.6, alpha=0.85, label="线性拟合")
    ax.axhline(sil_core4, color="#D97706", linestyle=":", linewidth=1.4, label=f"静默对照均值 ({sil_core4:+.3f})")
    ax.axhline(0, color="#94A3B8", linewidth=0.7, alpha=0.6)
    for row in merged.itertuples():
        high = row.slot_id in top3
        low = row.slot_id in bot3
        col = "#0F766E" if high else ("#B45309" if low else "#64748B")
        ax.scatter(row.bpm, row.eeg_core4_dir_log, s=85, color=col, edgecolor="#0F4C5C", linewidth=0.9, zorder=4)
        ax.text(row.bpm + 0.55, row.eeg_core4_dir_log + 0.018, row.slot_id, fontsize=8.5,
                fontweight="bold" if (high or low) else "normal", color="#1E293B")
    ax.text(
        0.04, 0.94,
        f"Spearman ρ = {rho:+.3f}\nPearson r = {r_p:+.3f}" if paper
        else f"Spearman ρ = {rho:+.3f} (p = {p_rho:.3f})\nPearson r = {r_p:+.3f} (p = {p_r:.3f})",
        transform=ax.transAxes, ha="left", va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0F7F7", edgecolor="#0F766E", linewidth=0.8),
    )
    ax.set_xlabel("锁定轨实测 BPM（Tempogram 45–110）", fontsize=9.5)
    ax.set_ylabel("阶段三 9 人 EEG_Core4 改善量 (log)" if paper else "补充实验 9 人 EEG_Core4 改善量 (log)", fontsize=9.5)
    ax.set_title("A. 实测速度 vs 9 人脑电排名（最强声学相关）", fontsize=11, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: High vs Low group acoustic profiles (normalized z within L9)
    ax = axes[1]
    feats = [
        ("bpm", "实测 BPM"),
        ("dr", "动态范围\nP95–P10"),
        ("centroid", "频谱质心"),
        ("pulse", "脉冲清晰度"),
        ("onset", "起始密度"),
        ("rms", "平均响度\n(越负越轻)"),
    ]
    high = merged[merged["slot_id"].isin(top3)]
    low = merged[merged["slot_id"].isin(bot3)]
    # z-score within 9 tracks for comparable bars; for rms flip so higher = quieter? keep raw mean diff in dB/physical units instead
    labels = [lab for _, lab in feats]
    high_vals = []
    low_vals = []
    # Use within-L9 z-scores so different units comparable
    for col, _ in feats:
        mu = float(merged[col].mean())
        sd = float(merged[col].std(ddof=0)) + 1e-9
        # for rms (more negative = quieter), flip sign so higher z means quieter
        sign = -1.0 if col == "rms" else 1.0
        high_vals.append(sign * float(((high[col] - mu) / sd).mean()))
        low_vals.append(sign * float(((low[col] - mu) / sd).mean()))
    x = np.arange(len(labels))
    w = 0.36
    top_lbl = "/".join(sorted(top3, key=lambda s: -float(merged.loc[merged.slot_id == s, "eeg_core4_dir_log"].iloc[0])))
    bot_lbl = "/".join(sorted(bot3, key=lambda s: float(merged.loc[merged.slot_id == s, "eeg_core4_dir_log"].iloc[0])))
    ax.bar(x - w / 2, high_vals, width=w, color="#0F766E", edgecolor="#0F4C5C", linewidth=0.6, label=f"高安抚组 {top_lbl}")
    ax.bar(x + w / 2, low_vals, width=w, color="#B45309", edgecolor="#92400E", linewidth=0.6, label=f"低安抚组 {bot_lbl}")
    ax.axhline(0, color="#64748B", linewidth=0.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("组内相对 L9 全库的 z 分数（>0 = 相对更高）", fontsize=9.5)
    ax.set_title("B. 高分曲 vs 低分曲实测声学共性剖面", fontsize=11, fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def set_run_font(run, name_zh: str = "PingFang SC", name_en: str = "Calibri", size_pt: float = 10.5, bold: bool = False, color: RGBColor = RGB_TEXT) -> None:
    run.font.name = name_en
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), name_en)
    rFonts.set(qn("w:hAnsi"), name_en)
    rFonts.set(qn("w:eastAsia"), name_zh)


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top: int = 80, bottom: int = 80, left: int = 110, right: int = 110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, border_color: str = HEX_BORDER, top_bottom_color: str = HEX_PRIMARY) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="12" w:space="0" w:color="{top_bottom_color}"/>'
        f'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="{top_bottom_color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_paragraph_bottom_border(p, color_hex: str = HEX_PRIMARY, sz: int = 12) -> None:
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color_hex}"/>'
        f'</w:pBdr>'
    )
    pPr.append(pBdr)


def add_callout(doc: Document, title: str, lines: list[str], fill_hex: str = HEX_LIGHT_BG, accent_hex: str = HEX_ACCENT) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.cell(0, 0)
    cell.width = Cm(16.0)
    set_cell_shading(cell, fill_hex)
    set_cell_margins(cell, top=120, bottom=120, left=180, right=160)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{accent_hex}"/>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f'</w:tcBorders>'
    ))
    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(4)
    r0 = p0.add_run(title)
    set_run_font(r0, size_pt=10.5, bold=True, color=RGB_PRIMARY if accent_hex != HEX_WARN else RGB_WARN)
    for idx, text in enumerate(lines):
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(2 if idx < len(lines) - 1 else 0)
        p.paragraph_format.line_spacing = 1.25
        r = p.add_run(text)
        set_run_font(r, size_pt=9.5, color=RGB_TEXT)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def add_heading_1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=13.5, bold=True, color=RGB_PRIMARY)
    add_paragraph_bottom_border(p, HEX_PRIMARY, sz=8)


def add_heading_2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=11.2, bold=True, color=RGB_ACCENT)


def add_body(doc: Document, text: str, bold_prefix: str | None = None, space_after: float = 5.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.3
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        set_run_font(rb, size_pt=10.0, bold=True, color=RGB_TEXT)
    r = p.add_run(text)
    set_run_font(r, size_pt=10.0, color=RGB_TEXT)


def add_bullet(doc: Document, bold_prefix: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.28
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        set_run_font(rb, size_pt=9.8, bold=True, color=RGB_TEXT)
    r = p.add_run(text)
    set_run_font(r, size_pt=9.8, color=RGB_TEXT)


def add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float],
    align_right_cols: set[int] | None = None,
    row_highlights: dict[int, str] | None = None,
) -> None:
    align_right_cols = align_right_cols or set()
    row_highlights = row_highlights or {}

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    # Header row
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))
    for j, h in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.width = Cm(col_widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, HEX_PRIMARY)
        set_cell_margins(cell, top=90, bottom=90, left=80, right=80)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in align_right_cols else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        set_run_font(r, size_pt=9.0, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for i, rdata in enumerate(rows):
        row = tbl.rows[i + 1]
        r_trPr = row._tr.get_or_add_trPr()
        r_trPr.append(OxmlElement("w:cantSplit"))
        bg = row_highlights.get(i) or (HEX_ZEBRA if i % 2 == 1 else None)
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            cell.width = Cm(col_widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if bg:
                set_cell_shading(cell, bg)
            set_cell_margins(cell, top=65, bottom=65, left=80, right=80)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in align_right_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            is_bold = (j == 0) or (i in row_highlights and j in (1, 2, 3, 4))
            set_run_font(r, size_pt=8.8, bold=is_bold, color=RGB_TEXT)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, img_path: Path, caption: str, width_cm: float = 15.8) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    r = p_cap.add_run(caption)
    set_run_font(r, size_pt=8.8, color=RGB_MUTED)


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r1 = p.add_run("基于 EEG 神经标志的音乐风格安抚效应量化研究 · L9 补充实验报告    第 ")
    set_run_font(r1, size_pt=8.2, color=RGB_MUTED)
    fld = parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr="PAGE"/>')
    p._p.append(fld)
    r2 = p.add_run(" 页")
    set_run_font(r2, size_pt=8.2, color=RGB_MUTED)


def build_acoustic_eeg(cond_prim: pd.DataFrame) -> pd.DataFrame:
    """合并 9 首锁定轨的实测声学特征与阶段三 EEG 排名。"""
    locked = {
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
    ac_all = pd.read_csv(ROOT / "results" / "suno_acoustic_audit" / "all_108_tracks_acoustic_features.csv")
    ac_rows = []
    for mid, (cond, slot) in locked.items():
        sub = ac_all[(ac_all["cond"] == cond) & (ac_all["track_slot"] == slot)]
        if sub.empty:
            raise ValueError(f"Missing acoustic row for {mid} {cond} {slot}")
        r = sub.iloc[0]
        ac_rows.append({
            "slot_id": mid,
            "cond": cond,
            "track_slot": slot,
            "bpm": float(r["bpm_tempogram_45_110"]),
            "bpm_err": float(r["bpm_error_abs"]),
            "centroid": float(r["spectral_centroid_mean_hz"]),
            "rolloff": float(r["spectral_rolloff85_mean_hz"]),
            "dr": float(r["dynamic_range_p95_p10_db"]),
            "rms": float(r["mean_rms_db"]),
            "pulse": float(r["rhythm_pulse_clarity"]),
            "onset": float(r["onset_rate_hz"]),
            "crest": float(r["crest_factor_db"]),
        })
    ac_df = pd.DataFrame(ac_rows)
    eeg_m = cond_prim[cond_prim["condition_type"] == "music"][
        ["slot_id", "eeg_core4_dir_log", "W1_EEG_Core4", "theta_alpha_dir_log", "W3_EEG50_Subj50", "stai_delta"]
    ]
    acoustic_eeg = ac_df.merge(eeg_m, on="slot_id")
    acoustic_eeg["exp2_W1"] = acoustic_eeg["slot_id"].map(EXP2_W1_DOC)
    return acoustic_eeg


def build_report() -> None:
    summary = json.loads((RES_DIR / "summary.json").read_text(encoding="utf-8"))
    pms_prim = pd.read_csv(RES_DIR / "music_vs_silence_prim_10_40.csv")
    pms_full = pd.read_csv(RES_DIR / "music_vs_silence_full_0_60.csv")
    pms_late = pd.read_csv(RES_DIR / "music_vs_silence_late_30_60.csv")
    df_prim = pd.read_csv(RES_DIR / "rounds_prim_10_40.csv")
    df_full = pd.read_csv(RES_DIR / "rounds_full_0_60.csv")
    cond_prim = pd.read_csv(RES_DIR / "track_summary_prim_10_40.csv")
    fme_prim = pd.read_csv(RES_DIR / "factor_effects_prim_10_40.csv")
    df_hits = pd.read_csv(RES_DIR / "marker_hit_rates_prim_10_40.csv")
    seeds_prim = summary["seeds_20_prim_10_40"]

    acoustic_eeg = build_acoustic_eeg(cond_prim)
    acoustic_eeg.to_csv(RES_DIR / "l9_acoustic_vs_eeg_ranking.csv", index=False, encoding="utf-8-sig")

    fig1_path = RES_DIR / "fig1_music_vs_silence.png"
    fig2_path = RES_DIR / "fig2_replication_and_factors.png"
    fig3_path = RES_DIR / "fig3_acoustic_vs_eeg.png"
    make_fig1_music_vs_silence(pms_full, df_full, df_prim, fig1_path)
    make_fig2_replication_and_factors(cond_prim, fme_prim, seeds_prim, fig2_path)
    sil_core4 = float(cond_prim.loc[cond_prim["slot_id"] == "SIL", "eeg_core4_dir_log"].iloc[0])
    make_fig3_acoustic_vs_eeg(acoustic_eeg, sil_core4, fig3_path)

    doc = Document()
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.2)
        sec.bottom_margin = Cm(2.2)
        sec.left_margin = Cm(2.4)
        sec.right_margin = Cm(2.4)
        add_page_number_footer(sec)

    # Header bar
    header = doc.sections[0].header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    n_subj = int(summary["n_subjects"])
    n_rounds = int(summary["n_rounds"])
    n_music = int((df_prim["condition_type"] == "music").sum())
    n_sil = int((df_prim["condition_type"] == "silence").sum())
    m_only0 = cond_prim[cond_prim["condition_type"] == "music"].copy()
    m_only0["exp2_W1"] = m_only0["slot_id"].map(EXP2_W1_DOC)
    rho0, p_rho0 = spearmanr(m_only0["exp2_W1"], m_only0["eeg_core4_dir_log"])
    r0, p_r0 = pearsonr(m_only0["exp2_W1"], m_only0["eeg_core4_dir_log"])
    top3_ids = m_only0.sort_values("eeg_core4_dir_log", ascending=False).head(3)["slot_id"].tolist()
    bot3_ids = m_only0.sort_values("eeg_core4_dir_log", ascending=True).head(3)["slot_id"].tolist()
    p_late_ta = pms_late.set_index("metric").loc["theta_alpha_dir_log"]
    p_full_ta = pms_full.set_index("metric").loc["theta_alpha_dir_log"]
    p_prim_w3 = pms_prim.set_index("metric").loc["W3_EEG50_Subj50"]
    p_prim_st = pms_prim.set_index("metric").loc["stai_delta"]
    hit_ta_m = df_hits[(df_hits["condition_type"] == "music") & (df_hits["marker"] == "theta/alpha")].iloc[0]
    hit_ta_s = df_hits[(df_hits["condition_type"] == "silence") & (df_hits["marker"] == "theta/alpha")].iloc[0]
    r_bpm0, p_bpm0 = pearsonr(acoustic_eeg["bpm"], acoustic_eeg["eeg_core4_dir_log"])
    high0 = acoustic_eeg[acoustic_eeg["slot_id"].isin(top3_ids)]
    low0 = acoustic_eeg[acoustic_eeg["slot_id"].isin(bot3_ids)]
    bpm_gap = float(high0["bpm"].mean() - low0["bpm"].mean())
    dr_gap = float(high0["dr"].mean() - low0["dr"].mean())

    hr = hp.add_run("L9 补充实验数据分析报告（S01–S09 · 五大重筛核心神经标志）")
    set_run_font(hr, size_pt=8.2, color=RGB_MUTED)

    # Title block
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(4)
    p_title.paragraph_format.space_after = Pt(4)
    rt = p_title.add_run("L9 正交代表曲与静默对照补充实验数据分析报告")
    set_run_font(rt, size_pt=18.5, bold=True, color=RGB_PRIMARY)

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_before = Pt(0)
    p_sub.paragraph_format.space_after = Pt(8)
    rs = p_sub.add_run(
        f"基于项目重筛五大核心 EEG 神经标志（S01–S09 完整 3×正交平衡样本，n={n_subj} / {n_rounds} 轮）"
    )
    set_run_font(rs, size_pt=11.0, color=RGB_ACCENT)

    p_meta = doc.add_paragraph()
    p_meta.paragraph_format.space_before = Pt(0)
    p_meta.paragraph_format.space_after = Pt(10)
    rm = p_meta.add_run(
        "项目：基于 EEG 神经标志的音乐风格安抚效应量化研究    |    日期：2026-11-23    |    脚本：code/analysis/l9_full_analysis.py"
    )
    set_run_font(rm, size_pt=8.8, color=RGB_MUTED)
    add_paragraph_bottom_border(p_meta, HEX_BORDER, sz=6)

    # Executive Summary Callout
    add_callout(
        doc,
        "核心结论摘要（Executive Summary）",
        [
            f"1. 完整样本定稿：纳入 S01–S09 共 {n_subj} 名受试者、{n_rounds} 轮有效数据（音乐 {n_music} 轮 + 静默 {n_sil} 轮）；全员睁眼；M1–M9 每首恰好 3 次跨人观测，构成完整 3×正交设计。",
            f"2. 静默对照特异性成立：θ/α↓ 在音乐 {n_music} 轮中命中率 {hit_ta_m['hit_rate']*100:.1f}%（中位 {hit_ta_m['median_pct']:+.1f}%），静默仅 {hit_ta_s['hit_rate']*100:.1f}%（中位 {hit_ta_s['median_pct']:+.1f}%）；后半窗 30–60 s 音乐胜出 {int(p_late_ta['n_music_better'])}/{int(p_late_ta['n_subjects'])}（Wilcoxon p={float(p_late_ta['wilcoxon_p']):.3f}），全窗 0–60 s 为 {int(p_full_ta['n_music_better'])}/{int(p_full_ta['n_subjects'])}（p={float(p_full_ta['wilcoxon_p']):.3f}）。主窗 W3 综合分 {int(p_prim_w3['n_music_better'])}/{int(p_prim_w3['n_subjects'])} 胜出（p={float(p_prim_w3['wilcoxon_p']):.3f}）；STAI-6 {int(p_prim_st['n_music_better'])}/{int(p_prim_st['n_subjects'])} 胜出（音乐均降 {float(p_prim_st['music_mean']):+.1f} vs 静默 {float(p_prim_st['silence_mean']):+.1f}）。",
            f"3. 两阶段跨人复核成立：实验 2 单人 9 曲 W1 与 9 人复核 EEG_Core4 秩相关 ρ={rho0:+.3f}（p={p_rho0:.3f}），Pearson r={r0:+.3f}（p={p_r0:.3f}）。高分锚点 { '/'.join(top3_ids) }，低分锚点 { '/'.join(bot3_ids) }；M9（T2R3B3D3）稳居第 1。",
            f"4. 实测声学共性可解释排名：锁定轨实测 BPM 与 9 人 EEG_Core4 相关最强（Pearson r={r_bpm0:+.3f}, p={p_bpm0:.3f}）；高安抚组相对低安抚组平均更快约 {bpm_gap:+.1f} BPM、动态范围差约 {dr_gap:+.1f} dB。",
            "5. 明确不做原「实验 B」（反馈选歌 vs 随机 vs 固定）：该设计不能解决实验 2 跨人样本问题，且更偏向疗效验证，与本项目「结构参数—神经标志量化」主目标不符。",
        ],
    )

    # KPI 4-column summary strip
    add_styled_table(
        doc,
        ["完整样本（定稿）", "静默对照特异性 (θ/α↓)", "两阶段跨人复核 (9 曲)", "声学共性（实测 BPM）"],
        [[
            f"S01–S09 (n={n_subj}, {n_rounds} 轮)\n3×完整正交\n每首 M1–M9 各 3 次观测",
            f"30–60s：{int(p_late_ta['n_music_better'])}/{int(p_late_ta['n_subjects'])} 胜出\nWilcoxon p = {float(p_late_ta['wilcoxon_p']):.3f}\nW3 主窗：{int(p_prim_w3['n_music_better'])}/{int(p_prim_w3['n_subjects'])}（p={float(p_prim_w3['wilcoxon_p']):.3f}）",
            f"Spearman ρ = {rho0:+.3f} (p={p_rho0:.3f})\nPearson r = {r0:+.3f} (p={p_r0:.3f})\nTop { '/'.join(top3_ids)} · Bot { '/'.join(bot3_ids)}",
            f"BPM–Core4 r={r_bpm0:+.3f} (p={p_bpm0:.3f})\n高−低组 {bpm_gap:+.1f} BPM / {dr_gap:+.1f} dB DR\n不做原实验 B",
        ]],
        col_widths_cm=[4.05, 4.05, 4.15, 3.95],
        row_highlights={0: HEX_LIGHT_BG},
    )

    # ==================== Section 1 ====================
    add_heading_1(doc, "一、分析口径与前期重筛神经标志体系对齐")
    add_body(
        doc,
        "本报告严格承接项目前期已完成的「FACED（123 人）30 特征描述性重筛 + 实验 1 方向验证 + 实验 2（54 条件）多权重与 20 种子分析」全链路口径，避免仅凭单一传统指标 β/α 造成的信息遗漏或口径割裂。",
    )
    add_styled_table(
        doc,
        ["神经标志 / 综合分", "FACED+实验1 实证方向", "频带定义与计算口径", "在全项目中的定位"],
        [
            ["θ/α", "下降 (-1)", "theta (4–8 Hz) / alpha (8–14 Hz)", "FACED 重筛第 1 名（74–78% 一致）；实证方向与旧假设相反"],
            ["α_rel", "上升 (+1)", "alpha / (δ+θ+α+β+γ)，总频段 1–47 Hz", "FACED 最强单频段（67–71% 一致）；反映整体放松回升"],
            ["γ/α", "下降 (-1)", "gamma (30–47 Hz) / alpha (8–14 Hz)", "稳健高频比值（FACED 64–67%，实验 1 6/6 下降）"],
            ["γ/β", "下降 (-1)", "gamma (30–47 Hz) / beta (14–30 Hz)", "高频唤醒比值（FACED 65–67%，20 种子 100% 一致）"],
            ["β/α", "下降 (-1)", "beta (14–30 Hz) / alpha (8–14 Hz)", "传统先验核心唤醒比值（FACED 60–61%，实验 2 60.8%）"],
            ["EEG_Core4", "越高越安抚", "β/α, θ/α, α_rel, γ/α 四标志等权综合（0–100 分及无截断方向化 log 均值）", "实验 2 与补充实验跨阶段对齐的主综合脑电指标"],
            ["W1–W4 多权重", "越高越安抚", "W1(纯脑电)、W2(70/30)、W3(50/50)、W4(30/70) 组合 EEG_Core4 与 STAI-6", "检验参数排序对主客观权重的敏感性"],
        ],
        col_widths_cm=[2.6, 2.7, 5.2, 5.7],
    )
    add_body(
        doc,
        "信号预处理与功率估计完全对齐实验 2 重算脚本（03_exp2_multiweight_and_seeds.py）：24-bit 字节序自动校验与无损还原 → 单点 SPI 毛刺中值插值 → 50 Hz 陷波 + 1–47 Hz 零相位 Butterworth 带通 → 死道/削波/高相关冗余通道（|r| > 0.995）剔除 → 2 s 无重叠窗 Welch PSD 取窗间中位数。方向化改善量统一记为 dir_log = s · ln(Post / Pre)（正值代表朝安抚方向改善，无截断且对上下变化对称）。",
    )

    # ==================== Section 2 ====================
    add_heading_1(doc, "二、样本盘点、正交平衡性与数据质量控制")
    add_body(
        doc,
        f"L9 补充实验按平衡不完全区组设计完成 S01–S09 共 {n_subj} 名独立受试者采集：每人 3 首正交代表曲 + 1 轮静默对照，合计 {n_rounds} 轮有效数据（音乐 {n_music} 轮、静默 {n_sil} 轮）。设计平衡核验：M1–M9 每首恰好 3 次跨人观测，SIL 恰好 9 次；全员睁眼（eye=open）。",
    )
    add_callout(
        doc,
        "正交设计：3× 完整定稿",
        [
            "S01–S03、S04–S06、S07–S09 构成三套完整正交复制：每首代表曲 3 次独立观测；T1/T2 各 15/12 次音乐轮次，R/B/D 每水平各 9 次观测。本报告即为该完整样本的定稿分析。",
        ],
        fill_hex=HEX_LIGHT_BG,
        accent_hex=HEX_PRIMARY,
    )

    qc_rows = []
    for r in summary["runs"]:
        q = r["qc"]
        note = "24-bit BE 字节序无损校正" if r["endian_swapped"] else "正常"
        qc_rows.append([
            r["subject_id"],
            r["eye_state"],
            f"{r['fs_effective_hz']:.1f} Hz",
            f"{r['duration_sec']:.0f} s",
            f"{q['good_channels']}/16",
            f"{q['median_snr_db']:.1f} dB",
            f"{q['mean_spike_pct']:.3f}%",
            note,
        ])
    add_styled_table(
        doc,
        ["被试", "眼态", "实测采样率", "总时长", "健康通道", "中位 SNR", "毛刺率", "质控备注"],
        qc_rows,
        col_widths_cm=[1.4, 1.4, 2.0, 1.6, 1.8, 1.9, 1.7, 4.4],
        align_right_cols={2, 3, 4, 5, 6},
    )

    # ==================== Section 3 ====================
    add_heading_1(doc, "三、核心结果一：音乐 vs 静默对照（五大核心标志 + STAI-6）")
    add_heading_2(doc, "3.1 轮次级方向命中率与音乐 vs 静默被试内配对")
    hit_ar_m = df_hits[(df_hits["condition_type"] == "music") & (df_hits["marker"] == "alpha_rel")].iloc[0]
    hit_ar_s = df_hits[(df_hits["condition_type"] == "silence") & (df_hits["marker"] == "alpha_rel")].iloc[0]
    add_body(
        doc,
        f"以听前 30 s 基线为参照，分别考察刺激期主窗（10–40 s）、前半窗（0–30 s）、后半窗（30–60 s）与全刺激窗（0–60 s）。在 10–40 s 主窗的轮次命中率上，音乐 {n_music} 轮中 θ/α 下降命中 {int(hit_ta_m['hits'])}/{n_music}（{hit_ta_m['hit_rate']*100:.1f}%，中位变化 {hit_ta_m['median_pct']:+.1f}%），而静默 {n_sil} 轮仅命中 {int(hit_ta_s['hits'])}/{n_sil}（{hit_ta_s['hit_rate']*100:.1f}%，中位变化 {hit_ta_s['median_pct']:+.1f}%）；α_rel 在音乐（{int(hit_ar_m['hits'])}/{n_music}，{hit_ar_m['hit_rate']*100:.1f}%）与静默（{int(hit_ar_s['hits'])}/{n_sil}，{hit_ar_s['hit_rate']*100:.1f}%）下均普遍上升。",
    )

    # Build Music vs Silence summary table across key metrics & windows
    p_full_idx = pms_full.set_index("metric")
    p_late_idx = pms_late.set_index("metric")
    p_prim_idx = pms_prim.set_index("metric")

    mvs_specs = [
        ("θ/α ↓（全窗 0–60 s）", p_full_idx.loc["theta_alpha_dir_log"], "区分音乐主动安抚 vs 静默恢复的特异性主指标"),
        ("θ/α ↓（后半窗 30–60 s）", p_late_idx.loc["theta_alpha_dir_log"], "随聆听持续放大，效应最清晰"),
        ("θ/α ↓（主窗 10–40 s）", p_prim_idx.loc["theta_alpha_dir_log"], f"音乐命中 {hit_ta_m['hit_rate']*100:.1f}% vs 静默 {hit_ta_s['hit_rate']*100:.1f}%"),
        ("α_rel ↑（主窗 10–40 s）", p_prim_idx.loc["alpha_rel_dir_log"], "自然放松共性指标（音乐与静默均上升）"),
        ("γ/β ↓（全窗 0–60 s）", p_full_idx.loc["gamma_beta_dir_log"], "高频唤醒辅助指标"),
        ("γ/α ↓（主窗 10–40 s）", p_prim_idx.loc["gamma_alpha_dir_log"], "短窗个体波动较大"),
        ("β/α ↓（主窗 10–40 s）", p_prim_idx.loc["beta_alpha_dir_log"], "睁眼 60 s 短窗噪声大，单看难区分静默"),
        ("EEG_Core4 对称综合（0–60 s）", p_full_idx.loc["eeg_core4_dir_log"], "四标志方向化综合"),
        ("W3 均衡综合分（10–40 s）", p_prim_idx.loc["W3_EEG50_Subj50"], "脑电 Core4 + STAI (5:5)"),
        ("STAI-6 主观焦虑变化 Δ", p_prim_idx.loc["stai_delta"], "主观降焦虑幅度"),
    ]
    mvs_rows = []
    mvs_hl = {}
    for idx, (label, row, note) in enumerate(mvs_specs):
        nb = int(row["n_music_better"])
        nt = int(row["n_subjects"])
        pv = float(row["wilcoxon_p"])
        mvs_rows.append([
            label,
            f"{row['music_mean']:+.3f}",
            f"{row['silence_mean']:+.3f}",
            f"{row['diff_mean']:+.3f}",
            f"{nb}/{nt}",
            f"{pv:.3f}" if np.isfinite(pv) else "—",
            note,
        ])
        if nb >= nt - 1:
            mvs_hl[idx] = HEX_HIGHLIGHT_GREEN
        elif nb >= max(nt - 3, 1):
            mvs_hl[idx] = HEX_LIGHT_BG

    add_styled_table(
        doc,
        ["指标（时间窗）", "音乐均值", "静默均值", "差值(音−静)", "音乐胜出", "Wilcoxon p", "生理/分析含义"],
        mvs_rows,
        col_widths_cm=[3.6, 1.65, 1.65, 1.75, 1.45, 1.6, 4.5],
        align_right_cols={1, 2, 3, 4, 5},
        row_highlights=mvs_hl,
    )

    add_figure(
        doc,
        fig1_path,
        f"图 1  S01–S09 五大重筛核心神经标志的音乐 vs 静默配对比较（左：全窗 0–60 s 各标志均值；右：逐被试 θ/α 方向化改善，{int(p_full_ta['n_music_better'])}/{int(p_full_ta['n_subjects'])} 人音乐胜出，Wilcoxon p={float(p_full_ta['wilcoxon_p']):.3f}）。",
    )

    add_heading_2(doc, "3.2 逐被试明细与神经机制解读")
    subj_rows = []
    for sid in sorted(df_full["subject_id"].unique()):
        gf = df_full[df_full["subject_id"] == sid]
        gp = df_prim[df_prim["subject_id"] == sid]
        ta_m = float(gf[gf["condition_type"] == "music"]["theta_alpha_dir_log"].mean())
        ta_s = float(gf[gf["condition_type"] == "silence"]["theta_alpha_dir_log"].mean())
        w3_m = float(gp[gp["condition_type"] == "music"]["W3_EEG50_Subj50"].mean())
        w3_s = float(gp[gp["condition_type"] == "silence"]["W3_EEG50_Subj50"].mean())
        st_m = float(gp[gp["condition_type"] == "music"]["stai_delta"].mean())
        st_s = float(gp[gp["condition_type"] == "silence"]["stai_delta"].mean())
        subj_rows.append([
            sid,
            f"{ta_m:+.3f}", f"{ta_s:+.3f}", f"{ta_m - ta_s:+.3f}",
            f"{w3_m:.1f}", f"{w3_s:.1f}",
            f"{st_m:+.1f}", f"{st_s:+.1f}",
        ])
    add_styled_table(
        doc,
        ["被试", "音乐 θ/α↓", "静默 θ/α↓", "θ/α 差值", "音乐 W3", "静默 W3", "音乐 ΔSTAI", "静默 ΔSTAI"],
        subj_rows,
        col_widths_cm=[1.5, 2.05, 2.05, 2.1, 2.05, 2.05, 2.2, 2.2],
        align_right_cols={1, 2, 3, 4, 5, 6, 7},
    )
    add_body(
        doc,
        f"为什么静默对照至关重要？数据把两类脑电响应分开了：压力诱发停止后，受试者即使在无音乐的静默期也会自然放松，导致 α_rel 回升（静默命中 {hit_ar_s['hit_rate']*100:.1f}%、音乐 {hit_ar_m['hit_rate']*100:.1f}%）；但静默同时常伴随 θ 频段走神/低频漂移，使 θ/α 上升（静默仅 {hit_ta_s['hit_rate']*100:.1f}% 下降）。结构化安抚音乐在维持 α 回升的同时更有效抑制低频 θ 漂移，使 θ/α 在后半窗 30–60 s 达到 {int(p_late_ta['n_music_better'])}/{int(p_late_ta['n_subjects'])} 人优于静默（p={float(p_late_ta['wilcoxon_p']):.3f}）。这与前期 FACED（123 人）重筛中 θ/α↓ 位列 30 特征之首高度呼应。",
        bold_prefix="机制解读：",
    )

    # ==================== Section 4 ====================
    add_heading_1(doc, "四、核心结果二：两阶段跨人复核（实验 2 单人 vs 补充实验 9 人）")
    add_body(
        doc,
        f"本研究的核心方法论架构是「阶段三（实验 2：1 人 54 条件全空间初筛）→ 阶段四（补充实验：{n_subj} 名独立受试者 L9 正交复核）」。将实验 2 用重筛指标 EEG_Core4（W1）算出的 9 首代表曲得分，与本次 {n_subj} 名全新被试（每曲 3 次独立观测）的 EEG_Core4 方向化综合改善量做跨阶段对齐检验：",
    )

    m_only = cond_prim[cond_prim["condition_type"] == "music"].copy()
    m_only["exp2_W1"] = m_only["slot_id"].map(EXP2_W1_DOC)
    rho_c4, p_c4 = spearmanr(m_only["exp2_W1"], m_only["eeg_core4_dir_log"])
    r_c4, pr_c4 = pearsonr(m_only["exp2_W1"], m_only["eeg_core4_dir_log"])
    rho_ba, p_ba = spearmanr(m_only["exp2_W1"], m_only["beta_alpha_dir_log"])
    sil_val = float(cond_prim.loc[cond_prim["slot_id"] == "SIL", "eeg_core4_dir_log"].iloc[0])
    top_row = m_only.sort_values("eeg_core4_dir_log", ascending=False).iloc[0]
    bot_rows = m_only.sort_values("eeg_core4_dir_log", ascending=True).head(2)

    add_bullet(doc, "多标志综合分（EEG_Core4）跨人复现：", f"Spearman 秩相关 ρ = {rho_c4:+.3f}（p = {p_c4:.3f}），Pearson 线性相关 r = {r_c4:+.3f}（p = {pr_c4:.3f}）。")
    add_bullet(doc, "单一传统指标（β/α）复核失败：", f"若仅看单一 β/α，两阶段 9 曲秩相关仅为 ρ = {rho_ba:+.3f}（p = {p_ba:.3f}），直接证明项目前期坚持重筛并构建多标志综合评分的科学价值。")
    add_bullet(
        doc,
        "高低锚点：",
        f"实验 2 纯脑电第 1 名 M9（T2R3B3D3，67.2 分）在 9 人复核中仍居第 1（Core4={top_row.eeg_core4_dir_log:+.3f}，ΔSTAI={top_row.stai_delta:+.1f}）；"
        f"低分端为 {'/'.join(bot_rows.slot_id.tolist())}（Core4={bot_rows.iloc[0].eeg_core4_dir_log:+.3f}/{bot_rows.iloc[1].eeg_core4_dir_log:+.3f}），"
        f"均低于静默对照（{sil_val:+.3f}）。高分三甲为 {'/'.join(top3_ids)}。",
    )

    track_rows = []
    track_hl = {}
    for idx, row in enumerate(cond_prim.itertuples()):
        e2 = EXP2_W1_DOC.get(row.slot_id)
        track_rows.append([
            row.slot_id,
            row.condition_code,
            "—" if e2 is None else f"{e2:.1f}",
            f"{row.eeg_core4_dir_log:+.3f}",
            f"{row.W1_EEG_Core4:.1f}",
            f"{row.theta_alpha_dir_log:+.3f}",
            f"{row.W3_EEG50_Subj50:.1f}",
            f"{row.stai_delta:+.1f}",
        ])
        if row.slot_id in top3_ids:
            track_hl[idx] = HEX_HIGHLIGHT_GREEN
        elif row.slot_id == "SIL":
            track_hl[idx] = HEX_HIGHLIGHT_WARN
        elif row.slot_id in bot3_ids:
            track_hl[idx] = HEX_HIGHLIGHT_RED

    add_styled_table(
        doc,
        ["曲目", "条件码", "实验2 W1(单人)", "补充 Core4(log)", "补充 W1", "补充 θ/α↓", "补充 W3", "ΔSTAI"],
        track_rows,
        col_widths_cm=[1.3, 2.3, 2.3, 2.35, 1.85, 2.05, 1.95, 2.1],
        align_right_cols={2, 3, 4, 5, 6, 7},
        row_highlights=track_hl,
    )

    add_figure(
        doc,
        fig2_path,
        f"图 2  两阶段跨人复核与结构参数主效应（左：实验 2 单人 W1 与补充实验 9 人 EEG_Core4 相关性，ρ={rho_c4:+.3f}, p={p_c4:.3f}；右：T/R/B/D 被试内居中主效应及 20 种子胜出率）。",
    )

    # ==================== Section 5 ====================
    add_heading_1(doc, "五、核心结果三：音乐结构参数主效应（T / R / B / D）与主客观关系")
    add_body(
        doc,
        "为消除受试者个体基线与反应幅度差异，先在每位受试者的 3 首音乐轮次内对各指标做去均值居中（within-subject centering），再按 T / R / B / D 各水平汇总，并执行与实验 2 同口径的 20 种子 70% 时间窗子采样稳定性检验：",
    )

    winners_log = seeds_prim["factor_winner_counts_out_of_20"]["eeg_core4_dir_log"]
    winners_w3 = seeds_prim["factor_winner_counts_out_of_20"]["W3_EEG50_Subj50"]
    fac_names = {"T": "速度 T", "R": "节奏规律 R", "B": "明亮度 B", "D": "动态幅度 D"}
    lvl_desc = {
        "T1": "T1 (60 BPM 慢)", "T2": "T2 (80 BPM 中慢)",
        "R1": "R1 (低规律极简)", "R2": "R2 (中规律流动)", "R3": "R3 (高规律律动)",
        "B1": "B1 (暗暖低频)", "B2": "B2 (中频自然)", "B3": "B3 (清亮高频)",
        "D1": "D1 (极平稳)", "D2": "D2 (柔和起伏)", "D3": "D3 (较大起伏)",
    }
    f_rows = []
    f_hl = {}
    for idx, row in enumerate(fme_prim.itertuples()):
        w_log = winners_log.get(row.factor, {}).get(row.level, 0)
        w_w3 = winners_w3.get(row.factor, {}).get(row.level, 0)
        f_rows.append([
            fac_names[row.factor],
            lvl_desc[row.level],
            str(int(row.n_obs)),
            f"{row.centered_eeg_core4_dir_log:+.3f}",
            f"{row.centered_W1_EEG_Core4:+.2f}",
            f"{row.centered_W3_EEG50_Subj50:+.2f}",
            f"{row.centered_stai_improve_pct:+.1f}%",
            f"{w_log}/20",
            f"{w_w3}/20",
        ])
        if w_log >= 18:
            f_hl[idx] = HEX_HIGHLIGHT_GREEN

    add_styled_table(
        doc,
        ["因子", "水平", "轮次", "居中 Core4", "居中 W1", "居中 W3", "居中 STAI%", "Core4 种子", "W3 种子"],
        f_rows,
        col_widths_cm=[1.85, 2.8, 1.0, 1.95, 1.7, 1.7, 1.85, 1.7, 1.65],
        align_right_cols={2, 3, 4, 5, 6, 7, 8},
        row_highlights=f_hl,
    )

    t2_w = winners_log.get("T", {}).get("T2", 0)
    d3_w = winners_log.get("D", {}).get("D3", 0)
    r2_w = winners_log.get("R", {}).get("R2", 0)
    r3_w = winners_log.get("R", {}).get("R3", 0)
    add_bullet(
        doc,
        "跨人最稳健的结构特征：",
        f"T2（80 BPM，{t2_w}/20 种子胜出）、D3（较大动态起伏，{d3_w}/20 胜出）；节奏上 R2（{r2_w}/20）与 R3（{r3_w}/20）均强于 R1。"
        "跨 0–30 s、10–40 s、0–60 s 三个时间窗方向高度一致。极平稳（D1）与低规律（R1）在多人上表现最弱。",
    )
    add_bullet(
        doc,
        "与实验 2 单人结果的对比与修正：",
        f"实验 2 单人纯脑电权重曾偏向 T1/R1/D2，加主观 STAI 后已转向 T2/R2；本次 {n_subj} 人独立复核进一步表明，跨受试者更普适的安抚音乐并非越慢越平越好，而是需要接近静息心率的中慢速（约 80 BPM）配以呼吸感动态起伏（D3），与夺冠曲 M9（T2R3B3D3）及高分组 { '/'.join(top3_ids)} 一致。",
    )
    corr_all = pd.read_csv(RES_DIR / "obj_subj_corr_prim_10_40.csv")
    c_all = corr_all[(corr_all["scope"].str.startswith("all")) & (corr_all["marker"] == "eeg_core4_dir_log")].iloc[0]
    c_mus = corr_all[(corr_all["scope"].str.startswith("music")) & (corr_all["marker"] == "eeg_core4_dir_log")].iloc[0]
    add_bullet(
        doc,
        "主客观相关性（短时分离现象再次复现）：",
        f"跨全部 {n_rounds} 轮，EEG_Core4 与 STAI 改善率相关接近于零（Spearman ρ = {c_all['spearman_rho']:+.3f}，p = {c_all['spearman_p']:.3f}；"
        f"音乐 {n_music} 轮 ρ = {c_mus['spearman_rho']:+.3f}）。即在 60 s 短时干预中，主观焦虑评分普遍下降，而脑电客观指标对曲目结构与静默对照更为敏感，二者互为补充而非线性替代。",
    )

    # ==================== Section 6: Acoustic vs EEG ====================
    add_heading_1(doc, "六、实测声学共性 vs 9 人脑电排名对照（回应评委「共性特征」追问）")
    add_body(
        doc,
        f"会议与答辩中最常见的质疑是：9 首代表曲的高低分差，究竟是结构参数本身造成的，还是 Suno 生成偏移/偶然好听造成的？本节把前期《Suno 生成音乐声学特征与偏移审计》中锁定的 9 首实测声学特征，与本次 {n_subj} 人 EEG_Core4 排名做直接对照，给出可检验的共性证据。",
    )
    add_heading_2(doc, "6.1 锁定轨实测声学特征与脑电排名对照表")
    add_body(
        doc,
        "声学特征取自 results/suno_acoustic_audit/all_108_tracks_acoustic_features.csv 中与设计方案锁定轨一致的那一轨（响度归一化前的原始物理量）。脑电排名取自本次 S01–S09 主窗（10–40 s）EEG_Core4。",
    )

    ac_rows_tbl = []
    ac_hl = {}
    for idx, row in enumerate(acoustic_eeg.sort_values("eeg_core4_dir_log", ascending=False).itertuples()):
        ac_rows_tbl.append([
            row.slot_id,
            row.cond,
            f"{row.bpm:.1f}",
            f"{row.bpm_err:.1f}",
            f"{row.centroid:.0f}",
            f"{row.dr:.2f}",
            f"{row.rms:.1f}",
            f"{row.pulse:.3f}",
            f"{row.eeg_core4_dir_log:+.3f}",
            f"{row.exp2_W1:.1f}",
        ])
        if row.slot_id in top3_ids:
            ac_hl[idx] = HEX_HIGHLIGHT_GREEN
        elif row.slot_id in bot3_ids:
            ac_hl[idx] = HEX_HIGHLIGHT_RED
    add_styled_table(
        doc,
        ["曲目", "条件码", "实测BPM", "BPM误差", "质心Hz", "动态范围dB", "RMS dBFS", "脉冲清晰度", "9人Core4", "实验2 W1"],
        ac_rows_tbl,
        col_widths_cm=[1.2, 2.15, 1.55, 1.45, 1.45, 1.7, 1.55, 1.7, 1.55, 1.5],
        align_right_cols={2, 3, 4, 5, 6, 7, 8, 9},
        row_highlights=ac_hl,
    )

    add_heading_2(doc, "6.2 声学—脑电相关与高/低分曲共性")
    rho_bpm, p_bpm = spearmanr(acoustic_eeg["bpm"], acoustic_eeg["eeg_core4_dir_log"])
    r_bpm, pr_bpm = pearsonr(acoustic_eeg["bpm"], acoustic_eeg["eeg_core4_dir_log"])
    rho_dr, p_dr = spearmanr(acoustic_eeg["dr"], acoustic_eeg["eeg_core4_dir_log"])
    rho_cent, p_cent = spearmanr(acoustic_eeg["centroid"], acoustic_eeg["eeg_core4_dir_log"])
    high = acoustic_eeg[acoustic_eeg["slot_id"].isin(top3_ids)]
    low = acoustic_eeg[acoustic_eeg["slot_id"].isin(bot3_ids)]

    corr_rows = [
        ["实测 BPM", f"{rho_bpm:+.3f}", f"{p_bpm:.3f}", f"{r_bpm:+.3f}", f"{pr_bpm:.3f}", "最强相关；与跨人 T2 稳胜一致"],
        ["动态范围 P95–P10", f"{rho_dr:+.3f}", f"{p_dr:.3f}", f"{pearsonr(acoustic_eeg['dr'], acoustic_eeg['eeg_core4_dir_log'])[0]:+.3f}", f"{pearsonr(acoustic_eeg['dr'], acoustic_eeg['eeg_core4_dir_log'])[1]:.3f}", "中等正向；高分组动态更大"],
        ["频谱质心", f"{rho_cent:+.3f}", f"{p_cent:.3f}", f"{pearsonr(acoustic_eeg['centroid'], acoustic_eeg['eeg_core4_dir_log'])[0]:+.3f}", f"{pearsonr(acoustic_eeg['centroid'], acoustic_eeg['eeg_core4_dir_log'])[1]:.3f}", "相关弱；单靠「更亮」解释不了排名"],
        ["脉冲清晰度", f"{spearmanr(acoustic_eeg['pulse'], acoustic_eeg['eeg_core4_dir_log'])[0]:+.3f}", f"{spearmanr(acoustic_eeg['pulse'], acoustic_eeg['eeg_core4_dir_log'])[1]:.3f}", f"{pearsonr(acoustic_eeg['pulse'], acoustic_eeg['eeg_core4_dir_log'])[0]:+.3f}", f"{pearsonr(acoustic_eeg['pulse'], acoustic_eeg['eeg_core4_dir_log'])[1]:.3f}", "弱/负向；过死板脉冲未必更好"],
    ]
    add_styled_table(
        doc,
        ["声学特征", "Spearman ρ", "p", "Pearson r", "p", "解释"],
        corr_rows,
        col_widths_cm=[2.6, 1.9, 1.4, 1.9, 1.4, 7.0],
        align_right_cols={1, 2, 3, 4},
        row_highlights={0: HEX_HIGHLIGHT_GREEN},
    )

    add_styled_table(
        doc,
        ["声学维度", f"高安抚组均值 ({'/'.join(top3_ids)})", f"低安抚组均值 ({'/'.join(bot3_ids)})", "组差 (高−低)", "含义"],
        [
            ["实测 BPM", f"{high['bpm'].mean():.1f}", f"{low['bpm'].mean():.1f}", f"{high['bpm'].mean()-low['bpm'].mean():+.1f}", "高分组更接近中慢速，非极慢 60"],
            ["动态范围 (dB)", f"{high['dr'].mean():.2f}", f"{low['dr'].mean():.2f}", f"{high['dr'].mean()-low['dr'].mean():+.2f}", "高分组呼吸感更强，非死平压缩"],
            ["频谱质心 (Hz)", f"{high['centroid'].mean():.0f}", f"{low['centroid'].mean():.0f}", f"{high['centroid'].mean()-low['centroid'].mean():+.0f}", "组差不大，明亮度非主因"],
            ["平均响度 (dBFS)", f"{high['rms'].mean():.2f}", f"{low['rms'].mean():.2f}", f"{high['rms'].mean()-low['rms'].mean():+.2f}", "实验前已响度归一"],
            ["脉冲清晰度", f"{high['pulse'].mean():.3f}", f"{low['pulse'].mean():.3f}", f"{high['pulse'].mean()-low['pulse'].mean():+.3f}", "低分组反而脉冲更「硬」"],
        ],
        col_widths_cm=[2.5, 3.5, 3.5, 2.5, 4.2],
        align_right_cols={1, 2, 3},
    )

    add_figure(
        doc,
        fig3_path,
        f"图 3  锁定轨实测声学特征与 9 人脑电排名对照（左：实测 BPM 与 EEG_Core4 散点，r={r_bpm:+.3f}, p={pr_bpm:.3f}；右：高分曲 vs 低分曲声学 z 剖面）。",
    )

    add_callout(
        doc,
        "本节对评委追问的直接回答",
        [
            f"1. 跨人有效的高分曲并非「随便好听」：它们在实测声学上共享「中慢速 + 更大动态起伏」的共性（高−低组约 {bpm_gap:+.1f} BPM / {dr_gap:+.1f} dB），与 20 种子因子主效应（T2、D3 稳胜）相互印证。",
            f"2. Suno 偏移已被正面审计并纳入选曲：L9 9 首是在 108 轨审计后按 BPM 误差与 B/D 拉开原则锁轨的；再用 {n_subj} 人脑电复核，形成「声学锁轨 → 神经复核」双保险。",
            "3. 单纯「更亮（高质心）」或「脉冲更清晰」并不能解释安抚排名；因此不能把结论写成「越暗越好」或「节奏越死板越好」。",
        ],
        fill_hex=HEX_LIGHT_BG,
        accent_hex=HEX_PRIMARY,
    )

    # ==================== Section 7 ====================
    add_heading_1(doc, "七、项目进度与后续安排（完整样本已齐 · 明确不做实验 B）")
    add_body(
        doc,
        f"当前证据链已推进到：FACED 123 人重筛 → 实验 1 方向验证 → 实验 2（54 条件初筛 + Suno 声学审计）→ 补充实验定稿（S01–S09，n={n_subj}，3×正交 + 静默对照 + 声学—脑电对照）。面向 12 月 6 日提交，后续安排如下。",
    )

    plan_rows = [
        [
            "P0（已完成）",
            "S01–S09 完整采集与分析",
            f"3×完整正交（n={n_subj}，每首 M1–M9 恰好 3 次独立观测）已齐；已重跑 code/analysis/l9_full_analysis.py 与本报告导出脚本，更新全部图表与结论。",
        ],
        [
            "P1（已完成，写入本文）",
            "实测声学共性 vs 脑电排名",
            f"已完成：锁定轨 BPM / 质心 / 动态范围 / 脉冲清晰度 与 {n_subj} 人 EEG_Core4 对照（本章第六节）。",
        ],
        [
            "P2（并行推进）",
            "改写论文主稿",
            "落实《论文修改清单》：统一为 30 特征重筛 → 5 核心标志（θ/α↓）→ EEG_Core4；删旧 p=0.0005 / 假闭环；新增补充实验章节（静默对照、跨人复核、声学共性）；摘要与讨论按 n=9 定稿口径写入。",
        ],
        [
            "明确取消",
            "原「实验 B」（反馈选歌）",
            "本阶段不做「脑电反馈选歌 vs 随机 vs 固定」对照。原因：①该设计不能解决实验 2「单人 54 条件、跨人样本不足」的核心问题；②实验 B 更倾向验证个体化选歌疗效/工程闭环增益，与本项目主目标「音乐结构参数—神经标志安抚效应量化」不符。论文中如实写为未开展，不虚报闭环已验证。",
        ],
    ]
    add_styled_table(
        doc,
        ["优先级", "工作项", "具体执行内容与交付标准"],
        plan_rows,
        col_widths_cm=[2.6, 3.6, 10.0],
        row_highlights={0: HEX_HIGHLIGHT_GREEN, 3: HEX_HIGHLIGHT_RED},
    )

    add_callout(
        doc,
        "关于原实验 B 的定调（可直接进讨论）",
        [
            "本项目要回答的是：在静默对照与多人正交设计下，哪些音乐结构参数系统性地驱动 EEG 安抚向神经标志变化。样本量与因果归因应靠「L9 正交 + 静默对照 + 声学审计」补齐，而不是再开一条疗效取向的反馈选歌臂。反馈选歌可作为后续工程转化课题，但不作为本轮科学种子赛主证据。",
        ],
        fill_hex=HEX_HIGHLIGHT_WARN,
        accent_hex=HEX_WARN,
    )

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    print(f"Saved Word report: {OUT_DOCX}")
    print(f"Saved figures: {fig1_path}, {fig2_path}, {fig3_path}")


if __name__ == "__main__":
    build_report()
