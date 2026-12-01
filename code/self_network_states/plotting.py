"""结果可视化。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from self_network_states.config import MUSIC_CN, STAGE_CN


def _configure_chinese_font() -> None:
    candidates = [
        "PingFang SC",
        "Hiragino Sans GB",
        "Songti SC",
        "Heiti SC",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
    ]
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return


_configure_chinese_font()


def _save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".png"), dpi=180, bbox_inches="tight")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def plot_quality(rows: list[dict[str, object]], path: Path) -> None:
    subjects = sorted({str(row["subject_id"]) for row in rows})
    metrics = ["rail_rate", "alpha_rel_power", "duration_s", "near_duplicate_pairs"]
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for axis, metric in zip(axes.ravel(), metrics):
        values = [
            np.mean([float(row[metric]) for row in rows if row["subject_id"] == subject])
            for subject in subjects
        ]
        axis.bar(subjects, values, color="#4C78A8")
        axis.set_title(metric)
        axis.set_xlabel("被试")
    figure.suptitle("阶段级质控摘要")
    _save(figure, path)


def plot_stage_timeline(stage_rows: list[dict[str, object]], metric: str, path: Path) -> None:
    subjects = sorted({str(row["subject_id"]) for row in stage_rows})
    stages = list(dict.fromkeys(str(row["stage_name"]) for row in stage_rows))
    figure, axis = plt.subplots(figsize=(11, 4.8), layout="constrained")
    for subject in subjects:
        ys = []
        for stage in stages:
            match = [
                float(row[metric])
                for row in stage_rows
                if row["subject_id"] == subject and row["stage_name"] == stage
            ]
            ys.append(match[0] if match else np.nan)
        axis.plot(range(len(stages)), ys, marker="o", label=subject)
    axis.set_xticks(range(len(stages)), [STAGE_CN.get(s, s) for s in stages], rotation=30)
    axis.set_ylabel(metric)
    axis.set_title(f"八阶段时间线：{metric}")
    axis.legend(frameon=False)
    _save(figure, path)


def plot_centroids(
    matrices: dict[str, list[np.ndarray]],
    electrodes: tuple[str, ...],
    path: Path,
) -> None:
    n_states = len(next(iter(matrices.values())))
    bands = list(matrices)
    figure, axes = plt.subplots(
        n_states,
        len(bands),
        figsize=(4.2 * len(bands), 3.6 * n_states),
        squeeze=False,
        layout="constrained",
    )
    image = None
    for state_index in range(n_states):
        for band_index, band in enumerate(bands):
            axis = axes[state_index, band_index]
            image = axis.imshow(
                matrices[band][state_index],
                vmin=-1,
                vmax=1,
                cmap="coolwarm",
                aspect="equal",
            )
            axis.set_title(f"状态{state_index + 1} · {band}")
            ticks = np.arange(len(electrodes))
            if len(electrodes) <= 16:
                axis.set_xticks(ticks, electrodes, rotation=90, fontsize=7)
                axis.set_yticks(ticks, electrodes, fontsize=7)
    if image is not None:
        figure.colorbar(image, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02)
    figure.suptitle("频带功率共波动状态质心（相关矩阵）")
    _save(figure, path)


def plot_paired_deltas(pair_rows: list[dict[str, object]], metric: str, path: Path) -> None:
    musics = list(dict.fromkeys(str(row["music"]) for row in pair_rows))
    subjects = sorted({str(row["subject_id"]) for row in pair_rows})
    figure, axis = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
    x = np.arange(len(musics))
    width = 0.18
    for index, subject in enumerate(subjects):
        values = []
        for music in musics:
            match = [
                float(row[f"delta_{metric}"])
                for row in pair_rows
                if row["subject_id"] == subject and row["music"] == music
            ]
            values.append(match[0] if match else np.nan)
        axis.bar(x + (index - 1.5) * width, values, width=width, label=subject)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xticks(x, [MUSIC_CN.get(m, m) for m in musics])
    axis.set_ylabel(f"Δ {metric}（音乐 − 前段游戏）")
    axis.set_title(f"被试内配对变化：{metric}")
    axis.legend(frameon=False, ncol=4)
    _save(figure, path)


def plot_consistency(pair_rows: list[dict[str, object]], metric: str, path: Path) -> None:
    musics = list(dict.fromkeys(str(row["music"]) for row in pair_rows))
    figure, axis = plt.subplots(figsize=(8, 4.2), layout="constrained")
    positives = []
    means = []
    for music in musics:
        deltas = [
            float(row[f"delta_{metric}"])
            for row in pair_rows
            if row["music"] == music
        ]
        positives.append(sum(value > 0 for value in deltas) / len(deltas))
        means.append(float(np.mean(deltas)))
    axis.bar([MUSIC_CN.get(m, m) for m in musics], positives, color="#54A24B")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("正向变化被试比例")
    axis.set_title(f"方向一致性：{metric}")
    for index, mean in enumerate(means):
        axis.text(index, positives[index] + 0.03, f"meanΔ={mean:.3f}", ha="center", fontsize=8)
    _save(figure, path)


def plot_sensitivity(
    main_pairs: list[dict[str, object]],
    sens_pairs: list[dict[str, object]],
    metric: str,
    path: Path,
) -> None:
    musics = list(dict.fromkeys(str(row["music"]) for row in main_pairs))
    figure, axis = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    main_means = [
        float(
            np.mean(
                [
                    float(row[f"delta_{metric}"])
                    for row in main_pairs
                    if row["music"] == music
                ]
            )
        )
        for music in musics
    ]
    sens_means = [
        float(
            np.mean(
                [
                    float(row[f"delta_{metric}"])
                    for row in sens_pairs
                    if row["music"] == music
                ]
            )
        )
        for music in musics
    ]
    x = np.arange(len(musics))
    axis.bar(x - 0.18, main_means, width=0.35, label="主分析 common13")
    axis.bar(x + 0.18, sens_means, width=0.35, label="敏感性 full16 无S01")
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xticks(x, [MUSIC_CN.get(m, m) for m in musics])
    axis.set_ylabel(f"平均 Δ {metric}")
    axis.set_title("敏感性分析对比")
    axis.legend(frameon=False)
    _save(figure, path)


def plot_limitations(path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8.5, 4.5))
    axis.axis("off")
    text = (
        "解释边界\n\n"
        "1. 本结果是频带功率共波动状态，不是相位同步或因果网络。\n"
        "2. n=4，只支持探索性方向描述，不能宣称总体安抚疗效。\n"
        "3. 音乐顺序固定，风格与时间/疲劳混杂，不可做风格因果排序。\n"
        "4. 信号为相对单位；状态编号不代表好坏或放松等级。"
    )
    axis.text(0.02, 0.98, text, va="top", ha="left", fontsize=12, family="sans-serif")
    _save(figure, path)
