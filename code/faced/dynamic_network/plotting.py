"""共波动状态结果绘图。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_k_selection(rows: list[dict[str, float]], path: Path) -> None:
    """绘制 K 的 silhouette 与最小状态占比。"""
    k_values = [int(row["k"]) for row in rows]
    silhouettes = [row["silhouette"] for row in rows]
    minimum_occupancies = [row["minimum_occupancy"] for row in rows]
    figure, left = plt.subplots(figsize=(7.2, 4.5))
    right = left.twinx()
    left.plot(k_values, silhouettes, marker="o", label="Silhouette")
    right.plot(
        k_values,
        minimum_occupancies,
        marker="s",
        color="tab:orange",
        label="Minimum state occupancy",
    )
    left.set_xlabel("Number of states (K)")
    left.set_ylabel("Silhouette score")
    right.set_ylabel("Minimum occupancy")
    left.set_title("Discovery-set state-number selection")
    lines = left.lines + right.lines
    left.legend(lines, [line.get_label() for line in lines], frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_state_matrices(
    matrices: dict[str, np.ndarray],
    n_states: int,
    path: Path,
) -> None:
    """绘制匿名通道索引的状态质心相关矩阵。"""
    bands = list(matrices)
    n_channels = matrices[bands[0]].shape[-1]
    rows, cols = np.triu_indices(n_channels, k=1)
    values = np.concatenate(
        [matrices[band][:, rows, cols].ravel() for band in bands]
    )
    limit = float(np.quantile(np.abs(values), 0.98))
    limit = max(limit, 0.05)
    figure, axes = plt.subplots(
        n_states,
        len(bands),
        figsize=(4.0 * len(bands), 3.5 * n_states),
        squeeze=False,
        layout="constrained",
    )
    image = None
    for state in range(n_states):
        for band_index, band in enumerate(bands):
            axis = axes[state, band_index]
            image = axis.imshow(
                matrices[band][state],
                vmin=-limit,
                vmax=limit,
                cmap="coolwarm",
            )
            axis.set_title(f"State {state + 1} · {band}")
            axis.set_xlabel("Scalp channel index")
            axis.set_ylabel("Scalp channel index")
    if image is not None:
        figure.colorbar(
            image,
            ax=axes.ravel().tolist(),
            label="Correlation",
            orientation="horizontal",
            fraction=0.04,
            pad=0.05,
        )
    figure.suptitle("DE band-power co-fluctuation state centroids")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_valence_occupancy(
    positive: np.ndarray,
    negative: np.ndarray,
    path: Path,
) -> None:
    """绘制验证集中正负情绪状态占比均值及标准误。"""
    n_states = positive.shape[1]
    x = np.arange(n_states)
    width = 0.36
    positive_se = positive.std(axis=0, ddof=1) / np.sqrt(positive.shape[0])
    negative_se = negative.std(axis=0, ddof=1) / np.sqrt(negative.shape[0])
    figure, axis = plt.subplots(figsize=(8, 4.8))
    axis.bar(
        x - width / 2,
        negative.mean(axis=0),
        width,
        yerr=negative_se,
        label="Negative videos",
        capsize=3,
    )
    axis.bar(
        x + width / 2,
        positive.mean(axis=0),
        width,
        yerr=positive_se,
        label="Positive videos",
        capsize=3,
    )
    axis.set_xticks(x, [f"State {state + 1}" for state in x])
    axis.set_xlabel("Fixed state learned from discovery subjects")
    axis.set_ylabel("Fractional occupancy")
    axis.set_title("Validation-set state occupancy by valence")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_emotion_composition(
    emotion_names: list[str],
    composition: np.ndarray,
    path: Path,
) -> None:
    """绘制九类情绪的平均状态组成。"""
    figure, axis = plt.subplots(figsize=(10, 5.4))
    bottom = np.zeros(len(emotion_names))
    for state in range(composition.shape[1]):
        axis.bar(
            emotion_names,
            composition[:, state],
            bottom=bottom,
            label=f"State {state + 1}",
        )
        bottom += composition[:, state]
    axis.set_xlabel("Emotion category")
    axis.set_ylabel("Mean fractional occupancy")
    axis.set_title("State composition across nine FACED emotions")
    axis.tick_params(axis="x", rotation=30)
    axis.legend(frameon=False, ncol=composition.shape[1])
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)
