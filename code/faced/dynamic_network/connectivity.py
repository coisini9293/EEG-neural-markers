"""由每秒 DE 序列估计滑窗频带功率共波动网络。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.covariance import LedoitWolf


@dataclass(frozen=True)
class ConnectivityConfig:
    """共波动网络参数。"""

    window_seconds: int = 15
    stride_seconds: int = 1
    n_channels: int = 30
    band_indices: tuple[int, ...] = (1, 2, 3)
    band_names: tuple[str, ...] = ("theta", "alpha", "beta")

    def __post_init__(self) -> None:
        if self.window_seconds < 3:
            raise ValueError("window_seconds 必须至少为 3")
        if self.stride_seconds < 1:
            raise ValueError("stride_seconds 必须至少为 1")
        if len(self.band_indices) != len(self.band_names):
            raise ValueError("band_indices 与 band_names 长度必须一致")


def window_starts(
    n_seconds: int,
    window_seconds: int,
    stride_seconds: int,
) -> np.ndarray:
    """返回不越过单个视频边界的窗口起点。"""
    if window_seconds > n_seconds:
        raise ValueError("窗口长度不能超过视频时长")
    return np.arange(
        0,
        n_seconds - window_seconds + 1,
        stride_seconds,
        dtype=np.int64,
    )


def edge_indices(n_channels: int) -> tuple[np.ndarray, np.ndarray]:
    """返回相关矩阵上三角边索引。"""
    return np.triu_indices(n_channels, k=1)


def covariance_to_correlation(covariance: np.ndarray) -> np.ndarray:
    """将协方差矩阵安全转换为相关矩阵。"""
    diagonal = np.sqrt(np.maximum(np.diag(covariance), 1e-12))
    correlation = covariance / np.outer(diagonal, diagonal)
    correlation = np.clip(correlation, -0.999999, 0.999999)
    np.fill_diagonal(correlation, 1.0)
    return correlation


def window_connectivity(
    window: np.ndarray,
    band_indices: tuple[int, ...],
) -> np.ndarray:
    """计算一个窗口的多频带 Fisher-z 共波动边。

    参数:
        window: (通道, 秒, 频带) 的 DE 数据。
        band_indices: 需要计算的频带索引。
    """
    if window.ndim != 3:
        raise ValueError(f"window 期望 3 维，实际 {window.shape}")
    rows, cols = edge_indices(window.shape[0])
    features: list[np.ndarray] = []
    for band_index in band_indices:
        series = window[:, :, band_index].T
        if not np.isfinite(series).all():
            raise ValueError("窗口包含非有限 DE 值")
        covariance = LedoitWolf().fit(series).covariance_
        correlation = covariance_to_correlation(covariance)
        features.append(np.arctanh(correlation[rows, cols]))
    return np.concatenate(features).astype(np.float32)


def extract_window_features(
    cube: np.ndarray,
    config: ConnectivityConfig,
    stride_seconds: int | None = None,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """从单被试特征立方体提取全部试次内窗口。

    返回:
        features: (窗口, 频带×边)。
        metadata: (视频索引, 起始秒, 结束秒)。
    """
    if cube.ndim != 4:
        raise ValueError(f"cube 期望 (视频,通道,秒,频带)，实际 {cube.shape}")
    if cube.shape[1] < config.n_channels:
        raise ValueError("输入通道数少于配置要求")
    if max(config.band_indices) >= cube.shape[3]:
        raise ValueError("频带索引超出输入范围")

    stride = stride_seconds or config.stride_seconds
    starts = window_starts(cube.shape[2], config.window_seconds, stride)
    features: list[np.ndarray] = []
    metadata: list[tuple[int, int, int]] = []
    scalp = cube[:, : config.n_channels, :, :]
    for video_index in range(scalp.shape[0]):
        for start in starts:
            end = int(start + config.window_seconds)
            features.append(
                window_connectivity(
                    scalp[video_index, :, int(start) : end, :],
                    config.band_indices,
                )
            )
            metadata.append((video_index, int(start), end))
    return np.stack(features), metadata


def feature_to_matrices(
    feature: np.ndarray,
    config: ConnectivityConfig,
) -> dict[str, np.ndarray]:
    """把 Fisher-z 边向量还原为按频带命名的相关矩阵。"""
    rows, cols = edge_indices(config.n_channels)
    n_edges = len(rows)
    expected = n_edges * len(config.band_indices)
    if feature.shape != (expected,):
        raise ValueError(f"质心长度应为 {expected}，实际 {feature.shape}")

    matrices: dict[str, np.ndarray] = {}
    for band_position, band_name in enumerate(config.band_names):
        start = band_position * n_edges
        values = np.tanh(feature[start : start + n_edges])
        matrix = np.eye(config.n_channels, dtype=np.float64)
        matrix[rows, cols] = values
        matrix[cols, rows] = values
        matrices[band_name] = matrix
    return matrices
