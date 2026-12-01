"""频带功率共波动网络特征。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.covariance import LedoitWolf

from self_network_states.config import AnalysisConfig
from self_network_states.features import StageFeatures


@dataclass(frozen=True)
class WindowFeature:
    """阶段内一个网络窗。"""

    subject_id: str
    stage_name: str
    start_second: int
    end_second: int
    feature: np.ndarray


def edge_indices(n_channels: int) -> tuple[np.ndarray, np.ndarray]:
    """相关矩阵上三角边索引。"""
    return np.triu_indices(n_channels, k=1)


def covariance_to_correlation(covariance: np.ndarray) -> np.ndarray:
    """协方差转相关。"""
    diagonal = np.sqrt(np.maximum(np.diag(covariance), 1e-12))
    correlation = covariance / np.outer(diagonal, diagonal)
    correlation = np.clip(correlation, -0.999999, 0.999999)
    np.fill_diagonal(correlation, 1.0)
    return correlation


def window_connectivity(window: np.ndarray) -> np.ndarray:
    """窗口 (channels, seconds, bands) -> Fisher-z 边向量。"""
    if window.ndim != 3:
        raise ValueError(f"window 期望三维，实际 {window.shape}")
    rows, cols = edge_indices(window.shape[0])
    features: list[np.ndarray] = []
    for band_index in range(window.shape[2]):
        series = window[:, :, band_index].T
        if not np.isfinite(series).all():
            raise ValueError("窗口含非有限值")
        covariance = LedoitWolf().fit(series).covariance_
        correlation = covariance_to_correlation(covariance)
        features.append(np.arctanh(correlation[rows, cols]))
    return np.concatenate(features).astype(np.float64)


def extract_windows(
    stage_features: StageFeatures,
    config: AnalysisConfig,
) -> list[WindowFeature]:
    """在单个阶段内提取不越界的网络窗。"""
    de = stage_features.de
    n_seconds = de.shape[1]
    starts = np.arange(
        0,
        n_seconds - config.network_window_seconds + 1,
        config.network_stride_seconds,
        dtype=np.int64,
    )
    windows: list[WindowFeature] = []
    for start in starts:
        end = int(start + config.network_window_seconds)
        feature = window_connectivity(de[:, start:end, :])
        windows.append(
            WindowFeature(
                subject_id=stage_features.subject_id,
                stage_name=stage_features.stage_name,
                start_second=int(start),
                end_second=end,
                feature=feature,
            )
        )
    return windows


def feature_to_matrices(
    feature: np.ndarray,
    n_channels: int,
    band_names: tuple[str, ...],
) -> dict[str, np.ndarray]:
    """Fisher-z 边向量还原为各频带相关矩阵。"""
    rows, cols = edge_indices(n_channels)
    n_edges = len(rows)
    expected = n_edges * len(band_names)
    if feature.shape != (expected,):
        raise ValueError(f"特征长度应为 {expected}，实际 {feature.shape}")
    matrices: dict[str, np.ndarray] = {}
    for band_position, band_name in enumerate(band_names):
        start = band_position * n_edges
        values = np.tanh(feature[start : start + n_edges])
        matrix = np.eye(n_channels, dtype=np.float64)
        matrix[rows, cols] = values
        matrix[cols, rows] = values
        matrices[band_name] = matrix
    return matrices


def mean_cofluctuation(feature: np.ndarray) -> float:
    """连续共波动轴：平均 Fisher-z。"""
    return float(np.mean(feature))
