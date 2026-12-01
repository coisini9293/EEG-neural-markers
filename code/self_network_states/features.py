"""滤波、差分熵与频谱神经标志。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from self_network_states.config import AnalysisConfig
from self_network_states.io import StageSegment


@dataclass(frozen=True)
class StageFeatures:
    """单阶段秒级特征。"""

    subject_id: str
    stage_name: str
    de: np.ndarray  # (channels, seconds, bands)
    band_power: np.ndarray  # (channels, seconds, bands)
    channel_names: tuple[str, ...]
    electrode_names: tuple[str, ...]


def bandpass_notch(
    data: np.ndarray,
    fs: int,
    low: float,
    high: float,
    notch: float,
) -> np.ndarray:
    """零相位带通与工频陷波。"""
    nyq = fs / 2.0
    b_bp, a_bp = signal.butter(4, [low / nyq, high / nyq], btype="band")
    filtered = signal.filtfilt(b_bp, a_bp, data, axis=-1)
    b_n, a_n = signal.iirnotch(notch / nyq, Q=30.0)
    return signal.filtfilt(b_n, a_n, filtered, axis=-1)


def _band_de_power(
    second: np.ndarray,
    fs: int,
    bands: tuple[tuple[float, float], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """对 1 秒多通道数据计算各频带 DE 与功率。"""
    n_channels = second.shape[0]
    de = np.zeros((n_channels, len(bands)), dtype=np.float64)
    power = np.zeros((n_channels, len(bands)), dtype=np.float64)
    nyq = fs / 2.0
    for band_index, (low, high) in enumerate(bands):
        b, a = signal.butter(4, [low / nyq, min(high, nyq - 1e-6) / nyq], btype="band")
        filtered = signal.filtfilt(b, a, second, axis=-1)
        variance = np.var(filtered, axis=-1) + 1e-12
        power[:, band_index] = variance
        de[:, band_index] = 0.5 * np.log(2.0 * np.pi * np.e * variance)
    return de, power


def extract_stage_features(
    stage: StageSegment,
    config: AnalysisConfig,
) -> StageFeatures:
    """滤波后按非重叠 1 秒窗提取 DE/功率。"""
    filtered = bandpass_notch(
        stage.data_uv_proxy,
        fs=config.sample_rate,
        low=config.filter_band_hz[0],
        high=config.filter_band_hz[1],
        notch=config.notch_hz,
    )
    samples_per_sec = config.sample_rate * config.de_window_seconds
    n_seconds = filtered.shape[1] // samples_per_sec
    if n_seconds < config.network_window_seconds:
        raise ValueError(
            f"{stage.subject_id}/{stage.stage_name} 秒数不足网络窗长"
        )

    de = np.zeros(
        (filtered.shape[0], n_seconds, len(config.band_names)),
        dtype=np.float64,
    )
    power = np.zeros_like(de)
    for second_index in range(n_seconds):
        start = second_index * samples_per_sec
        end = start + samples_per_sec
        de[:, second_index, :], power[:, second_index, :] = _band_de_power(
            filtered[:, start:end],
            config.sample_rate,
            config.band_limits_hz,
        )
    return StageFeatures(
        subject_id=stage.subject_id,
        stage_name=stage.stage_name,
        de=de,
        band_power=power,
        channel_names=stage.channel_names,
        electrode_names=stage.electrode_names,
    )


def spectral_markers(power: np.ndarray) -> dict[str, float]:
    """由秒级功率计算阶段级 β/α、θ/α、α_log。"""
    # power: (channels, seconds, bands) with theta/alpha/beta
    theta = power[:, :, 0].mean()
    alpha = power[:, :, 1].mean() + 1e-12
    beta = power[:, :, 2].mean()
    return {
        "beta_alpha": float(beta / alpha),
        "theta_alpha": float(theta / alpha),
        "alpha_log": float(np.log(alpha)),
    }
