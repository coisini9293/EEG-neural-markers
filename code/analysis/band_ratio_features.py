"""五频带功率与全部双向比值特征。

频带与 FACED 官方特征提取一致：
  delta 1–4、theta 4–8、alpha 8–14、beta 14–30、gamma 30–47 Hz。

特征集合：
  1. 五个频带平均功率
  2. 五个频带 log10 功率
  3. 任意两频带比值 A/B 与 B/A（共 20 个）
"""

from __future__ import annotations

from itertools import permutations
from typing import Final

import numpy as np
from scipy.signal import welch

BAND_NAMES: Final = ("delta", "theta", "alpha", "beta", "gamma")
FREQUENCY_BANDS: Final = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 14.0),
    "beta": (14.0, 30.0),
    "gamma": (30.0, 47.0),
}
BAND_INDEX: Final = {name: index for index, name in enumerate(BAND_NAMES)}
EPSILON: Final = float(np.finfo(np.float64).tiny)


def feature_names() -> tuple[str, ...]:
    """返回固定顺序的全部特征名。"""
    powers = tuple(f"power_{name}" for name in BAND_NAMES)
    logs = tuple(f"log_{name}" for name in BAND_NAMES)
    ratios = tuple(
        f"{num}_over_{den}" for num, den in permutations(BAND_NAMES, 2)
    )
    return powers + logs + ratios


FEATURE_NAMES: Final = feature_names()


def powers_from_welch(
    data: np.ndarray,
    fs: float,
    *,
    nperseg: int | None = None,
) -> dict[str, float]:
    """对 (样本, 通道) 数据计算全局平均 Welch 频带功率。"""
    if data.ndim != 2:
        raise ValueError(f"期望二维 (样本,通道)，实际 {data.shape}")
    centered = data - np.mean(data, axis=0, keepdims=True)
    segment = nperseg or int(fs * 2)
    frequencies, psd = welch(
        centered,
        fs=fs,
        nperseg=min(segment, data.shape[0]),
        noverlap=min(segment, data.shape[0]) // 2,
        axis=0,
        detrend="constant",
        scaling="density",
    )
    out: dict[str, float] = {}
    for name, (low, high) in FREQUENCY_BANDS.items():
        mask = (frequencies >= low) & (frequencies < high)
        if not np.any(mask):
            raise ValueError(f"频带 {name} 在当前分辨率下无可用频点")
        channel_power = np.trapz(psd[mask], frequencies[mask], axis=0)
        out[name] = float(np.mean(channel_power))
    return out


def powers_from_band_vector(band_means: np.ndarray) -> dict[str, float]:
    """由长度为 5 的频带功率向量构造命名字典。"""
    vector = np.asarray(band_means, dtype=np.float64).ravel()
    if vector.shape != (5,):
        raise ValueError(f"期望长度 5 的频带向量，实际 {vector.shape}")
    return {name: float(vector[index]) for index, name in enumerate(BAND_NAMES)}


def features_from_powers(powers: dict[str, float]) -> dict[str, float]:
    """由五频带功率生成完整特征字典。"""
    missing = [name for name in BAND_NAMES if name not in powers]
    if missing:
        raise KeyError(f"缺少频带功率：{missing}")
    clipped = {name: max(float(powers[name]), EPSILON) for name in BAND_NAMES}
    features: dict[str, float] = {}
    for name in BAND_NAMES:
        features[f"power_{name}"] = clipped[name]
        features[f"log_{name}"] = float(np.log10(clipped[name]))
    for num, den in permutations(BAND_NAMES, 2):
        features[f"{num}_over_{den}"] = clipped[num] / clipped[den]
    return features


def feature_vector(features: dict[str, float]) -> np.ndarray:
    """按 FEATURE_NAMES 顺序输出向量。"""
    return np.asarray([features[name] for name in FEATURE_NAMES], dtype=np.float64)


def delta_features(
    after: dict[str, float],
    before: dict[str, float],
) -> dict[str, float]:
    """安抚后 − 安抚前（或低唤醒 − 高唤醒）。"""
    return {name: float(after[name] - before[name]) for name in FEATURE_NAMES}
