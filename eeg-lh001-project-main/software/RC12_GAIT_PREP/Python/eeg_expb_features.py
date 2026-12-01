"""实验B · EEG 特征：设备时标帧 → 2 s 不重叠历元 → 通道平均 θ/α → 窗口聚合 → z（规定 §四、§六）。

重要口径（写进数据，避免误解）
- 本模块的 θ/α 是「在线近似」：用于质量门与 V2 的在线更新。正式分析以 eeg_expb_analysis.py
  对 raw_eg23.bin 离线重算为准（同一份代码路径，只是输入来源不同）。
- 全程只使用设备时间戳与槽位偏移，不使用 Wi-Fi 到达时间；不插值伪造缺口——有缺口的历元直接判为无效。
- 单位：码值 → µV 采用 code × 2.5e6 / (gain × 8388607)，与 eeg_timing_analysis.py 一致。
- 聚合时不替无效历元补值；有效历元占比不足 min_valid_ratio 则整窗判为无效，z 不被伪造。
"""
from __future__ import annotations

import math
import threading
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.signal import welch

N_CH = 16
FULL_SCALE = 8388607


def codes_to_uv(codes: np.ndarray, gain: float) -> np.ndarray:
    """ADC 码值 → µV。"""
    return np.asarray(codes, dtype=float) * 2.5e6 / (gain * FULL_SCALE)


class FrameStore:
    """线程安全的帧缓存：接收线程 append，分析线程 slice。只存设备时标、槽位偏移与码值。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._start: list[int] = []
        self._off: list[tuple[int, ...]] = []
        self._codes: list[tuple[int, ...]] = []

    def append(self, start_us: int, offsets: Sequence[int], codes: Sequence[int]) -> None:
        if len(codes) != N_CH or len(offsets) != 8:
            raise ValueError("帧结构错误：需要 16 个通道码和 8 个槽位偏移")
        with self._lock:
            self._start.append(int(start_us))
            self._off.append(tuple(int(o) for o in offsets))
            self._codes.append(tuple(int(c) for c in codes))

    def append_frame(self, f: Sequence[Any]) -> None:
        """直接接收 EG23 解析后的帧元组（f[2]=起始µs，f[7:15]=偏移，f[15:31]=码值）。"""
        self.append(f[2], f[7:15], f[15:31])

    def __len__(self) -> int:
        with self._lock:
            return len(self._start)

    def last_start_us(self) -> int | None:
        with self._lock:
            return self._start[-1] if self._start else None

    def slice(self, begin_us: int, end_us: int, pad_us: int = 20000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回 [begin-pad, end+pad] 内的 (start, offsets, codes) 数组副本。"""
        with self._lock:
            start = np.array(self._start, dtype=np.int64)
            if start.size == 0:
                return start, np.zeros((0, 8), np.int64), np.zeros((0, N_CH), np.int64)
            mask = (start >= begin_us - pad_us) & (start <= end_us + pad_us)
            idx = np.flatnonzero(mask)
            lo, hi = (idx[0], idx[-1] + 1) if idx.size else (0, 0)
            return (start[lo:hi].copy(), np.array(self._off[lo:hi], dtype=np.int64).reshape(-1, 8),
                    np.array(self._codes[lo:hi], dtype=np.int64).reshape(-1, N_CH))


def _invalid(reason: str, **extra: Any) -> dict[str, Any]:
    return {"valid": False, "reason": reason, "theta_alpha": None, "p_theta": None, "p_alpha": None,
            "p_total": None, "active_channels": 0, **extra}


def epoch_features(start_us: np.ndarray, offsets: np.ndarray, codes: np.ndarray,
                   begin_us: int, end_us: int, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """一个历元 [begin_us, end_us) 的 θ/α 与质量指标。任何质量问题 → valid=False 并写明原因。"""
    if start_us.size < 8:
        return _invalid("frames_missing")
    dts = np.diff(start_us)
    if np.any(dts <= 0):
        return _invalid("timestamps_not_increasing")
    if start_us[0] > begin_us + 2 * np.median(dts) or start_us[-1] < end_us - 2 * np.median(dts):
        return _invalid("window_not_covered")
    if np.max(dts) > cfg["max_gap_factor"] * np.median(dts):
        return _invalid("frame_gap")
    inside = int(np.sum((start_us >= begin_us) & (start_us < end_us)))
    # 采样率不是固定常数：用实测中位帧间隔换算窗内期望帧数
    expected_inside = (end_us - begin_us) / float(np.median(dts))
    if inside < 0.9 * expected_inside:
        return _invalid("too_few_frames", frames=inside, expected=int(expected_inside))
    hz = 1e6 / float(np.median(dts))
    n = int(round((end_us - begin_us) / 1e6 * hz))
    grid = begin_us + np.arange(n) * (1e6 / hz)
    uv = codes_to_uv(codes, cfg["gain"])
    rail = np.abs(codes) >= cfg["near_rail_fraction"] * FULL_SCALE
    theta, alpha, total = cfg["theta_band_hz"], cfg["alpha_band_hz"], cfg["total_band_hz"]
    rms_lo, rms_hi = cfg["active_rms_uv_range"]
    p_t, p_a, p_all = [], [], []
    for ch in range(N_CH):
        if np.any(rail[:, ch]):
            continue
        t_ch = start_us + offsets[:, ch % 8]
        if np.any(np.diff(t_ch) <= 0):
            continue
        x = np.interp(grid, t_ch, uv[:, ch])
        freq, psd = welch(x, fs=hz, window="hann", nperseg=len(x), detrend="linear")
        df = freq[1] - freq[0]

        def band(lo_hi: Sequence[float]) -> float:
            m = (freq >= lo_hi[0]) & (freq < lo_hi[1])
            return float(np.sum(psd[m]) * df)
        p_total = band(total)
        rms = math.sqrt(p_total)
        if not (rms_lo <= rms <= rms_hi) or not math.isfinite(rms):
            continue
        p_t.append(band(theta))
        p_a.append(band(alpha))
        p_all.append(p_total)
    if len(p_t) < cfg["min_active_channels"]:
        return _invalid("too_few_active_channels", active_channels=len(p_t))
    pt, pa, pall = float(np.mean(p_t)), float(np.mean(p_a)), float(np.mean(p_all))
    if not (pt > 0 and pa > 0):
        return _invalid("nonpositive_band_power", active_channels=len(p_t))
    return {"valid": True, "reason": "", "theta_alpha": math.log(pt / pa), "p_theta": pt, "p_alpha": pa,
            "p_total": pall, "active_channels": len(p_t), "fs_hz": hz}


def compute_epochs(store: FrameStore, begin_us: int, end_us: int, cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """把 [begin_us, end_us) 切成不重叠历元；t_sec 为历元起点相对阶段起点的秒数。"""
    length = int(round(cfg["epoch_seconds"] * 1e6))
    step = int(round(cfg["epoch_interval_sec"] * 1e6))
    start, off, codes = store.slice(begin_us, end_us)
    epochs: list[dict[str, Any]] = []
    s = begin_us
    while s + length <= end_us:
        e = s + length
        m = (start >= s - 20000) & (start <= e + 20000)
        feat = epoch_features(start[m], off[m], codes[m], s, e, cfg)
        epochs.append({"t_sec": (s - begin_us) / 1e6, "begin_us": s, "end_us": e, **feat})
        s += step
    return epochs


def aggregate_window(epochs: Sequence[Mapping[str, Any]], window: Sequence[float], cfg: Mapping[str, Any]) -> dict[str, Any]:
    """窗口 [t0,t1) 内有效历元的 θ/α 均值；有效占比 < min_valid_ratio → 整窗无效。"""
    t0, t1 = window
    in_win = [e for e in epochs if t0 <= e["t_sec"] < t1]
    expected = max(1, int(round((t1 - t0) / cfg["epoch_interval_sec"])))
    valid = [e for e in in_win if e["valid"]]
    ratio = len(valid) / expected
    ok = len(valid) > 0 and ratio >= cfg["min_valid_ratio"]
    return {
        "window": [t0, t1], "n_expected": expected, "n_epochs": len(in_win), "n_valid": len(valid),
        "valid_ratio": ratio, "valid": ok,
        "theta_alpha": float(np.mean([e["theta_alpha"] for e in valid])) if ok else None,
        "mean_active_channels": float(np.mean([e["active_channels"] for e in valid])) if valid else 0.0,
        "reasons": sorted({e["reason"] for e in in_win if not e["valid"]}),
    }


def round_eeg(baseline_epochs: Sequence[Mapping[str, Any]], stim_epochs: Sequence[Mapping[str, Any]],
              baseline_len: float, stim_windows: Sequence[Sequence[float]], primary: Sequence[float],
              cfg: Mapping[str, Any]) -> dict[str, Any]:
    """z = log(θ/α)_pre − log(θ/α)_stim（正值 = θ/α 下降 = 方向化改善）；主窗与敏感性窗。"""
    pre = aggregate_window(baseline_epochs, [0.0, baseline_len], cfg)
    primary_key = list(map(float, primary))
    # 主窗口放在第一位，敏感性窗口随后；与主窗口重复的不再重复计算
    all_windows = [list(primary)] + [w for w in stim_windows if list(map(float, w)) != primary_key]
    windows = [aggregate_window(stim_epochs, w, cfg) for w in all_windows]
    zs = []
    for w in windows:
        ok = pre["valid"] and w["valid"]
        zs.append({"window": w["window"], "valid": ok,
                   "z": pre["theta_alpha"] - w["theta_alpha"] if ok else None, "stim_agg": w})
    main = next((z for z in zs if list(map(float, z["window"])) == primary_key), None)
    return {"baseline": pre, "windows": zs, "primary": main,
            "z": main["z"] if main else None, "z_valid": bool(main and main["valid"]),
            "online_note": "在线近似；正式 θ/α 以离线重算为准"}
