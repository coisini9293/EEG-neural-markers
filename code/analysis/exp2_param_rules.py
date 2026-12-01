"""实验二音乐参数档次划分规则（固定切点）与单曲实测函数。

规则正文见 docs/补充实验阶段相关/实验二音乐参数档次划分规则.md。
本模块是该规则的唯一代码实现：生成、筛选、归一化、复核都从这里取切点，
不允许在其他脚本里另写一份切点。

四个维度（实测量 → 档次）：
- T 速度      ：bpm_tempogram_45_110 （45–110 BPM 区间自相关峰值）  < 70 → T1，否则 T2
- R 节奏规律  ：rhythm_pulse_clarity （45–180 BPM 脉冲清晰度，0–1） ≤0.60 → R1，≤0.67 → R2，否则 R3
- B 音色明亮  ：spectral_centroid_mean_hz（有效段频谱质心均值，Hz） ≤620 → B1，≤740 → B2，否则 B3
- D 动态变化  ：dynamic_range_p95_p10_db（有效段 RMS 的 P95−P10，dB）≤14.8 → D1，≤16.5 → D2，否则 D3
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# ----------------------------------------------------------------------------
# 固定切点（生成新音乐之前写定，之后不得修改）
# ----------------------------------------------------------------------------
T_SPLIT_BPM = 70.0
R_CUTS = (0.60, 0.67)
B_CUTS_HZ = (620.0, 740.0)
D_CUTS_DB = (14.8, 16.5)

# 边界余量单位：用于给曲目打「离切点多远」的分，只影响选曲排序与标注，不影响归属
MARGIN_UNIT = {"T": 3.0, "R": 0.02, "B": 20.0, "D": 0.5}
MARGIN_SATURATE = 2.0  # 每个维度的余量得分上限（单位数），避免极端值胜出

# 选曲时长下限（秒）：低于此时长的曲目仅在别无选择时入选
MIN_DURATION_SEC = 50.0

# 响度归一化目标：有效段逐帧 RMS(dBFS) 的均值
TARGET_RMS_DB = -22.5

ALL_CELLS: list[str] = [
    f"T{t}R{r}B{b}D{d}"
    for t in (1, 2)
    for r in (1, 2, 3)
    for b in (1, 2, 3)
    for d in (1, 2, 3)
]


def _tri_level(x: float, cuts: tuple[float, float]) -> int:
    if x <= cuts[0]:
        return 1
    if x <= cuts[1]:
        return 2
    return 3


def classify(bpm: float, pulse: float, centroid_hz: float, dr_db: float) -> str:
    """由四个实测量得到组合码，如 T1R3B2D1。"""
    t = 1 if bpm < T_SPLIT_BPM else 2
    return f"T{t}R{_tri_level(pulse, R_CUTS)}B{_tri_level(centroid_hz, B_CUTS_HZ)}D{_tri_level(dr_db, D_CUTS_DB)}"


def _dist_to_band(x: float, cuts: tuple[float, float]) -> float:
    lvl = _tri_level(x, cuts)
    if lvl == 1:
        return cuts[0] - x
    if lvl == 3:
        return x - cuts[1]
    return min(x - cuts[0], cuts[1] - x)


def margin_units(bpm: float, pulse: float, centroid_hz: float, dr_db: float) -> dict[str, float]:
    """各维度到最近切点的距离（以 MARGIN_UNIT 为单位）。"""
    return {
        "T": abs(bpm - T_SPLIT_BPM) / MARGIN_UNIT["T"],
        "R": _dist_to_band(pulse, R_CUTS) / MARGIN_UNIT["R"],
        "B": _dist_to_band(centroid_hz, B_CUTS_HZ) / MARGIN_UNIT["B"],
        "D": _dist_to_band(dr_db, D_CUTS_DB) / MARGIN_UNIT["D"],
    }


def margin_score(bpm: float, pulse: float, centroid_hz: float, dr_db: float) -> float:
    """选曲得分：各维度余量（上限 2 个单位）之和，越大越稳妥地落在格子内部。"""
    m = margin_units(bpm, pulse, centroid_hz, dr_db)
    return float(sum(min(v, MARGIN_SATURATE) for v in m.values()))


BOUNDARY_UNITS = 0.5  # 任一维度距切点不足 0.5 个余量单位 ≈ 测量误差量级，标为边界曲


def is_boundary(bpm: float, pulse: float, centroid_hz: float, dr_db: float) -> bool:
    """任一维度距切点不足 BOUNDARY_UNITS 个余量单位即为边界曲（仅作标注与排序，不改变归属）。"""
    return min(margin_units(bpm, pulse, centroid_hz, dr_db).values()) < BOUNDARY_UNITS


def target_bpm_of(cell: str) -> int:
    return 60 if cell.startswith("T1") else 80


# ----------------------------------------------------------------------------
# 单曲实测（与 suno_acoustic_drift_audit.py 的口径一致）
# ----------------------------------------------------------------------------
def measure_mp3(path: str | Path) -> dict[str, Any]:
    """测一首 mp3 的四个分档量，以及响度、峰值、时长。口径同声学审计脚本。"""
    import librosa

    from suno_acoustic_drift_audit import ACTIVE_DB_THRESHOLD, SAMPLE_RATE, estimate_tempogram_bpm

    y, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    hop = 512
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
    rms_db = librosa.amplitude_to_db(rms + 1e-10, ref=1.0)
    active = rms_db > ACTIVE_DB_THRESHOLD
    if int(np.sum(active)) < 10:
        active = np.ones_like(rms_db, dtype=bool)
    act = rms_db[active]

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop)[0]
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    bpm, pulse = estimate_tempogram_bpm(onset_env, sr=sr, hop_length=hop)

    peak = float(np.max(np.abs(y))) if len(y) else 1e-10
    overall = float(np.sqrt(np.mean(y**2))) if len(y) else 1e-10
    return {
        "duration_sec": round(len(y) / sr, 2),
        "bpm": round(float(bpm), 2),
        "pulse": round(float(pulse), 4),
        "centroid_hz": round(float(np.mean(centroid[active])), 1),
        "dr_db": round(float(np.percentile(act, 95) - np.percentile(act, 10)), 2),
        "mean_rms_db": round(float(np.mean(act)), 2),
        "overall_rms_dbfs": round(float(20 * np.log10(max(overall, 1e-10))), 2),
        "peak_dbfs": round(float(20 * np.log10(max(peak, 1e-10))), 2),
    }


def classify_measured(m: dict[str, Any]) -> str:
    return classify(m["bpm"], m["pulse"], m["centroid_hz"], m["dr_db"])
