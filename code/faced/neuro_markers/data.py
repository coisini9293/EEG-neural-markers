"""从 FACED DE/PSD 特征计算三项神经标志（β/α、θ/α、α 对数功率）。

主分析对象：九类 FACED 真实情绪标签。
默认特征：DE 还原的频带方差代理；默认通道：前 30 个头皮通道（排除 A1/A2）。
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.io import loadmat

# FACED 频段顺序（与 features_extract.py / 论文一致）
BAND_DELTA, BAND_THETA, BAND_ALPHA, BAND_BETA, BAND_GAMMA = 0, 1, 2, 3, 4

# 九类情绪 → 视频索引（标准顺序，每类 3 段；中性 4 段）
EMOTION_VIDEOS: dict[str, list[int]] = {
    "Anger": [0, 1, 2],
    "Disgust": [3, 4, 5],
    "Fear": [6, 7, 8],
    "Sadness": [9, 10, 11],
    "Neutral": [12, 13, 14, 15],
    "Amusement": [16, 17, 18],
    "Inspiration": [19, 20, 21],
    "Joy": [22, 23, 24],
    "Tenderness": [25, 26, 27],
}

EMOTION_ORDER = [
    "Anger",
    "Disgust",
    "Fear",
    "Sadness",
    "Neutral",
    "Amusement",
    "Inspiration",
    "Joy",
    "Tenderness",
]

EMOTION_CN = {
    "Anger": "愤怒",
    "Disgust": "厌恶",
    "Fear": "恐惧",
    "Sadness": "悲伤",
    "Neutral": "中性",
    "Amusement": "娱乐",
    "Inspiration": "激励",
    "Joy": "喜悦",
    "Tenderness": "温情",
}

# 保留旧四梯度接口，仅用于兼容旧脚本；不再作为主分析
GRADIENT_GROUPS: dict[str, list[str]] = {
    "calm_high": ["Tenderness", "Inspiration"],
    "calm_mid": ["Joy", "Amusement"],
    "neutral": ["Neutral"],
    "stress_high": ["Anger", "Disgust", "Fear", "Sadness"],
}

SCORE_NAMES = (
    "Joy",
    "Tenderness",
    "Inspiration",
    "Amusement",
    "Anger",
    "Disgust",
    "Fear",
    "Sadness",
    "Arousal",
    "Valence",
    "Familiarity",
    "Liking",
)

# 与官方 SVM / 相关分析一致：前 30 个头皮通道
DEFAULT_N_CHANNELS = 30


def default_feature_dir(feature: str = "de") -> Path:
    """功能：返回 FACED DE/PSD 特征目录。"""
    root = Path(__file__).resolve().parents[1] / "EEG_Features"
    return root / ("DE" if feature.lower() == "de" else "PSD")


def default_psd_dir() -> Path:
    """功能：兼容旧接口，返回 PSD 目录。"""
    return default_feature_dir("psd")


def default_remarks_dir() -> Path:
    """功能：返回主观评分 After_remarks 目录。"""
    return (
        Path(__file__).resolve().parents[1]
        / "Code"
        / "Validation"
        / "Classification_validation"
        / "Svm_analysis"
        / "After_remarks"
    )


def list_feature_files(feature: str = "de", feature_dir: Path | None = None) -> list[Path]:
    """功能：按被试编号排序列出特征 pkl。"""
    root = feature_dir or default_feature_dir(feature)
    files = sorted(root.glob("sub*.pkl*"))
    if not files:
        raise FileNotFoundError(f"未找到特征文件: {root}")
    return files


def list_psd_files(psd_dir: Path | None = None) -> list[Path]:
    """功能：兼容旧接口。"""
    return list_feature_files("psd", psd_dir)


def load_feature_cube(path: Path) -> np.ndarray:
    """功能：读取单被试特征立方体 (28, 32, 30, 5)。"""
    with path.open("rb") as f:
        arr = np.asarray(pickle.load(f), dtype=np.float64)
    if arr.shape != (28, 32, 30, 5):
        raise ValueError(f"{path.name} 期望 (28,32,30,5)，实际 {arr.shape}")
    return arr


def load_psd(path: Path) -> np.ndarray:
    """功能：兼容旧接口，读取 PSD。"""
    return load_feature_cube(path)


def de_to_band_power(de: np.ndarray) -> np.ndarray:
    """功能：由 DE 还原近似频段功率（var = exp(2·DE)/(2πe)）。"""
    return np.exp(2.0 * de) / (2.0 * np.pi * np.e)


def markers_from_band_power(theta: float, alpha: float, beta: float) -> dict[str, float]:
    """功能：由频段功率组合成三项神经标志。"""
    theta = float(theta) + 1e-12
    alpha = float(alpha) + 1e-12
    beta = float(beta) + 1e-12
    return {
        "beta_alpha": beta / alpha,
        "theta_alpha": theta / alpha,
        "alpha_log": float(np.log10(alpha)),
    }


def video_markers_from_power(
    power: np.ndarray,
    n_channels: int = DEFAULT_N_CHANNELS,
) -> np.ndarray:
    """功能：功率立方体 → 每视频三项标志 (28, 3)。

    聚合顺序：先对选定通道与 30 秒取均值，得到视频级 θ/α/β，再计算比值。
    这是全局功率比（mean(β)/mean(α)），不是每秒比值的平均。
    """
    if power.ndim != 4:
        raise ValueError(f"power 期望 (视频,通道,秒,频段)，实际 {power.shape}")
    if power.shape[1] < n_channels:
        raise ValueError(f"通道数不足：需要 {n_channels}，实际 {power.shape[1]}")
    scalp = power[:, :n_channels, :, :]
    band_mean = scalp.mean(axis=(1, 2))
    out = np.zeros((28, 3), dtype=np.float64)
    for vid in range(28):
        m = markers_from_band_power(
            theta=band_mean[vid, BAND_THETA],
            alpha=band_mean[vid, BAND_ALPHA],
            beta=band_mean[vid, BAND_BETA],
        )
        out[vid] = [m["beta_alpha"], m["theta_alpha"], m["alpha_log"]]
    return out


def video_markers(psd: np.ndarray) -> np.ndarray:
    """功能：兼容旧接口（相对 PSD）。"""
    return video_markers_from_power(psd)


def feature_to_video_markers(
    cube: np.ndarray,
    feature: str,
    n_channels: int = DEFAULT_N_CHANNELS,
) -> np.ndarray:
    """功能：按特征类型把立方体转为视频级三项标志。"""
    if feature.lower() == "de":
        return video_markers_from_power(de_to_band_power(cube), n_channels=n_channels)
    if feature.lower() == "psd":
        return video_markers_from_power(cube, n_channels=n_channels)
    raise ValueError(f"未知 feature: {feature}")


def group_mean_markers(video_m: np.ndarray, emotions: list[str]) -> np.ndarray:
    """功能：按情绪名列表对视频标志取平均，返回 (3,)。"""
    vids: list[int] = []
    for name in emotions:
        vids.extend(EMOTION_VIDEOS[name])
    return video_m[vids].mean(axis=0)


def load_subject_scores(remarks_dir: Path, subject_id: int) -> tuple[np.ndarray, np.ndarray]:
    """功能：读取主观评分；返回 scores(28,12) 与 1-based vid_order(28,)。"""
    path = remarks_dir / f"sub{subject_id:03d}" / "After_remarks.mat"
    records = loadmat(path, squeeze_me=True, struct_as_record=False)["After_remark"]
    records = np.ravel(records)
    scores = np.zeros((28, 12), dtype=np.float64)
    vids = np.zeros(28, dtype=np.int64)
    for i, rec in enumerate(records):
        score = np.asarray(rec.score, dtype=np.float64).ravel()
        if score.shape[0] != 12:
            raise ValueError(f"{path} 第 {i} 段评分长度异常: {score.shape}")
        scores[i] = score
        vids[i] = int(rec.vid)
    order = vids - 1
    if set(order.tolist()) != set(range(28)):
        raise ValueError(f"{path} 视频编号不完整: {vids.tolist()}")
    standard = np.zeros_like(scores)
    standard[order] = scores
    return standard, vids


def compute_delta(after: np.ndarray, before: np.ndarray) -> np.ndarray:
    """功能：Δ = after - before。"""
    return after - before


def build_emotion_tables(
    max_subjects: int | None = None,
    feature: str = "de",
    feature_dir: Path | None = None,
    remarks_dir: Path | None = None,
    n_channels: int = DEFAULT_N_CHANNELS,
) -> dict[str, np.ndarray | list[str] | str | int]:
    """功能：汇总九类情绪神经标志与主观评分。

    返回：
      markers_by_emotion: (被试, 9情绪, 3标志)
      video_markers: (被试, 28视频, 3标志)
      arousal/valence: (被试, 28)
      within_r_*: 被试内相关
    """
    files = list_feature_files(feature, feature_dir)
    rem_dir = remarks_dir or default_remarks_dir()
    if max_subjects is not None:
        files = files[: max(1, max_subjects)]

    emotion_rows: list[np.ndarray] = []
    video_rows: list[np.ndarray] = []
    arousal_rows: list[np.ndarray] = []
    valence_rows: list[np.ndarray] = []
    within_r_ba_ar: list[float] = []
    within_r_ta_ar: list[float] = []
    within_r_al_ar: list[float] = []
    within_r_ba_va: list[float] = []
    within_r_ta_va: list[float] = []
    within_r_al_va: list[float] = []
    sids: list[int] = []

    def _safe_r(x: np.ndarray, y: np.ndarray) -> float:
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            return float("nan")
        return float(np.corrcoef(x, y)[0, 1])

    for path in files:
        stem = path.name.split(".")[0]
        sid = int(stem.replace("sub", ""))
        cube = load_feature_cube(path)
        vm = feature_to_video_markers(cube, feature, n_channels=n_channels)
        scores, _ = load_subject_scores(rem_dir, sid)
        arousal = scores[:, 8]
        valence = scores[:, 9]

        by_emotion = np.stack(
            [vm[EMOTION_VIDEOS[name]].mean(axis=0) for name in EMOTION_ORDER],
            axis=0,
        )
        emotion_rows.append(by_emotion)
        video_rows.append(vm)
        arousal_rows.append(arousal)
        valence_rows.append(valence)

        within_r_ba_ar.append(_safe_r(vm[:, 0], arousal))
        within_r_ta_ar.append(_safe_r(vm[:, 1], arousal))
        within_r_al_ar.append(_safe_r(vm[:, 2], arousal))
        within_r_ba_va.append(_safe_r(vm[:, 0], valence))
        within_r_ta_va.append(_safe_r(vm[:, 1], valence))
        within_r_al_va.append(_safe_r(vm[:, 2], valence))
        sids.append(sid)

    return {
        "feature": feature.lower(),
        "n_channels": int(n_channels),
        "markers_by_emotion": np.stack(emotion_rows, axis=0),
        "video_markers": np.stack(video_rows, axis=0),
        "emotion_names": list(EMOTION_ORDER),
        "emotion_names_cn": [EMOTION_CN[name] for name in EMOTION_ORDER],
        "marker_names": ["beta_alpha", "theta_alpha", "alpha_log"],
        "arousal": np.stack(arousal_rows, axis=0),
        "valence": np.stack(valence_rows, axis=0),
        "within_r_beta_alpha_arousal": np.asarray(within_r_ba_ar),
        "within_r_theta_alpha_arousal": np.asarray(within_r_ta_ar),
        "within_r_alpha_log_arousal": np.asarray(within_r_al_ar),
        "within_r_beta_alpha_valence": np.asarray(within_r_ba_va),
        "within_r_theta_alpha_valence": np.asarray(within_r_ta_va),
        "within_r_alpha_log_valence": np.asarray(within_r_al_va),
        "subject_ids": np.asarray(sids, dtype=np.int64),
    }


def build_subject_tables(
    max_subjects: int | None = None,
    feature: str = "de",
    feature_dir: Path | None = None,
    remarks_dir: Path | None = None,
) -> dict[str, np.ndarray | list[str] | str]:
    """功能：兼容旧四梯度接口（不再作为主分析）。"""
    files = list_feature_files(feature, feature_dir)
    rem_dir = remarks_dir or default_remarks_dir()
    if max_subjects is not None:
        files = files[: max(1, max_subjects)]

    grad_names = list(GRADIENT_GROUPS.keys())
    marker_rows: list[np.ndarray] = []
    delta_rows: list[np.ndarray] = []
    d_arousal: list[float] = []
    d_valence: list[float] = []
    arousal_delta_rows: list[np.ndarray] = []
    within_r_ba_ar: list[float] = []
    within_r_ta_ar: list[float] = []
    within_r_al_ar: list[float] = []
    within_r_ba_va: list[float] = []
    within_r_al_va: list[float] = []
    sids: list[int] = []

    for path in files:
        stem = path.name.split(".")[0]
        sid = int(stem.replace("sub", ""))
        cube = load_feature_cube(path)
        vm = feature_to_video_markers(cube, feature)
        scores, _ = load_subject_scores(rem_dir, sid)

        by_g = np.stack(
            [group_mean_markers(vm, GRADIENT_GROUPS[g]) for g in grad_names],
            axis=0,
        )
        marker_rows.append(by_g)

        stress = by_g[grad_names.index("stress_high")]
        calm = by_g[grad_names.index("calm_high")]
        delta_rows.append(compute_delta(calm, stress))

        stress_vids = [
            v for e in GRADIENT_GROUPS["stress_high"] for v in EMOTION_VIDEOS[e]
        ]
        calm_vids = [v for e in GRADIENT_GROUPS["calm_high"] for v in EMOTION_VIDEOS[e]]
        d_arousal.append(
            float(scores[calm_vids, 8].mean() - scores[stress_vids, 8].mean())
        )
        d_valence.append(
            float(scores[calm_vids, 9].mean() - scores[stress_vids, 9].mean())
        )

        arousal = scores[:, 8]
        valence = scores[:, 9]
        lo = arousal <= np.percentile(arousal, 33.3)
        hi = arousal >= np.percentile(arousal, 66.7)
        if lo.sum() >= 3 and hi.sum() >= 3:
            arousal_delta_rows.append(vm[lo].mean(axis=0) - vm[hi].mean(axis=0))
        else:
            arousal_delta_rows.append(np.full(3, np.nan))

        def _safe_r(x: np.ndarray, y: np.ndarray) -> float:
            if np.std(x) < 1e-12 or np.std(y) < 1e-12:
                return float("nan")
            return float(np.corrcoef(x, y)[0, 1])

        within_r_ba_ar.append(_safe_r(vm[:, 0], arousal))
        within_r_ta_ar.append(_safe_r(vm[:, 1], arousal))
        within_r_al_ar.append(_safe_r(vm[:, 2], arousal))
        within_r_ba_va.append(_safe_r(vm[:, 0], valence))
        within_r_al_va.append(_safe_r(vm[:, 2], valence))
        sids.append(sid)

    return {
        "feature": feature.lower(),
        "markers_by_gradient": np.stack(marker_rows, axis=0),
        "gradient_names": grad_names,
        "marker_names": ["beta_alpha", "theta_alpha", "alpha_log"],
        "delta": np.stack(delta_rows, axis=0),
        "delta_arousal": np.asarray(d_arousal, dtype=np.float64),
        "delta_valence": np.asarray(d_valence, dtype=np.float64),
        "delta_low_minus_high_arousal": np.stack(arousal_delta_rows, axis=0),
        "within_r_beta_alpha_arousal": np.asarray(within_r_ba_ar),
        "within_r_theta_alpha_arousal": np.asarray(within_r_ta_ar),
        "within_r_alpha_log_arousal": np.asarray(within_r_al_ar),
        "within_r_beta_alpha_valence": np.asarray(within_r_ba_va),
        "within_r_alpha_log_valence": np.asarray(within_r_al_va),
        "subject_ids": np.asarray(sids, dtype=np.int64),
    }
