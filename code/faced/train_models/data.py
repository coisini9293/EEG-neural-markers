"""FACED DE/PSD 特征加载与划分。"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

# 九类标签（与官方 SVM 脚本一致）：28 个视频
LABELS_CLS9 = (
    [0] * 3
    + [1] * 3
    + [2] * 3
    + [3] * 3
    + [4] * 4
    + [5] * 3
    + [6] * 3
    + [7] * 3
    + [8] * 3
)
# 二分类：去掉中性视频 12–15，前 12 + 后 12
VIDS_CLS2 = list(range(12)) + list(range(16, 28))
LABELS_CLS2 = [0] * 12 + [1] * 12


def default_feature_dir(feature: str = "de") -> Path:
    """功能：返回默认特征目录。"""
    root = Path(__file__).resolve().parents[1] / "EEG_Features"
    return root / ("DE" if feature.lower() == "de" else "PSD")


def list_subject_files(feature_dir: Path) -> list[Path]:
    """功能：按被试编号排序列出特征 pkl。"""
    files = sorted(feature_dir.glob("sub*.pkl*"))
    if not files:
        raise FileNotFoundError(f"未找到特征文件: {feature_dir}")
    return files


def load_one_subject(path: Path) -> np.ndarray:
    """功能：读取单个被试特征，形状 (n_vids, n_ch, n_sec, n_bands)。"""
    with path.open("rb") as f:
        data = pickle.load(f)
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"{path.name} 期望 4 维，实际 {arr.shape}")
    return arr


def build_labels(n_vids: int, n_sec: int, label_type: str) -> np.ndarray:
    """功能：按视频标签展开到每秒一个样本。"""
    if label_type == "cls2":
        base = LABELS_CLS2
    elif label_type == "cls9":
        base = LABELS_CLS9
    else:
        raise ValueError(f"未知 label_type: {label_type}")
    if len(base) != n_vids:
        raise ValueError(f"标签数 {len(base)} 与视频数 {n_vids} 不一致")
    return np.repeat(np.asarray(base, dtype=np.int64), n_sec)


def load_dataset(
    feature: str = "de",
    label_type: str = "cls2",
    max_subjects: int | None = None,
    feature_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    """功能：加载全部被试特征，按秒展开为样本。

    返回：
      X: (n_subs, n_samples_per_sub, n_ch, n_bands)
      y: (n_samples_per_sub,)  每被试共用同一标签序列
      subject_ids: (n_subs,)
    """
    feat_dir = feature_dir or default_feature_dir(feature)
    files = list_subject_files(feat_dir)
    if max_subjects is not None:
        files = files[: max(1, max_subjects)]

    xs: list[np.ndarray] = []
    for path in files:
        arr = load_one_subject(path)  # (28, 32, 30, 5)
        if label_type == "cls2":
            arr = arr[VIDS_CLS2]
        # (n_vids, n_ch, n_sec, n_bands) -> (n_vids*n_sec, n_ch, n_bands)
        n_vids, n_ch, n_sec, n_bands = arr.shape
        flat = np.transpose(arr, (0, 2, 1, 3)).reshape(n_vids * n_sec, n_ch, n_bands)
        xs.append(flat)

    X = np.stack(xs, axis=0).astype(np.float32)
    y = build_labels(n_vids=X.shape[1] // n_sec, n_sec=n_sec, label_type=label_type)
    subject_ids = np.arange(X.shape[0], dtype=np.int64)
    return {
        "X": X,
        "y": y,
        "subject_ids": subject_ids,
        "n_channels": int(n_ch),
        "n_bands": int(n_bands),
        "n_sec": int(n_sec),
        "label_type": label_type,
        "feature": feature.lower(),
        "n_classes": int(y.max() + 1),
    }


def channel_normalize(X: np.ndarray) -> np.ndarray:
    """功能：按被试对特征维做标准化（被试内）。"""
    out = X.copy()
    for i in range(out.shape[0]):
        flat = out[i].reshape(out.shape[1], -1)
        mean = flat.mean(axis=0, keepdims=True)
        std = flat.std(axis=0, keepdims=True) + 1e-6
        out[i] = ((flat - mean) / std).reshape(out.shape[1], out.shape[2], out.shape[3])
    return out


def make_cross_subject_fold(
    n_subs: int,
    fold: int,
    n_folds: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """功能：被试间 K 折：返回 train_idx, val_idx。"""
    n_per = int(round(n_subs / n_folds))
    if fold < n_folds - 1:
        val = np.arange(n_per * fold, n_per * (fold + 1))
    else:
        val = np.arange(n_per * fold, n_subs)
    train = np.array([i for i in range(n_subs) if i not in set(val.tolist())], dtype=np.int64)
    return train, val.astype(np.int64)


def expand_xy(
    X: np.ndarray,
    y: np.ndarray,
    subject_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """功能：把选中被试展开成样本级 (N, C, B) / (N,) / subject_id。"""
    xs, ys, sids = [], [], []
    for sid in subject_indices:
        xs.append(X[sid])
        ys.append(y)
        sids.append(np.full(len(y), int(sid), dtype=np.int64))
    return (
        np.concatenate(xs, axis=0),
        np.concatenate(ys, axis=0),
        np.concatenate(sids, axis=0),
    )
