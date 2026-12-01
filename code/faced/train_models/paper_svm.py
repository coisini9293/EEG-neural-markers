"""FACED 论文 DE+SVM 复现所需的预处理与评估。"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import joblib
import numpy as np
from scipy.io import loadmat
from sklearn.metrics import accuracy_score
from sklearn.svm import LinearSVC

from .data import make_cross_subject_fold

PAPER_CHANNELS = 30
PAPER_SEED = 7
RUNNING_DECAY = 0.990
SVM_C_VALUES = 10.0 ** np.arange(-5.0, 1.0, 0.5)


def load_video_orders(remarks_dir: Path, n_subjects: int) -> np.ndarray:
    """读取每位被试实际观看视频的顺序，返回从 1 开始的视频编号。"""
    orders: list[np.ndarray] = []
    for subject_id in range(n_subjects):
        path = remarks_dir / f"sub{subject_id:03d}" / "After_remarks.mat"
        if not path.exists():
            raise FileNotFoundError(f"缺少播放顺序文件: {path}")
        records = loadmat(path, squeeze_me=True, struct_as_record=False)["After_remark"]
        order = np.asarray([int(record.vid) for record in np.ravel(records)], dtype=np.int64)
        if order.shape != (28,) or set(order.tolist()) != set(range(1, 29)):
            raise ValueError(f"{path} 的视频顺序不合法: {order.tolist()}")
        orders.append(order)
    return np.stack(orders)


def select_presentation_order(video_orders: np.ndarray, label_type: str) -> np.ndarray:
    """把原始 1-based 视频编号转换为当前分类任务的 0-based 视频索引。"""
    if label_type == "cls9":
        return video_orders - 1
    if label_type != "cls2":
        raise ValueError(f"未知标签类型: {label_type}")

    selected: list[np.ndarray] = []
    for order in video_orders:
        non_neutral = order[(order < 13) | (order > 16)].copy()
        non_neutral[non_neutral >= 17] -= 4
        selected.append(non_neutral - 1)
    return np.stack(selected)


def reorder_to_presentation(X: np.ndarray, orders: np.ndarray, seconds: int = 30) -> np.ndarray:
    """从标准视频编号顺序转换为实际播放顺序。"""
    n_subjects, n_samples, n_features = X.shape
    n_videos = n_samples // seconds
    videos = X.reshape(n_subjects, n_videos, seconds, n_features)
    return np.stack([videos[i, orders[i]] for i in range(n_subjects)]).reshape(
        n_subjects, n_samples, n_features
    )


def reorder_to_standard(X: np.ndarray, orders: np.ndarray, seconds: int = 30) -> np.ndarray:
    """从实际播放顺序恢复为标准视频编号顺序。"""
    n_subjects, n_samples, n_features = X.shape
    n_videos = n_samples // seconds
    played = X.reshape(n_subjects, n_videos, seconds, n_features)
    standard = np.empty_like(played)
    for subject_id in range(n_subjects):
        standard[subject_id, orders[subject_id]] = played[subject_id]
    return standard.reshape(n_subjects, n_samples, n_features)


def running_normalize(
    X: np.ndarray,
    train_subjects: np.ndarray,
    orders: np.ndarray,
    decay: float = RUNNING_DECAY,
) -> np.ndarray:
    """按论文代码执行无验证集泄漏的加权 running normalization。"""
    chronological = reorder_to_presentation(X, orders)
    train = chronological[train_subjects]
    prior_mean = train.mean(axis=(0, 1), dtype=np.float64)
    prior_var = train.var(axis=1, dtype=np.float64).mean(axis=0)

    work = chronological.astype(np.float64, copy=False)
    normalized = np.empty_like(work)
    running_sum = np.zeros((work.shape[0], work.shape[2]), dtype=np.float64)
    running_square = np.zeros_like(running_sum)
    decay_factor = 1.0

    for counter in range(work.shape[1]):
        current = work[:, counter, :]
        running_sum += current
        running_square += current**2
        count = counter + 1
        running_mean = running_sum / count
        running_var = np.maximum(running_square / count - running_mean**2, 0.0)
        current_mean = decay_factor * prior_mean + (1.0 - decay_factor) * running_mean
        current_var = decay_factor * prior_var + (1.0 - decay_factor) * running_var
        normalized[:, counter, :] = (current - current_mean) / np.sqrt(current_var + 1e-5)
        decay_factor *= decay

    return reorder_to_standard(normalized.astype(np.float32), orders)


def lds_smooth(X: np.ndarray) -> np.ndarray:
    """按官方 Kalman/LDS 参数平滑每位被试的整段特征序列。"""
    state = X.mean(axis=1, dtype=np.float64)
    output = np.empty_like(X, dtype=np.float32)
    variance = 0.01
    process_noise = 0.0001
    observation_noise = 1.0

    gain = variance / (variance + observation_noise)
    state = state + gain * (X[:, 0, :] - state)
    variance = (1.0 - gain) * variance
    output[:, 0, :] = state

    for index in range(1, X.shape[1]):
        predicted_variance = variance + process_noise
        gain = predicted_variance / (predicted_variance + observation_noise)
        state = state + gain * (X[:, index, :] - state)
        variance = (1.0 - gain) * predicted_variance
        output[:, index, :] = state
    return output


def subject_feature_normalize(X: np.ndarray) -> np.ndarray:
    """按官方 load_srt_de 对每位被试、每个特征做时间维标准化。"""
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    return ((X - mean) / (std + 1e-6)).astype(np.float32)


def prepare_fold(
    X: np.ndarray,
    train_subjects: np.ndarray,
    video_orders: np.ndarray,
    label_type: str,
) -> np.ndarray:
    """执行论文 SVM 的 30 通道、播放顺序归一化、LDS、被试标准化。"""
    if X.ndim != 4:
        raise ValueError(f"期望 X 为 (被试, 样本, 通道, 频段)，实际 {X.shape}")
    if X.shape[2] < PAPER_CHANNELS:
        raise ValueError(f"论文 SVM 需要至少 {PAPER_CHANNELS} 个通道，实际 {X.shape[2]}")
    flat = X[:, :, :PAPER_CHANNELS, :].reshape(X.shape[0], X.shape[1], -1)
    orders = select_presentation_order(video_orders, label_type)
    normalized = running_normalize(flat, train_subjects, orders)
    return subject_feature_normalize(lds_smooth(normalized))


def train_cross_subject_fold(
    X: np.ndarray,
    y: np.ndarray,
    fold: int,
    n_folds: int,
    video_orders: np.ndarray,
    label_type: str,
    output_dir: Path,
    seed: int = PAPER_SEED,
) -> dict:
    """训练并评估一个论文式跨被试 SVM 折。"""
    train_subjects, val_subjects = make_cross_subject_fold(X.shape[0], fold, n_folds)
    prepared = prepare_fold(X, train_subjects, video_orders, label_type)
    X_train = prepared[train_subjects].reshape(-1, prepared.shape[-1])
    X_val = prepared[val_subjects].reshape(-1, prepared.shape[-1])
    y_train = np.tile(y, len(train_subjects))
    y_val = np.tile(y, len(val_subjects))

    best_accuracy = -1.0
    best_c = 0.0
    best_model: LinearSVC | None = None
    grid: list[dict] = []
    started = time.time()
    for c_value in SVM_C_VALUES:
        model = LinearSVC(
            C=float(c_value),
            random_state=seed,
            dual="auto",
            max_iter=5000,
        )
        model.fit(X_train, y_train)
        prediction = model.predict(X_val)
        accuracy = float(accuracy_score(y_val, prediction))
        grid.append({"C": float(c_value), "accuracy": accuracy})
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_c = float(c_value)
            best_model = model

    if best_model is None:
        raise RuntimeError("SVM 未生成有效模型")
    best_prediction = best_model.predict(X_val).reshape(len(val_subjects), -1)
    subject_accuracy = (best_prediction == y[np.newaxis, :]).mean(axis=1)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, output_dir / f"fold_{fold:02d}.joblib")
    result = {
        "fold": fold,
        "train_subjects": train_subjects.tolist(),
        "val_subjects": val_subjects.tolist(),
        "best_C": best_c,
        "pooled_accuracy": best_accuracy,
        "subject_accuracy": {
            str(int(subject)): float(score)
            for subject, score in zip(val_subjects, subject_accuracy)
        },
        "grid": grid,
        "seconds": float(time.time() - started),
    }
    (output_dir / f"fold_{fold:02d}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def save_subject_scores(path: Path, scores: dict[int, float]) -> None:
    """保存与论文官方 CSV 等价的逐被试准确率。"""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["subject", "accuracy"])
        writer.writerows(sorted(scores.items()))
