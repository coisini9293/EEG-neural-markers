"""重训实验一的五分类线性 SVM。

旧脚本把同一段里相邻的秒随机拆进训练和测试，并在测试集上选 C。
这里的主结果是留一份记录：惩罚系数只在另外两份记录内部、按时间切出的验证秒上选择。
频段与实验一分析一致：θ 4–8、α 8–14、β 14–30 Hz。
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfiltfilt
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "stage1"
OUT_DIR = ROOT / "results" / "svm_retrain_20261126"

FS = 250
WINDOW_SEC = 30
PAD_SEC = 5
CHANNELS = [f"CH{i:02d}" for i in range(1, 17)]
BANDS = (("theta", 4.0, 8.0), ("alpha", 8.0, 14.0), ("beta", 14.0, 30.0))
OLD_BANDS = (("theta", 4.0, 7.0), ("alpha", 8.0, 13.0), ("beta", 13.0, 30.0))
SEG_LABELS = (
    "游戏",
    "激进音乐",
    "游戏",
    "轻电子音乐",
    "游戏",
    "古典钢琴音乐",
    "游戏",
    "正念冥想音乐",
)
CLASS_NAMES = ("游戏", "激进音乐", "轻电子音乐", "古典钢琴音乐", "正念冥想音乐")
TENSE = {"游戏", "激进音乐"}
RECORDS = (
    ("S02", "eeg_filtered_20260723_151742.csv"),
    ("S03", "eeg_filtered_20260725_100920.csv"),
    ("S04", "eeg_filtered_20260725_142309.csv"),
)
EXCLUDED_FILE = "eeg_filtered_20260720_155723.csv"
OLD_FILES = (EXCLUDED_FILE, "eeg_filtered_20260723_151742.csv")
C_GRID = tuple(float(v) for v in np.logspace(-3, 1, 9))
OLD_C_GRID = tuple(float(v) for v in 10.0 ** np.arange(-5, 1, 0.5))


def label_runs(labels: np.ndarray) -> list[tuple[int, int, int]]:
    runs: list[tuple[int, int, int]] = []
    start = 0
    for i in range(1, len(labels)):
        if labels[i] != labels[i - 1]:
            runs.append((int(labels[start]), start, i))
            start = i
    runs.append((int(labels[start]), start, len(labels)))
    return runs


def task_segments(labels: np.ndarray) -> list[tuple[int, int]]:
    """取超过 20 秒的 label=1 段，顺序应对上 4 次游戏和 4 段音乐。"""
    spans = [(a, b) for value, a, b in label_runs(labels) if value == 1 and (b - a) > FS * 20]
    if len(spans) != len(SEG_LABELS):
        raise ValueError(f"label=1 长段数量是 {len(spans)}，不是 {len(SEG_LABELS)}")
    return spans


def differential_entropy(window: np.ndarray, fs: int, lo: float, hi: float, zero_phase: bool) -> np.ndarray:
    sos = butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, window, axis=0) if zero_phase else sosfilt(sos, window, axis=0)
    n_sec = filtered.shape[0] // fs
    de = np.empty((n_sec, filtered.shape[1]), dtype=np.float64)
    for sec in range(n_sec):
        chunk = filtered[sec * fs : (sec + 1) * fs]
        var = np.maximum(np.var(chunk, axis=0), 1e-12)
        de[sec] = 0.5 * np.log(2.0 * np.pi * np.e * var)
    return de


def window_features(
    data: np.ndarray,
    start: int,
    end: int,
    bands: tuple[tuple[str, float, float], ...],
    zero_phase: bool,
    scale: float,
    demean: bool = True,
) -> np.ndarray:
    pad = PAD_SEC * FS if zero_phase else 0
    left = max(0, end - (WINDOW_SEC * FS + pad))
    chunk = data[left:end] * scale
    if demean:
        chunk = chunk - chunk.mean(axis=0)
    parts = [differential_entropy(chunk, FS, lo, hi, zero_phase) for _name, lo, hi in bands]
    stacked = np.concatenate(parts, axis=1)
    if stacked.shape[0] < WINDOW_SEC:
        raise ValueError(f"窗口只有 {stacked.shape[0]} 秒")
    return stacked[-WINDOW_SEC:]


def duplicate_channel_count(data: np.ndarray, spans: list[tuple[int, int]]) -> int:
    pieces = []
    for _start, end in spans:
        left = max(0, end - WINDOW_SEC * FS)
        pieces.append(data[left:end])
    block = np.vstack(pieces)
    block = block - block.mean(axis=0)
    corr = np.corrcoef(block.T)
    duplicated = 0
    kept: list[int] = []
    for i in range(corr.shape[0]):
        if any(np.isfinite(corr[i, j]) and abs(float(corr[i, j])) > 0.995 for j in kept):
            duplicated += 1
            continue
        kept.append(i)
    return duplicated


def load_records(
    files: tuple[tuple[str, str], ...],
    bands: tuple[tuple[str, float, float], ...],
    zero_phase: bool,
    scale: float,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for subject, filename in files:
        frame = pd.read_csv(DATA_DIR / filename)
        data = frame[CHANNELS].to_numpy(dtype=np.float64)
        spans = task_segments(frame["label"].to_numpy())
        features = []
        labels: list[str] = []
        segment_index: list[int] = []
        second_in_segment: list[int] = []
        for index, (start, end) in enumerate(spans):
            de = window_features(data, start, end, bands, zero_phase, scale)
            features.append(de)
            labels.extend([SEG_LABELS[index]] * WINDOW_SEC)
            segment_index.extend([index] * WINDOW_SEC)
            second_in_segment.extend(list(range(WINDOW_SEC)))
        records.append(
            {
                "subject": subject,
                "file": filename,
                "X": np.vstack(features),
                "y": np.array(labels),
                "segment": np.array(segment_index),
                "second": np.array(second_in_segment),
                "duplicate_channels": duplicate_channel_count(data, spans),
                "segment_seconds": [round((b - a) / FS, 1) for a, b in spans],
            }
        )
    return records


def make_svm(c_value: float) -> LinearSVC:
    return LinearSVC(
        C=c_value,
        class_weight="balanced",
        random_state=42,
        max_iter=10000,
        dual="auto",
    )


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", labels=CLASS_NAMES, zero_division=0))


def select_c(x_fit: np.ndarray, y_fit: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, grid: tuple[float, ...]) -> float:
    scaler = StandardScaler().fit(x_fit)
    best_c = grid[0]
    best_score = -1.0
    for c_value in grid:
        model = make_svm(c_value)
        model.fit(scaler.transform(x_fit), y_fit)
        score = macro_f1(y_val, model.predict(scaler.transform(x_val)))
        if score > best_score:
            best_score = score
            best_c = c_value
    return float(best_c)


def fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, c_value: float) -> np.ndarray:
    scaler = StandardScaler().fit(x_train)
    model = make_svm(c_value)
    model.fit(scaler.transform(x_train), y_train)
    return model.predict(scaler.transform(x_test))


def metric_block(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    binary_true = np.array([0 if label in TENSE else 1 for label in y_true])
    binary_pred = np.array([0 if label in TENSE else 1 for label in y_pred])
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_NAMES)
    recalls = {
        name: float(cm[i, i] / cm[i].sum()) if cm[i].sum() else 0.0
        for i, name in enumerate(CLASS_NAMES)
    }
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": macro_f1(y_true, y_pred),
        "majority_baseline_accuracy": float(np.mean(y_true == "游戏")),
        "binary_accuracy": float(accuracy_score(binary_true, binary_pred)),
        "binary_balanced_accuracy": float(balanced_accuracy_score(binary_true, binary_pred)),
        "binary_majority_baseline": float(max(np.mean(binary_true == 0), np.mean(binary_true == 1))),
        "class_recall": recalls,
        "confusion_matrix": cm.tolist(),
    }


def temporal_masks(second: np.ndarray, train_until: int, val_from: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    fit = second < train_until
    hold = second >= (val_from if val_from is not None else train_until)
    return fit, hold


def leave_one_record_out(records: list[dict[str, object]]) -> dict[str, object]:
    folds = []
    true_all: list[np.ndarray] = []
    pred_all: list[np.ndarray] = []
    for held in records:
        train = [row for row in records if row["file"] != held["file"]]
        x_train = np.vstack([row["X"] for row in train])
        y_train = np.concatenate([row["y"] for row in train])
        second = np.concatenate([row["second"] for row in train])
        fit_mask, val_mask = temporal_masks(second, train_until=24)
        c_value = select_c(x_train[fit_mask], y_train[fit_mask], x_train[val_mask], y_train[val_mask], C_GRID)
        pred = fit_predict(x_train, y_train, held["X"], c_value)
        true_all.append(held["y"])
        pred_all.append(pred)
        folds.append(
            {
                "held_out_subject": held["subject"],
                "held_out_file": held["file"],
                "selected_C": c_value,
                **metric_block(held["y"], pred),
            }
        )
    y_true = np.concatenate(true_all)
    y_pred = np.concatenate(pred_all)
    return {"folds": folds, "pooled": metric_block(y_true, y_pred), "y_true": y_true, "y_pred": y_pred}


def same_person_later_seconds(records: list[dict[str, object]]) -> dict[str, object]:
    """同一人的后 6 秒。人没有留出，只避免把相邻秒随机拆开。"""
    x = np.vstack([row["X"] for row in records])
    y = np.concatenate([row["y"] for row in records])
    second = np.concatenate([row["second"] for row in records])
    fit_mask, val_mask = temporal_masks(second, train_until=18, val_from=18)
    val_mask = val_mask & (second < 24)
    c_value = select_c(x[fit_mask], y[fit_mask], x[val_mask], y[val_mask], C_GRID)
    train_mask = second < 24
    pred = fit_predict(x[train_mask], y[train_mask], x[second >= 24], c_value)
    return {"selected_C": c_value, **metric_block(y[second >= 24], pred)}


def leaky_random_split(records: list[dict[str, object]]) -> dict[str, object]:
    """复现旧划分：秒级随机 80/20，并且在测试秒上选 C。"""
    x = np.vstack([row["X"] for row in records])
    y = np.concatenate([row["y"] for row in records])
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler().fit(x_train)
    best_c, best_acc = C_GRID[0], -1.0
    for c_value in C_GRID:
        model = make_svm(c_value)
        model.fit(scaler.transform(x_train), y_train)
        acc = float(model.score(scaler.transform(x_test), y_test))
        if acc > best_acc:
            best_acc = acc
            best_c = c_value
    pred = fit_predict(x_train, y_train, x_test, best_c)
    return {
        "selected_C_on_test": best_c,
        "test_samples": int(len(y_test)),
        **metric_block(y_test, pred),
    }


def load_old_records() -> list[dict[str, object]]:
    """按旧脚本：整段去均值，因果滤波，θ 4–7、α 8–13、β 13–30，再乘 0.0286。"""
    records: list[dict[str, object]] = []
    for subject, filename in (("excluded", OLD_FILES[0]), ("S02", OLD_FILES[1])):
        frame = pd.read_csv(DATA_DIR / filename)
        data = frame[CHANNELS].to_numpy(dtype=np.float64)
        data = data - data.mean(axis=0)
        spans = task_segments(frame["label"].to_numpy())
        features = []
        labels: list[str] = []
        segment_index: list[int] = []
        second_in_segment: list[int] = []
        for index, (start, end) in enumerate(spans):
            de = window_features(
                data, start, end, OLD_BANDS, zero_phase=False, scale=0.0286, demean=False
            )
            features.append(de)
            labels.extend([SEG_LABELS[index]] * WINDOW_SEC)
            segment_index.extend([index] * WINDOW_SEC)
            second_in_segment.extend(list(range(WINDOW_SEC)))
        records.append(
            {
                "subject": subject,
                "file": filename,
                "X": np.vstack(features),
                "y": np.array(labels),
                "segment": np.array(segment_index),
                "second": np.array(second_in_segment),
                "duplicate_channels": 0,
                "segment_seconds": [round((b - a) / FS, 1) for a, b in spans],
            }
        )
    return records


def reproduce_old_protocol() -> dict[str, object]:
    records = load_old_records()
    x = np.vstack([row["X"] for row in records])
    y = np.concatenate([row["y"] for row in records])
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler().fit(x_train)
    best_c, best_acc = OLD_C_GRID[0], -1.0
    for c_value in OLD_C_GRID:
        model = LinearSVC(C=c_value, class_weight="balanced", random_state=42, max_iter=5000)
        model.fit(scaler.transform(x_train), y_train)
        acc = float(model.score(scaler.transform(x_test), y_test))
        if acc > best_acc:
            best_acc = acc
            best_c = c_value
    pred = LinearSVC(C=best_c, class_weight="balanced", random_state=42, max_iter=5000)
    pred.fit(scaler.transform(x_train), y_train)
    y_hat = pred.predict(scaler.transform(x_test))
    return {
        "files": list(OLD_FILES),
        "bands_hz": {"theta": [4, 7], "alpha": [8, 13], "beta": [13, 30]},
        "selected_C_on_test": best_c,
        "test_accuracy": float(accuracy_score(y_test, y_hat)),
        "test_samples": int(len(y_test)),
        "train_samples": int(len(y_train)),
    }


def save_confusion(cm: np.ndarray, path: Path, title: str) -> None:
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "Heiti TC"]
    plt.rcParams["axes.unicode_minus"] = False
    norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    image = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASS_NAMES)), list(CLASS_NAMES), rotation=30, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)), list(CLASS_NAMES))
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    ax.set_title(title)
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = load_records(RECORDS, BANDS, zero_phase=True, scale=1.0)
    loo = leave_one_record_out(records)
    later = same_person_later_seconds(records)
    leaky = leaky_random_split(records)
    old = reproduce_old_protocol()
    pooled_cm = np.array(loo["pooled"]["confusion_matrix"])
    save_confusion(
        pooled_cm,
        OUT_DIR / "svm_loo_confusion.png",
        "留一记录 SVM 混淆矩阵",
    )
    prediction_rows = []
    for row, y_pred in zip(records, np.split(loo["y_pred"], len(records))):
        for seg, sec, truth, pred in zip(row["segment"], row["second"], row["y"], y_pred):
            prediction_rows.append(
                {
                    "subject": row["subject"],
                    "file": row["file"],
                    "segment": int(seg),
                    "second": int(sec),
                    "y_true": truth,
                    "y_pred": pred,
                }
            )
    pd.DataFrame(prediction_rows).to_csv(OUT_DIR / "svm_loo_predictions.csv", index=False)
    fold_rows = []
    for fold in loo["folds"]:
        fold_rows.append({k: v for k, v in fold.items() if k not in {"class_recall", "confusion_matrix"}})
    pd.DataFrame(fold_rows).to_csv(OUT_DIR / "svm_loo_folds.csv", index=False)
    summary = {
        "protocol": "leave_one_recording_out",
        "records": [
            {
                "subject": row["subject"],
                "file": row["file"],
                "n": int(len(row["y"])),
                "duplicate_channels": int(row["duplicate_channels"]),
                "segment_seconds": row["segment_seconds"],
            }
            for row in records
        ],
        "excluded_file": EXCLUDED_FILE,
        "bands_hz": {"theta": [4, 8], "alpha": [8, 14], "beta": [14, 30]},
        "window": "每个 label=1 长段的最后 30 秒，零相位滤波前多留 5 秒",
        "c_selection": "训练的两份记录里，每段前 24 秒拟合、后 6 秒验证，按宏平均 F1 选 C",
        "loo_pooled": {k: v for k, v in loo["pooled"].items() if k != "confusion_matrix"},
        "loo_confusion_matrix": {
            "labels": list(CLASS_NAMES),
            "matrix": loo["pooled"]["confusion_matrix"],
        },
        "loo_folds": [
            {k: v for k, v in fold.items() if k != "confusion_matrix"}
            for fold in loo["folds"]
        ],
        "same_person_later_6s": later,
        "leaky_random_split_on_new_features": leaky,
        "old_protocol_reproduction": old,
    }
    (OUT_DIR / "svm_retrain_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary["loo_pooled"], ensure_ascii=False, indent=2))
    print("folds", [(f["held_out_subject"], round(f["accuracy"], 3), f["selected_C"]) for f in loo["folds"]])
    print("later", round(later["accuracy"], 3), "leaky", round(leaky["accuracy"], 3))
    print("old", old["test_accuracy"], "C", old["selected_C_on_test"])


if __name__ == "__main__":
    main()
