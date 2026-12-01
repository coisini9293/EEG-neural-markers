"""实验一：同一套留一记录，比较几种分类器。

特征与 retrain_stage1_svm.py 相同。超参数只在两份训练记录的后 6 秒上选择。
四个模型全部写出，不按准确率挑选。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "analysis"))

from retrain_stage1_svm import BANDS, CLASS_NAMES, RECORDS, load_records  # noqa: E402

OUT_DIR = ROOT / "results" / "svm_model_compare_20261126"


def pack(records: list[dict[str, object]], keep: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.vstack([row["X"] for row in keep])
    y = np.concatenate([row["y"] for row in keep])
    second = np.concatenate([row["second"] for row in keep])
    return x, y, second


def score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(balanced_accuracy_score(y_true, y_pred))


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": score(y_true, y_pred),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=CLASS_NAMES, zero_division=0)),
    }


def candidates(name: str) -> list[object]:
    if name == "linear_svm":
        return [
            LinearSVC(C=c, class_weight="balanced", random_state=42, max_iter=10000, dual="auto")
            for c in (0.01, 0.1, 1.0, 10.0)
        ]
    if name == "rbf_svm":
        return [
            SVC(C=c, gamma=g, kernel="rbf", class_weight="balanced", random_state=42)
            for c in (0.1, 1.0, 10.0)
            for g in ("scale", 0.01)
        ]
    if name == "logistic":
        return [
            LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=42)
            for c in (0.01, 0.1, 1.0, 10.0)
        ]
    if name == "random_forest":
        return [
            RandomForestClassifier(
                n_estimators=300,
                max_depth=depth,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=42,
            )
            for depth in (3, 6, None)
        ]
    raise KeyError(name)


def fit_predict(model: object, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    scaler = StandardScaler().fit(x_train)
    model.fit(scaler.transform(x_train), y_train)
    return model.predict(scaler.transform(x_test))


def choose_model(name: str, x: np.ndarray, y: np.ndarray, second: np.ndarray) -> object:
    fit = second < 24
    val = second >= 24
    best_model = candidates(name)[0]
    best_score = -1.0
    for model in candidates(name):
        pred = fit_predict(model, x[fit], y[fit], x[val])
        value = score(y[val], pred)
        if value > best_score:
            best_score = value
            best_model = model
    return best_model


def leave_one_record(name: str, records: list[dict[str, object]]) -> dict[str, object]:
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []
    folds = []
    for held in records:
        train = [row for row in records if row["file"] != held["file"]]
        x_train, y_train, second = pack(records, train)
        model = choose_model(name, x_train, y_train, second)
        pred = fit_predict(model, x_train, y_train, held["X"])
        y_true.append(held["y"])
        y_pred.append(pred)
        folds.append({"held_out": held["subject"], **metrics(held["y"], pred)})
    pooled = metrics(np.concatenate(y_true), np.concatenate(y_pred))
    return {"model": name, "pooled": pooled, "folds": folds}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = load_records(RECORDS, BANDS, zero_phase=True, scale=1.0)
    names = ("linear_svm", "rbf_svm", "logistic", "random_forest")
    results = [leave_one_record(name, records) for name in names]
    payload = {
        "split": "留出整份记录。超参数只在另外两份记录的后 6 秒上选择",
        "majority_baseline_accuracy": 0.5,
        "models": results,
    }
    (OUT_DIR / "model_compare.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for row in results:
        pooled = row["pooled"]
        print(
            row["model"],
            "acc",
            round(pooled["accuracy"], 3),
            "balanced",
            round(pooled["balanced_accuracy"], 3),
            flush=True,
        )


if __name__ == "__main__":
    main()
