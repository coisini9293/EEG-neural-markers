"""实验一：游戏只留 30 秒，使五类样本数相同，再留出整份记录。

四段游戏分别各做一次，事先定好，不按准确率挑选。
另有一版从四段游戏里各取前 8 秒，合成约 32 秒。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "analysis"))

from retrain_stage1_svm import BANDS, CLASS_NAMES, RECORDS, load_records  # noqa: E402

OUT_DIR = ROOT / "results" / "svm_balanced_game_20261126"
GAME_SEGMENTS = (0, 2, 4, 6)
MUSIC_SEGMENTS = (1, 3, 5, 7)
C_GRID = (0.01, 0.1, 1.0, 10.0)


def take(record: dict[str, object], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "subject": record["subject"],
        "file": record["file"],
        "X": record["X"][mask],
        "y": record["y"][mask],
        "second": record["second"][mask],
    }


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=CLASS_NAMES, zero_division=0)),
    }


def fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, c_value: float) -> np.ndarray:
    scaler = StandardScaler().fit(x_train)
    model = LinearSVC(C=c_value, class_weight="balanced", random_state=42, max_iter=10000, dual="auto")
    model.fit(scaler.transform(x_train), y_train)
    return model.predict(scaler.transform(x_test))


def choose_c(x: np.ndarray, y: np.ndarray, second: np.ndarray) -> float:
    fit = second < 24
    val = second >= 24
    if int(val.sum()) < 5 or len(np.unique(y[fit])) < 2:
        return 1.0
    best_c, best_score = C_GRID[0], -1.0
    for c_value in C_GRID:
        pred = fit_predict(x[fit], y[fit], x[val], c_value)
        value = float(balanced_accuracy_score(y[val], pred))
        if value > best_score:
            best_score = value
            best_c = c_value
    return float(best_c)


def evaluate(records: list[dict[str, np.ndarray]]) -> dict[str, object]:
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []
    folds = []
    for held in records:
        train = [row for row in records if row["file"] != held["file"]]
        x_train = np.vstack([row["X"] for row in train])
        y_train = np.concatenate([row["y"] for row in train])
        second = np.concatenate([row["second"] for row in train])
        c_value = choose_c(x_train, y_train, second)
        pred = fit_predict(x_train, y_train, held["X"], c_value)
        y_true.append(held["y"])
        y_pred.append(pred)
        folds.append({"held_out": held["subject"], "C": c_value, **metrics(held["y"], pred)})
    pooled_true = np.concatenate(y_true)
    pooled_pred = np.concatenate(y_pred)
    return {"pooled": metrics(pooled_true, pooled_pred), "folds": folds}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_records(RECORDS, BANDS, zero_phase=True, scale=1.0)
    one_block = []
    for game_seg in GAME_SEGMENTS:
        subset = []
        for record in raw:
            mask = np.isin(record["segment"], (game_seg, *MUSIC_SEGMENTS))
            subset.append(take(record, mask))
        result = evaluate(subset)
        one_block.append({"kept_game_segment": int(game_seg), **result})
        pooled = result["pooled"]
        print(
            "game_segment",
            game_seg,
            "acc",
            round(pooled["accuracy"], 3),
            "balanced",
            round(pooled["balanced_accuracy"], 3),
            flush=True,
        )
    spread = []
    for record in raw:
        game = np.isin(record["segment"], GAME_SEGMENTS) & (record["second"] < 8)
        music = np.isin(record["segment"], MUSIC_SEGMENTS)
        spread.append(take(record, game | music))
    spread_result = evaluate(spread)
    print(
        "eight_seconds_from_each_game",
        "acc",
        round(spread_result["pooled"]["accuracy"], 3),
        "balanced",
        round(spread_result["pooled"]["balanced_accuracy"], 3),
        flush=True,
    )
    accuracies = [row["pooled"]["accuracy"] for row in one_block]
    payload = {
        "rule": "五类各约 30 秒。每次留出整份记录。四段游戏都保留一次，不挑选最高的一段。",
        "chance_accuracy": 0.2,
        "one_game_block": one_block,
        "one_game_block_accuracy_mean": float(np.mean(accuracies)),
        "one_game_block_accuracy_min": float(np.min(accuracies)),
        "one_game_block_accuracy_max": float(np.max(accuracies)),
        "eight_seconds_from_each_of_four_games": spread_result,
    }
    (OUT_DIR / "balanced_game.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
