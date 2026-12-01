"""类别拉平后，比较线性 SVM、径向基 SVM、逻辑回归和随机森林。

四段游戏各留一次。模型的名次按四次准确率的平均排，不看单次最高。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "analysis"))

from exp1_model_compare import choose_model, fit_predict, metrics  # noqa: E402
from retrain_stage1_svm import BANDS, RECORDS, load_records  # noqa: E402

OUT_DIR = ROOT / "results" / "svm_balanced_game_20261126"
GAME_SEGMENTS = (0, 2, 4, 6)
MUSIC_SEGMENTS = (1, 3, 5, 7)
MODELS = ("linear_svm", "rbf_svm", "logistic", "random_forest")


def subset_record(record: dict[str, object], game_seg: int) -> dict[str, object]:
    mask = np.isin(record["segment"], (game_seg, *MUSIC_SEGMENTS))
    return {
        "subject": record["subject"],
        "file": record["file"],
        "X": record["X"][mask],
        "y": record["y"][mask],
        "second": record["second"][mask],
    }


def evaluate(name: str, records: list[dict[str, object]]) -> dict[str, float]:
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []
    for held in records:
        train = [row for row in records if row["file"] != held["file"]]
        x_train = np.vstack([row["X"] for row in train])
        y_train = np.concatenate([row["y"] for row in train])
        second = np.concatenate([row["second"] for row in train])
        model = choose_model(name, x_train, y_train, second)
        pred = fit_predict(model, x_train, y_train, held["X"])
        y_true.append(held["y"])
        y_pred.append(pred)
    return metrics(np.concatenate(y_true), np.concatenate(y_pred))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_records(RECORDS, BANDS, zero_phase=True, scale=1.0)
    rows = []
    for name in MODELS:
        by_game = []
        for game_seg in GAME_SEGMENTS:
            records = [subset_record(record, game_seg) for record in raw]
            pooled = evaluate(name, records)
            by_game.append({"kept_game_segment": int(game_seg), **pooled})
            print(name, "game", game_seg, "acc", round(pooled["accuracy"], 3), flush=True)
        accuracies = [item["accuracy"] for item in by_game]
        rows.append(
            {
                "model": name,
                "accuracy_mean": float(np.mean(accuracies)),
                "accuracy_min": float(np.min(accuracies)),
                "accuracy_max": float(np.max(accuracies)),
                "by_game_segment": by_game,
            }
        )
    rows.sort(key=lambda item: item["accuracy_mean"], reverse=True)
    payload = {
        "chance_accuracy": 0.2,
        "ranking_rule": "四段游戏各留一次，按平均准确率从高到低",
        "models": rows,
    }
    (OUT_DIR / "model_compare_balanced.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("best", rows[0]["model"], round(rows[0]["accuracy_mean"], 3), flush=True)


if __name__ == "__main__":
    main()
