"""运行 FACED 论文 DE+SVM 跨被试复现实验。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

_PACKAGE_DIR = Path(__file__).resolve().parent
_FACED_DIR = _PACKAGE_DIR.parent
if str(_FACED_DIR) not in sys.path:
    sys.path.insert(0, str(_FACED_DIR))

from train_models.data import load_dataset  # noqa: E402
from train_models.paper_svm import (  # noqa: E402
    PAPER_CHANNELS,
    PAPER_SEED,
    RUNNING_DECAY,
    SVM_C_VALUES,
    load_video_orders,
    save_subject_scores,
    train_cross_subject_fold,
)

PAPER_TARGETS = {"cls2": 0.693, "cls9": 0.352}


def parse_args() -> argparse.Namespace:
    """解析论文复现命令行参数。"""
    parser = argparse.ArgumentParser(description="复现 FACED 论文 DE+SVM 跨被试结果")
    parser.add_argument("--label-type", choices=["cls2", "cls9"], default="cls2")
    parser.add_argument("--n-folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=PAPER_SEED)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=_FACED_DIR / "results_models",
    )
    return parser.parse_args()


def main() -> None:
    """加载 123 人 DE 特征，完成全部跨被试折并保存汇总。"""
    args = parse_args()
    if args.n_folds < 2:
        raise ValueError("--n-folds 必须至少为 2")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_root / f"paper_svm_{args.label_type}_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    remarks_dir = (
        _FACED_DIR
        / "Code"
        / "Validation"
        / "Classification_validation"
        / "Svm_analysis"
        / "After_remarks"
    )

    print("加载 FACED DE 特征与实际视频播放顺序…")
    data = load_dataset(feature="de", label_type=args.label_type)
    X = data["X"]
    y = data["y"]
    video_orders = load_video_orders(remarks_dir, X.shape[0])
    config = {
        "experiment": "FACED paper DE+SVM cross-subject reproduction",
        "label_type": args.label_type,
        "n_subjects": int(X.shape[0]),
        "n_folds": args.n_folds,
        "n_channels": PAPER_CHANNELS,
        "n_bands": int(X.shape[3]),
        "n_features": int(PAPER_CHANNELS * X.shape[3]),
        "running_decay": RUNNING_DECAY,
        "lds": True,
        "channel_normalization": True,
        "seed": args.seed,
        "C_values": SVM_C_VALUES.tolist(),
        "paper_target_accuracy": PAPER_TARGETS[args.label_type],
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fold_results: list[dict] = []
    subject_scores: dict[int, float] = {}
    for fold in range(args.n_folds):
        print(f"\n======== SVM fold {fold + 1}/{args.n_folds} ========")
        result = train_cross_subject_fold(
            X=X,
            y=y,
            fold=fold,
            n_folds=args.n_folds,
            video_orders=video_orders,
            label_type=args.label_type,
            output_dir=output_dir / "folds",
            seed=args.seed,
        )
        fold_results.append(result)
        subject_scores.update(
            {int(subject): score for subject, score in result["subject_accuracy"].items()}
        )
        print(
            f"fold={fold} C={result['best_C']:g} "
            f"accuracy={result['pooled_accuracy']:.4f}"
        )

    scores = np.asarray([subject_scores[index] for index in range(X.shape[0])])
    mean_accuracy = float(scores.mean())
    standard_error = float(scores.std(ddof=0) / np.sqrt(len(scores)))
    target = PAPER_TARGETS[args.label_type]
    summary = {
        "model": "DE+LinearSVC",
        "protocol": f"{args.n_folds}-fold cross-subject",
        "mean_subject_accuracy": mean_accuracy,
        "standard_error": standard_error,
        "paper_target_accuracy": target,
        "difference_from_paper": mean_accuracy - target,
        "fold_pooled_accuracy": [result["pooled_accuracy"] for result in fold_results],
        "best_C_per_fold": [result["best_C"] for result in fold_results],
        "output_dir": str(output_dir),
    }
    save_subject_scores(output_dir / "subject_scores.csv", subject_scores)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n======== 论文复现汇总 ========")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
