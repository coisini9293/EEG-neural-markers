"""一键训练 CNN / LSTM / RNN / SVM，结果写入独立文件夹。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

# 允许直接 python run_all.py
_PKG = Path(__file__).resolve().parent
_FACED = _PKG.parent
if str(_FACED) not in sys.path:
    sys.path.insert(0, str(_FACED))

from train_models.data import (  # noqa: E402
    channel_normalize,
    expand_xy,
    load_dataset,
    make_cross_subject_fold,
)
from train_models.train import TrainConfig, pick_device, train_svm, train_torch_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FACED: CNN/LSTM/RNN/SVM 训练（MPS）")
    p.add_argument("--feature", choices=["de", "psd"], default="de", help="特征类型")
    p.add_argument("--label-type", choices=["cls2", "cls9"], default="cls2", help="标签体系")
    p.add_argument("--models", nargs="+", default=["cnn", "lstm", "rnn", "svm"])
    p.add_argument("--n-folds", type=int, default=5, help="被试间折数")
    p.add_argument("--fold", type=int, default=0, help="使用第几折做验证")
    p.add_argument("--max-subjects", type=int, default=None, help="最多加载多少被试（调试用）")
    p.add_argument("--epochs", type=int, default=100, help="最大训练轮数（配合早停）")
    p.add_argument(
        "--patience",
        type=int,
        default=15,
        help="验证准确率连续多少轮不提升则早停",
    )
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="结果根目录，默认 faced/results_models/",
    )
    p.add_argument("--no-mps", action="store_true", help="禁用 MPS，强制 CPU")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_root = args.out_root or (_FACED / "results_models")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = out_root / f"{args.feature}_{args.label_type}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print("加载特征…")
    data = load_dataset(
        feature=args.feature,
        label_type=args.label_type,
        max_subjects=args.max_subjects,
    )
    X = channel_normalize(data["X"])
    y = data["y"]
    n_subs = X.shape[0]
    train_idx, val_idx = make_cross_subject_fold(n_subs, args.fold, args.n_folds)
    X_train, y_train, _ = expand_xy(X, y, train_idx)
    X_val, y_val, _ = expand_xy(X, y, val_idx)

    device = pick_device(prefer_mps=not args.no_mps)
    meta = {
        "feature": data["feature"],
        "label_type": data["label_type"],
        "n_subjects": int(n_subs),
        "n_classes": int(data["n_classes"]),
        "n_channels": int(data["n_channels"]),
        "n_bands": int(data["n_bands"]),
        "n_samples_per_subject": int(len(y)),
        "fold": args.fold,
        "n_folds": args.n_folds,
        "train_subjects": train_idx.tolist(),
        "val_subjects": val_idx.tolist(),
        "device": str(device),
        "models": args.models,
        "epochs": args.epochs,
        "patience": args.patience,
        "run_dir": str(run_dir),
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))

    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        patience=args.patience,
    )
    summary: dict = {"meta": meta, "results": {}}

    for name in args.models:
        key = name.lower()
        model_dir = run_dir / key
        print(f"\n======== 训练 {key} ========")
        if key == "svm":
            res = train_svm(X_train, y_train, X_val, y_val, model_dir, seed=args.seed)
        elif key in {"cnn", "lstm", "rnn"}:
            res = train_torch_model(
                key,
                X_train,
                y_train,
                X_val,
                y_val,
                n_classes=int(data["n_classes"]),
                out_dir=model_dir,
                cfg=cfg,
                device=device,
            )
        else:
            raise ValueError(f"不支持的模型: {name}")
        summary["results"][key] = {
            "accuracy": res["accuracy"],
            "macro_f1": res["macro_f1"],
            "seconds": res["seconds"],
            "device": res.get("device"),
            "best_epoch": res.get("best_epoch"),
            "epochs_ran": res.get("epochs_ran"),
            "early_stopped": res.get("early_stopped"),
        }

    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n======== 汇总 ========")
    print(json.dumps(summary["results"], ensure_ascii=False, indent=2))
    print(f"\n结果已保存到: {run_dir}")


if __name__ == "__main__":
    main()
