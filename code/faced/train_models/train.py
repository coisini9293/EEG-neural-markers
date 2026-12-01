"""训练与评估：CNN / LSTM / RNN（MPS）与 SVM。"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .models import build_model


@dataclass(frozen=True)
class TrainConfig:
    """功能：深度模型训练超参。"""

    epochs: int = 100
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    patience: int = 15


def pick_device(prefer_mps: bool = True) -> torch.device:
    """功能：优先选择 Apple MPS，其次 CUDA，否则 CPU。"""
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """功能：固定随机种子。"""
    np.random.seed(seed)
    torch.manual_seed(seed)


def _make_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    ds = TensorDataset(
        torch.from_numpy(X.astype(np.float32)),
        torch.from_numpy(y.astype(np.int64)),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_torch_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_classes: int,
    out_dir: Path,
    cfg: TrainConfig,
    device: torch.device | None = None,
) -> dict:
    """功能：在 MPS/CPU 上训练 CNN/LSTM/RNN 并保存最优权重。"""
    set_seed(cfg.seed)
    device = device or pick_device(True)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_ch, n_bands = X_train.shape[1], X_train.shape[2]
    model = build_model(model_name, n_ch, n_bands, n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    train_loader = _make_loader(X_train, y_train, cfg.batch_size, True)
    val_loader = _make_loader(X_val, y_val, cfg.batch_size, False)

    history: list[dict] = []
    best_acc = -1.0
    best_epoch = 0
    best_state = None
    waited = 0
    early_stopped = False
    t0 = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            running += float(loss.item()) * len(xb)

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb.to(device))
                preds.append(logits.argmax(dim=1).cpu().numpy())
                trues.append(yb.numpy())
        y_hat = np.concatenate(preds)
        y_true = np.concatenate(trues)
        acc = float(accuracy_score(y_true, y_hat))
        f1 = float(f1_score(y_true, y_hat, average="macro", zero_division=0))
        row = {
            "epoch": epoch,
            "train_loss": running / max(len(X_train), 1),
            "val_acc": acc,
            "val_macro_f1": f1,
        }
        history.append(row)
        print(f"[{model_name}] epoch={epoch}/{cfg.epochs} loss={row['train_loss']:.4f} acc={acc:.4f} f1={f1:.4f}")

        if acc > best_acc + 1e-6:
            best_acc = acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            waited = 0
        else:
            waited += 1
            if waited >= cfg.patience:
                early_stopped = True
                print(
                    f"[{model_name}] 早停：连续 {cfg.patience} 轮验证准确率未提升，"
                    f"最佳 epoch={best_epoch} acc={best_acc:.4f}"
                )
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, out_dir / f"{model_name}_best.pt")

    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            preds.append(model(xb.to(device)).argmax(1).cpu().numpy())
            trues.append(yb.numpy())
    y_hat = np.concatenate(preds)
    y_true = np.concatenate(trues)
    report = classification_report(y_true, y_hat, output_dict=True, zero_division=0)
    result = {
        "model": model_name,
        "device": str(device),
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "accuracy": float(accuracy_score(y_true, y_hat)),
        "macro_f1": float(f1_score(y_true, y_hat, average="macro", zero_division=0)),
        "best_epoch": int(best_epoch),
        "best_val_acc": float(best_acc),
        "epochs_ran": int(len(history)),
        "early_stopped": early_stopped,
        "seconds": float(time.time() - t0),
        "history": history,
        "classification_report": report,
        "config": asdict(cfg),
    }
    (out_dir / f"{model_name}_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def train_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    out_dir: Path,
    seed: int = 42,
) -> dict:
    """功能：线性 SVM 训练（CPU / sklearn），保存 joblib 与指标。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    x_tr = X_train.reshape(len(X_train), -1)
    x_va = X_val.reshape(len(X_val), -1)

    t0 = time.time()
    best_acc = -1.0
    best_C = None
    best_clf = None
    grid = []
    for C in 10.0 ** np.arange(-4, 1, 1.0):
        clf = LinearSVC(random_state=seed, C=float(C), max_iter=5000, dual="auto")
        clf.fit(x_tr, y_train)
        pred = clf.predict(x_va)
        acc = float(accuracy_score(y_val, pred))
        f1 = float(f1_score(y_val, pred, average="macro", zero_division=0))
        grid.append({"C": float(C), "val_acc": acc, "val_macro_f1": f1})
        print(f"[svm] C={C:g} acc={acc:.4f} f1={f1:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_C = float(C)
            best_clf = clf

    assert best_clf is not None
    joblib.dump(best_clf, out_dir / "svm_best.joblib")
    y_hat = best_clf.predict(x_va)
    result = {
        "model": "svm",
        "device": "cpu",
        "best_C": best_C,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "accuracy": float(accuracy_score(y_val, y_hat)),
        "macro_f1": float(f1_score(y_val, y_hat, average="macro", zero_division=0)),
        "seconds": float(time.time() - t0),
        "grid": grid,
        "classification_report": classification_report(
            y_val, y_hat, output_dict=True, zero_division=0
        ),
    }
    (out_dir / "svm_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result
