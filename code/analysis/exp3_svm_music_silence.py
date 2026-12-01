"""用实验三检验音乐和静默是否可分。

每人 3 段音乐、1 段静默。一轮压成一个样本，按人留出。
不把同一轮的秒拆进训练和测试。音乐包含不同曲目，这是音乐对静默，不是实验一的五类风格。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "analysis"))

from l9_full_analysis import maybe_swap_int24_endian  # noqa: E402
from rerun_unified_20261125 import DATA, L9_RUNS, preprocess  # noqa: E402

OUT_DIR = ROOT / "results" / "svm_exp3_20261126"
ROUNDS_CSV = ROOT / "results" / "self_eeg_20261125" / "exp3_rounds.csv"
BANDS = (("theta", 4.0, 8.0), ("alpha", 8.0, 14.0), ("beta", 14.0, 30.0))
MARKER_COLS = (
    "beta_alpha_post",
    "theta_alpha_post",
    "alpha_rel_post",
    "gamma_alpha_post",
    "gamma_beta_post",
    "alpha_db_post",
)
C_GRID = tuple(float(v) for v in np.logspace(-2, 1, 7))
N_PERM = 100
RNG = np.random.default_rng(42)


def stimulus_vector(cleaned: np.ndarray, stim: pd.DataFrame, fs: float) -> np.ndarray | None:
    """主窗口 10–40 秒的差分熵。滤波时向两侧多留约 2 秒，方差只在主窗口上计算。"""
    t_stim = (stim["t_perf_ms"].to_numpy(dtype=float) - float(stim["t_perf_ms"].iloc[0])) / 1000.0
    in_window = (t_stim >= 8.0) & (t_stim <= 42.0)
    core = (t_stim >= 10.0) & (t_stim <= 40.0)
    if int(core.sum()) < fs * 20:
        return None
    idx = stim.index.to_numpy()
    wide = cleaned[idx[in_window]]
    wide = wide - wide.mean(axis=0)
    wide_pos = np.flatnonzero(in_window)
    core_pos = np.flatnonzero(core)
    lookup = {int(pos): local for local, pos in enumerate(wide_pos)}
    local = np.array([lookup[int(pos)] for pos in core_pos], dtype=int)
    parts: list[np.ndarray] = []
    for _name, lo, hi in BANDS:
        sos = butter(4, [lo, hi], btype="band", fs=fs, output="sos")
        filtered = sosfiltfilt(sos, wide, axis=0)[local]
        var = np.maximum(np.var(filtered, axis=0), 1e-12)
        parts.append(0.5 * np.log(2.0 * np.pi * np.e * var))
    return np.concatenate(parts)


def extract_de_rounds() -> pd.DataFrame:
    cache = OUT_DIR / "de_rounds.csv"
    if cache.exists():
        return pd.read_csv(cache)
    rows: list[dict[str, object]] = []
    for subject, run_name in L9_RUNS.items():
        run_dir = DATA / subject / run_name
        print(f"[exp3-svm] {subject}", flush=True)
        frame = pd.read_csv(run_dir / "eeg_raw16ch.csv")
        elapsed_s = (float(frame["t_wall_ms"].iloc[-1]) - float(frame["t_wall_ms"].iloc[0])) / 1000.0
        fs = float(len(frame) / max(elapsed_s, 1e-6))
        raw_int = frame[[f"CH{i}" for i in range(1, 17)]].to_numpy(dtype=np.int64)
        raw, _swapped = maybe_swap_int24_endian(raw_int)
        cleaned, keep, _info = preprocess(raw, fs)
        if keep != list(range(16)):
            raise RuntimeError(f"{subject} 通道不是完整的 16 路: {keep}")
        session = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
        for meta in session["rounds"]:
            stim = frame[(frame["round_index"] == meta["round_index"]) & (frame["phase"] == "stimulus")]
            if stim.empty:
                continue
            vector = stimulus_vector(cleaned, stim, fs)
            if vector is None:
                print(f"  skip round {meta['round_index']}", flush=True)
                continue
            row: dict[str, object] = {
                "subject_id": subject,
                "round_index": int(meta["round_index"]),
                "condition_type": meta["condition_type"],
                "condition_code": meta["condition_code"],
            }
            for i, value in enumerate(vector):
                row[f"de_{i:02d}"] = float(value)
            rows.append(row)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(cache, index=False)
    return table


def make_svm(c_value: float) -> LinearSVC:
    return LinearSVC(
        C=float(c_value),
        class_weight="balanced",
        random_state=42,
        max_iter=10000,
        dual="auto",
    )


def fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, c_value: float) -> np.ndarray:
    scaler = StandardScaler().fit(x_train)
    model = make_svm(c_value)
    model.fit(scaler.transform(x_train), y_train)
    return model.predict(scaler.transform(x_test))


def select_c(x: np.ndarray, y: np.ndarray, subjects: np.ndarray) -> float:
    best_c = C_GRID[0]
    best_score = -1.0
    for c_value in C_GRID:
        pred = np.empty_like(y)
        for held in np.unique(subjects):
            train = subjects != held
            if len(np.unique(y[train])) < 2:
                pred[subjects == held] = 1
                continue
            pred[subjects == held] = fit_predict(x[train], y[train], x[subjects == held], c_value)
        score = float(balanced_accuracy_score(y, pred))
        if score > best_score:
            best_score = score
            best_c = c_value
    return float(best_c)


def leave_one_subject(x: np.ndarray, y: np.ndarray, subjects: np.ndarray) -> dict[str, object]:
    pred = np.empty_like(y)
    chosen: dict[str, float] = {}
    for held in np.unique(subjects):
        train = subjects != held
        test = subjects == held
        c_value = select_c(x[train], y[train], subjects[train])
        chosen[str(held)] = c_value
        pred[test] = fit_predict(x[train], y[train], x[test], c_value)
    return summarize(y, pred, subjects, chosen)


def summarize(y: np.ndarray, pred: np.ndarray, subjects: np.ndarray, chosen: dict[str, float]) -> dict[str, object]:
    labels = np.array(["silence", "music"])
    cm = confusion_matrix(y, pred, labels=[0, 1])
    folds = []
    for subject in np.unique(subjects):
        mask = subjects == subject
        folds.append(
            {
                "subject_id": str(subject),
                "selected_C": chosen.get(str(subject)),
                "n": int(mask.sum()),
                "n_silence": int(np.sum(y[mask] == 0)),
                "n_music": int(np.sum(y[mask] == 1)),
                "accuracy": float(accuracy_score(y[mask], pred[mask])),
                "silence_correct": int(np.sum((y[mask] == 0) & (pred[mask] == 0))),
                "music_correct": int(np.sum((y[mask] == 1) & (pred[mask] == 1))),
            }
        )
    music_rate = float(np.mean(y == 1))
    return {
        "n": int(len(y)),
        "n_music": int(np.sum(y == 1)),
        "n_silence": int(np.sum(y == 0)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "silence_recall": float(cm[0, 0] / cm[0].sum()) if cm[0].sum() else 0.0,
        "music_recall": float(cm[1, 1] / cm[1].sum()) if cm[1].sum() else 0.0,
        "always_music_accuracy": music_rate,
        "always_music_balanced_accuracy": 0.5,
        "confusion_matrix": {"labels": labels.tolist(), "matrix": cm.tolist()},
        "folds": folds,
    }


def predict_fixed_c(x: np.ndarray, y: np.ndarray, subjects: np.ndarray, c_value: float) -> np.ndarray:
    pred = np.empty_like(y)
    for held in np.unique(subjects):
        train = subjects != held
        test = subjects == held
        if len(np.unique(y[train])) < 2:
            pred[test] = int(np.bincount(y[train]).argmax()) if len(y[train]) else 1
            continue
        pred[test] = fit_predict(x[train], y[train], x[test], c_value)
    return pred


def permutation_balanced(x: np.ndarray, y: np.ndarray, subjects: np.ndarray) -> dict[str, float]:
    observed_pred = predict_fixed_c(x, y, subjects, 1.0)
    observed = float(balanced_accuracy_score(y, observed_pred))
    scores = np.empty(N_PERM, dtype=float)
    for i in range(N_PERM):
        shuffled = RNG.permutation(y)
        pred = predict_fixed_c(x, shuffled, subjects, 1.0)
        scores[i] = balanced_accuracy_score(shuffled, pred)
    return {
        "C": 1.0,
        "observed_balanced_accuracy": observed,
        "n_perm": N_PERM,
        "null_mean_balanced_accuracy": float(scores.mean()),
        "null_p_greater_or_equal": float(np.mean(scores >= observed)),
    }


def run_feature_set(name: str, x: np.ndarray, y: np.ndarray, subjects: np.ndarray) -> dict[str, object]:
    result = leave_one_subject(x, y, subjects)
    result["feature_set"] = name
    result["n_features"] = int(x.shape[1])
    result["permutation_C1"] = permutation_balanced(x, y, subjects)
    print(
        name,
        "acc",
        round(float(result["accuracy"]), 3),
        "balanced",
        round(float(result["balanced_accuracy"]), 3),
        "silence_recall",
        round(float(result["silence_recall"]), 3),
        "perm_p",
        result["permutation_C1"]["null_p_greater_or_equal"],
        flush=True,
    )
    return result


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    de_table = extract_de_rounds()
    de_cols = [c for c in de_table.columns if c.startswith("de_")]
    y_de = (de_table["condition_type"].to_numpy() == "music").astype(int)
    subjects_de = de_table["subject_id"].to_numpy()
    de_result = run_feature_set("de_16ch_theta_alpha_beta", de_table[de_cols].to_numpy(dtype=float), y_de, subjects_de)

    markers = pd.read_csv(ROUNDS_CSV)
    markers = markers[markers["window"] == "prim_10_40"].reset_index(drop=True)
    y_m = (markers["condition_type"].to_numpy() == "music").astype(int)
    marker_result = run_feature_set(
        "post_window_markers",
        markers[list(MARKER_COLS)].to_numpy(dtype=float),
        y_m,
        markers["subject_id"].to_numpy(),
    )
    summary = {
        "question": "实验三：没见过的人，音乐和静默能不能分开",
        "unit": "一轮主窗口 10–40 秒一个样本",
        "split": "留一受试者。C 在其余人内部再留一人，按平衡准确率选择",
        "class_balance": "每人 3 段音乐、1 段静默。始终猜音乐会得到 75% 准确率，平衡准确率是 50%",
        "de": de_result,
        "markers": marker_result,
    }
    (OUT_DIR / "svm_exp3_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    de_table.assign(y_pred=np.nan).to_csv(OUT_DIR / "de_rounds_used.csv", index=False)


if __name__ == "__main__":
    main()
