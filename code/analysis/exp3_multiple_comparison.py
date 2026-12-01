"""实验三（L9 补充实验）多重比较校正。

输入：results/self_eeg_20261125/exp3_rounds.csv（逐轮宽表，9 人 × 4 轮）
检验：每人音乐轮均值减静默轮，配对 Wilcoxon 双侧检验。
族：8 个指标 × 4 个时间窗 = 32 次检验。
校正：Bonferroni、Holm（逐步）、Benjamini-Hochberg（FDR）。
输出：results/self_eeg_20261125/exp3_multiple_comparison.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "results" / "self_eeg_20261125" / "exp3_rounds.csv"
OUTPUT = ROOT / "results" / "self_eeg_20261125" / "exp3_multiple_comparison.csv"

METRICS = [
    "beta_alpha_dir_log",
    "theta_alpha_dir_log",
    "alpha_rel_dir_log",
    "gamma_alpha_dir_log",
    "gamma_beta_dir_log",
    "alpha_db_dir_log",
    "eeg_core4_dir_log",
    "stai_delta",
]
WINDOWS = ["prim_10_40", "early_0_30", "late_30_60", "full_0_60"]


def paired_tests(df: pd.DataFrame) -> pd.DataFrame:
    """对每个 指标 × 窗口 做人内配对检验，返回原始 p 值。"""
    rows = []
    for win in WINDOWS:
        sub = df[df["window"] == win]
        for metric in METRICS:
            g = (
                sub.groupby(["subject_id", "condition_type"])[metric]
                .mean()
                .unstack()
                .dropna()
            )
            diff = g["music"] - g["silence"]
            p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
            rows.append(
                {
                    "window": win,
                    "metric": metric,
                    "n_subjects": len(diff),
                    "median_diff_music_minus_silence": float(np.median(diff)),
                    "raw_p": float(p),
                }
            )
    return pd.DataFrame(rows)


def bonferroni(p: np.ndarray) -> np.ndarray:
    """Bonferroni：每个 p 乘以检验总数，上限 1。"""
    m = len(p)
    return np.minimum(p * m, 1.0)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm 逐步校正：按 p 从小到大，乘以 (m - 排名 + 1)，并保证单调不减。"""
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min((m - rank) * p[idx], 1.0)
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR：控制错误发现率，比 Bonferroni 宽松。"""
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty(m)
    running_min = 1.0
    for k, idx in enumerate(order):
        rank_desc = m - k  # 原始从小到大的排名
        val = min(p[idx] * m / rank_desc, 1.0)
        running_min = min(running_min, val)
        adj[idx] = running_min
    return adj


def main() -> None:
    df = pd.read_csv(INPUT)
    res = paired_tests(df)
    p = res["raw_p"].to_numpy()
    res["bonferroni_p"] = bonferroni(p)
    res["holm_p"] = holm(p)
    res["bh_fdr_q"] = bh_fdr(p)
    res["pass_bonferroni_0.05"] = res["bonferroni_p"] < 0.05
    res["pass_holm_0.05"] = res["holm_p"] < 0.05
    res["pass_fdr_0.05"] = res["bh_fdr_q"] < 0.05
    res = res.sort_values("raw_p").reset_index(drop=True)
    res.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print(f"检验总数 m = {len(res)}；Bonferroni 门槛 = {0.05 / len(res):.5f}")
    print(res.round(4).to_string(index=False))
    print(f"\n已写入：{OUTPUT}")


if __name__ == "__main__":
    main()
