"""按 Suno 生成音乐的「实际测得参数」重新归类，并每个组合重选一首。

背景：
Suno 对 Prompt 中 T/R/B/D 的控制并不严格（见 suno_acoustic_drift_audit.py 的审计报告）。
因此不再按 Prompt 标签（T1R1B1D1 ...）分组，而是按每首歌实测的四个物理量分组：

- 速度 T：实测 BPM（bpm_tempogram_45_110），以 70 BPM 为界分为 T1（慢）/ T2（快）
- 节奏规律 R：脉冲清晰度（rhythm_pulse_clarity），按 108 首的三分位数分为 R1/R2/R3
- 音色明亮 B：频谱质心均值（spectral_centroid_mean_hz），按三分位数分为 B1/B2/B3
- 动态 D：动态范围 P95-P10（dynamic_range_p95_p10_db），按三分位数分为 D1/D2/D3

组合网格仍是 2×3×3×3 = 54 格，但只有被实测占据的格子才有歌。
每个被占据的格子选一首代表曲：优先选时长 >= 50 秒的候选，再取在标准化四维空间中
离该格子质心最近的一首（确定性规则，无随机）。

注意：三分位数的切点来自本批 108 首自身的分布，属于「相对等级」，不是绝对的 20/50/80。

输出（results/suno_actual_regroup/）：
1. tracks_actual_grouping.csv   —— 108 首：Prompt 标签、实测等级、所属组合、是否入选
2. selected_actual_groups.csv   —— 每个被占据组合入选的一首
3. regroup_summary.json         —— 切点、组合数、分布、聚类对照
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
AUDIT_CSV = ROOT / "results" / "suno_acoustic_audit" / "all_108_tracks_acoustic_features.csv"
OUT_DIR = ROOT / "results" / "suno_actual_regroup"

BPM_SPLIT = 70.0          # 60 与 80 BPM 的中点
MIN_PREFERRED_SEC = 50.0  # 优先选择的最短时长（秒），低于此时长的歌只在别无选择时入选
FEATURES = [
    "bpm_tempogram_45_110",
    "rhythm_pulse_clarity",
    "spectral_centroid_mean_hz",
    "dynamic_range_p95_p10_db",
]


def tertile_labels(values: pd.Series, prefix: str) -> tuple[pd.Series, list[float]]:
    """按 108 首自身的三分位数切成 prefix1/2/3，返回标签与两个切点。"""
    q1, q2 = np.quantile(values.to_numpy(), [1 / 3, 2 / 3])
    labels = np.where(values <= q1, f"{prefix}1", np.where(values <= q2, f"{prefix}2", f"{prefix}3"))
    return pd.Series(labels, index=values.index), [float(q1), float(q2)]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(AUDIT_CSV, encoding="utf-8-sig")
    df["prompt_label"] = df["cond"]

    # 1) 实测等级
    df["T_act"] = np.where(df["bpm_tempogram_45_110"] < BPM_SPLIT, "T1", "T2")
    df["R_act"], r_cuts = tertile_labels(df["rhythm_pulse_clarity"], "R")
    df["B_act"], b_cuts = tertile_labels(df["spectral_centroid_mean_hz"], "B")
    df["D_act"], d_cuts = tertile_labels(df["dynamic_range_p95_p10_db"], "D")
    df["actual_combo"] = df["T_act"] + df["R_act"] + df["B_act"] + df["D_act"]

    # 2) 组合规模与标准化空间中的质心
    scaler = StandardScaler()
    Z = scaler.fit_transform(df[FEATURES])
    df["_z_idx"] = np.arange(len(df))
    group_size = df.groupby("actual_combo")["cond"].transform("size")
    df["group_size"] = group_size

    selected_rows = []
    for combo, sub in df.groupby("actual_combo", sort=True):
        idx = sub["_z_idx"].to_numpy()
        centroid = Z[idx].mean(axis=0)
        pool = sub[sub["duration_sec"] >= MIN_PREFERRED_SEC]
        if pool.empty:
            pool = sub
        pool_idx = pool["_z_idx"].to_numpy()
        dists = np.linalg.norm(Z[pool_idx] - centroid, axis=1)
        chosen_idx = pool_idx[int(np.argmin(dists))]
        df.loc[df["_z_idx"] == chosen_idx, "selected"] = True
        selected_rows.append(chosen_idx)

    df["selected"] = df["selected"].fillna(False).astype(bool)
    df = df.drop(columns=["_z_idx"])

    # 3) 聚类对照：说明「自然聚类」并不明显
    silhouettes = {}
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(Z)
        silhouettes[k] = round(float(silhouette_score(Z, km.labels_)), 3)

    # 4) 输出
    keep_cols = [
        "prompt_label", "track_slot", "filename", "rel_path", "duration_sec",
        "bpm_tempogram_45_110", "rhythm_pulse_clarity", "spectral_centroid_mean_hz",
        "dynamic_range_p95_p10_db", "T_act", "R_act", "B_act", "D_act",
        "actual_combo", "group_size", "selected", "is_valid_exp2", "in_L9_library",
    ]
    df[keep_cols].sort_values(["actual_combo", "selected"], ascending=[True, False]).to_csv(
        OUT_DIR / "tracks_actual_grouping.csv", index=False, encoding="utf-8-sig"
    )
    sel = df[df["selected"]][keep_cols].sort_values("actual_combo")
    sel.to_csv(OUT_DIR / "selected_actual_groups.csv", index=False, encoding="utf-8-sig")

    group_sizes = df.groupby("actual_combo").size()
    summary = {
        "n_tracks": int(len(df)),
        "n_occupied_combos": int(group_sizes.size),
        "n_grid_combos": 54,
        "group_size_distribution": {int(k): int(v) for k, v in group_sizes.value_counts().sort_index().items()},
        "top_combos": {k: int(v) for k, v in group_sizes.sort_values(ascending=False).head(10).items()},
        "tertile_cuts": {"R_rhythm_pulse_clarity": r_cuts, "B_spectral_centroid_hz": b_cuts, "D_dynamic_range_db": d_cuts},
        "T_split_bpm": BPM_SPLIT,
        "T_counts": {k: int(v) for k, v in df["T_act"].value_counts().items()},
        "selected_duration_lt_50s": int((sel["duration_sec"] < MIN_PREFERRED_SEC).sum()),
        "kmeans_silhouette_by_k": silhouettes,
        "note": "组合网格切点来自本批数据；聚类轮廓系数最高仅约 0.25，说明实测参数没有明显的自然分团。",
    }
    (OUT_DIR / "regroup_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
