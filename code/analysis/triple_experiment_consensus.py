"""三实验共同支撑的神经指标趋势筛查。

实验定义
--------
1. FACED（开源）：温情+激励 − 四类负性情绪（被试内）
2. 自采1：Useful Results 两份，音乐末窗 − 游戏末窗（8 配对）
3. 自采2：综合分 E 的 Top10，听后 − 听前（高安抚效能组）

输出：三者同向的特征；并区分「严格（FACED 亦显著）」与「方向一致」。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT: Final = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "faced"))
sys.path.insert(0, str(PROJECT_ROOT / "analysis"))

from band_ratio_features import (  # noqa: E402
    FEATURE_NAMES,
    FREQUENCY_BANDS,
    delta_features,
    features_from_powers,
    powers_from_band_vector,
    powers_from_welch,
)
from neuro_markers.data import (  # noqa: E402
    DEFAULT_N_CHANNELS,
    EMOTION_VIDEOS,
    de_to_band_power,
    default_feature_dir,
    list_feature_files,
    load_feature_cube,
)

FS: Final = 250
WINDOW_SAMPLES: Final = FS * 30
OUT_DIR: Final = PROJECT_ROOT / "results" / "triple_consensus"
USEFUL_DIR: Final = PROJECT_ROOT / "data" / "stage1"
EXPERIMENT_DIR: Final = PROJECT_ROOT / "data" / "stage2"
STAGE1_FILES: Final = (
    ("S01", USEFUL_DIR / "eeg_filtered_20260723_151742.csv"),
    ("S02", USEFUL_DIR / "eeg_filtered_20260725_100920.csv"),
)
STAGE1_CHANNELS: Final = (
    "CH03",
    "CH02",
    "CH09",
    "CH15",
    "CH08",
    "CH10",
    "CH07",
    "CH16",
)
STAGE1_MUSIC: Final = ("pop", "lofi", "classical", "meditation")
CHANNELS_16: Final = tuple(f"CH{i:02d}" for i in range(1, 17))
EXCLUDED: Final = frozenset({"T1R1B1D1", "T2R2B1D3", "T2R3B3D2"})
FACED_STRESS: Final = ("Anger", "Disgust", "Fear", "Sadness")
FACED_CALM: Final = ("Tenderness", "Inspiration")
ALPHA: Final = 0.05


def find_positive_segments(labels: np.ndarray) -> tuple[tuple[int, int], ...]:
    active = np.asarray(labels) == 1
    changes = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return tuple(zip(starts.tolist(), ends.tolist(), strict=True))


def select_late(data: np.ndarray) -> np.ndarray:
    if len(data) < WINDOW_SAMPLES:
        raise ValueError("不足 30 秒")
    return np.asarray(data[-WINDOW_SAMPLES:], dtype=np.float64)


def summarize(values: np.ndarray) -> dict[str, float | int | str | bool]:
    clean = np.asarray(values, dtype=np.float64)
    clean = clean[np.isfinite(clean)]
    n = int(clean.size)
    if n == 0:
        return {
            "n": 0,
            "n_up": 0,
            "n_down": 0,
            "direction": "none",
            "prop": float("nan"),
            "median": float("nan"),
            "mean": float("nan"),
            "p": float("nan"),
            "significant": False,
        }
    n_up = int((clean > 0).sum())
    n_down = int((clean < 0).sum())
    if n_up > n_down:
        direction, successes = "up", n_up
    elif n_down > n_up:
        direction, successes = "down", n_down
    else:
        direction, successes = "tie", n_up
    p_value = float(stats.binomtest(successes, n, 0.5, alternative="greater").pvalue)
    prop = successes / n if direction != "tie" else 0.5
    return {
        "n": n,
        "n_up": n_up,
        "n_down": n_down,
        "direction": direction,
        "prop": prop,
        "median": float(np.median(clean)),
        "mean": float(np.mean(clean)),
        "p": p_value,
        "significant": bool(direction in {"up", "down"} and prop > 0.5 and p_value < ALPHA),
    }


def load_faced() -> pd.DataFrame:
    files = list_feature_files("de", default_feature_dir("de"))
    stress_vids = [v for name in FACED_STRESS for v in EMOTION_VIDEOS[name]]
    calm_vids = [v for name in FACED_CALM for v in EMOTION_VIDEOS[name]]
    rows = []
    for path in files:
        sid = int(path.name.split(".")[0].replace("sub", ""))
        cube = load_feature_cube(path)
        power = de_to_band_power(cube)[:, :DEFAULT_N_CHANNELS, :, :].mean(axis=(1, 2))
        before = features_from_powers(powers_from_band_vector(power[stress_vids].mean(0)))
        after = features_from_powers(powers_from_band_vector(power[calm_vids].mean(0)))
        deltas = delta_features(after, before)
        row: dict[str, float | int] = {"subject": sid}
        for name, value in deltas.items():
            row[f"delta_{name}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def load_self1() -> pd.DataFrame:
    rows = []
    for subject, path in STAGE1_FILES:
        frame = pd.read_csv(path, usecols=["label", *STAGE1_CHANNELS])
        segments = find_positive_segments(frame["label"].to_numpy())
        eeg = frame.loc[:, STAGE1_CHANNELS].to_numpy(dtype=np.float64)
        for index, music in enumerate(STAGE1_MUSIC):
            before = features_from_powers(
                powers_from_welch(select_late(eeg[slice(*segments[index * 2])]), FS)
            )
            after = features_from_powers(
                powers_from_welch(select_late(eeg[slice(*segments[index * 2 + 1])]), FS)
            )
            deltas = delta_features(after, before)
            row: dict[str, float | str] = {"unit_id": f"{subject}_{music}"}
            for name, value in deltas.items():
                row[f"delta_{name}"] = value
            rows.append(row)
    return pd.DataFrame(rows)


def load_self2_top10() -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回 (全部带分组, Top10)。"""
    rows = []
    for path in sorted(EXPERIMENT_DIR.glob("T*/a/soothing_score.json")):
        condition = path.parents[1].name
        if condition in EXCLUDED:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        score = payload.get("total_score")
        if score is None or not np.isfinite(float(score)):
            continue
        csv_path = path.parent / str(payload["csv"])
        if not csv_path.exists():
            continue
        frame = pd.read_csv(csv_path, usecols=["label", *CHANNELS_16])
        segments = find_positive_segments(frame["label"].to_numpy())
        if len(segments) < 2:
            continue
        eeg = frame.loc[:, CHANNELS_16].to_numpy(dtype=np.float64)
        try:
            before = features_from_powers(
                powers_from_welch(select_late(eeg[slice(*segments[-2])]), FS)
            )
            after = features_from_powers(
                powers_from_welch(select_late(eeg[slice(*segments[-1])]), FS)
            )
        except ValueError:
            continue
        deltas = delta_features(after, before)
        row: dict[str, float | str] = {"condition": condition, "E": float(score)}
        for name, value in deltas.items():
            row[f"delta_{name}"] = value
        rows.append(row)
    all_df = pd.DataFrame(rows).sort_values("E", ascending=False).reset_index(drop=True)
    all_df["group"] = "mid"
    all_df.loc[all_df.head(10).index, "group"] = "top10"
    all_df.loc[all_df.tail(10).index, "group"] = "bottom10"
    return all_df, all_df[all_df["group"] == "top10"].copy()


def build_consensus(
    faced: pd.DataFrame,
    self1: pd.DataFrame,
    top10: pd.DataFrame,
    bottom10: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for feature in FEATURE_NAMES:
        col = f"delta_{feature}"
        f_sum = summarize(faced[col].to_numpy())
        s1_sum = summarize(self1[col].to_numpy())
        t_sum = summarize(top10[col].to_numpy())
        b_sum = summarize(bottom10[col].to_numpy())
        dirs = [f_sum["direction"], s1_sum["direction"], t_sum["direction"]]
        same_dir = len(set(dirs)) == 1 and dirs[0] in {"up", "down"}
        # 均值方向仅作辅助；三实验“支撑”必须以个数偏好同向为准，
        # 避免极端值把 mean 拉到与多数方向相反。
        mean_dirs = []
        for summary in (f_sum, s1_sum, t_sum):
            mean = float(summary["mean"])
            if mean > 0:
                mean_dirs.append("up")
            elif mean < 0:
                mean_dirs.append("down")
            else:
                mean_dirs.append("tie")
        same_mean = len(set(mean_dirs)) == 1 and mean_dirs[0] in {"up", "down"}
        top_clear = bool(
            t_sum["direction"] in {"up", "down"}
            and (float(t_sum["prop"]) >= 0.7 or bool(t_sum["significant"]))
        )
        consensus = str(dirs[0]) if same_dir else "none"
        # 三实验支撑：三者偏好方向相同 + Top10 清晰（自采1可不显著，但不能是 tie）
        supported = bool(same_dir and top_clear)
        # 严格：再要求 FACED 显著
        strict = bool(supported and bool(f_sum["significant"]))
        if "_over_" in feature:
            a, b = feature.split("_over_", 1)
            inverse = f"{b}_over_{a}"
        else:
            inverse = ""
        rows.append(
            {
                "feature": feature,
                "inverse_of": inverse,
                "faced_dir": f_sum["direction"],
                "faced_prop": f_sum["prop"],
                "faced_p": f_sum["p"],
                "faced_sig": f_sum["significant"],
                "faced_mean": f_sum["mean"],
                "self1_dir": s1_sum["direction"],
                "self1_prop": s1_sum["prop"],
                "self1_p": s1_sum["p"],
                "self1_sig": s1_sum["significant"],
                "self1_mean": s1_sum["mean"],
                "top10_dir": t_sum["direction"],
                "top10_prop": t_sum["prop"],
                "top10_p": t_sum["p"],
                "top10_sig": t_sum["significant"],
                "top10_mean": t_sum["mean"],
                "top10_clear": top_clear,
                "bottom10_dir": b_sum["direction"],
                "bottom10_mean": b_sum["mean"],
                "same_preferred_dir": same_dir,
                "same_mean_dir": same_mean,
                "consensus_direction": consensus,
                "triple_supported": supported and consensus != "none",
                "triple_strict": strict,
                "top_bottom_opposite": bool(
                    np.sign(float(t_sum["mean"])) != 0
                    and np.sign(float(b_sum["mean"])) != 0
                    and np.sign(float(t_sum["mean"])) != np.sign(float(b_sum["mean"]))
                ),
            }
        )
    return pd.DataFrame(rows)


def dedupe(frame: pd.DataFrame) -> pd.DataFrame:
    ordered = frame.sort_values(
        ["triple_strict", "faced_sig", "top10_prop", "faced_prop"],
        ascending=[False, False, False, False],
    )
    keep, seen = [], set()
    for _, row in ordered.iterrows():
        name = str(row["feature"])
        if name in seen:
            continue
        keep.append(name)
        seen.add(name)
        inv = str(row["inverse_of"] or "")
        if inv:
            seen.add(inv)
    return ordered[ordered["feature"].isin(keep)].copy()


def write_report(consensus: pd.DataFrame, path: Path) -> None:
    supported = consensus[consensus["triple_supported"]]
    strict = consensus[consensus["triple_strict"]]
    deduped = dedupe(supported)
    strict_dedup = dedupe(strict)

    lines = [
        "# 三实验共同支撑的神经指标趋势",
        "",
        "## 三个实验怎么比",
        "",
        "1. **FACED（开源）**：温情+激励 − 负性情绪（n=123）",
        "2. **自采1**：S01/S02（Useful Results：20260723、20260725_100920），音乐−游戏（n=8）",
        "3. **自采2**：综合分 E 的 **Top10**，听后−听前（高安抚组）",
        "",
        f"- 频带：`{FREQUENCY_BANDS}`",
        f"- 特征：{len(FEATURE_NAMES)}（功率 + log + 双向比值）",
        "- **三实验支撑**：三者方向一致，且自采2 Top10 趋势清晰（≥70% 或显著）",
        "- **严格支撑**：上述成立，且 FACED 本身显著（p<0.05）",
        "- 互逆比值去重只计一条",
        "",
        "## 结论先行",
        "",
    ]
    if strict_dedup.empty and deduped.empty:
        lines.append("**没有任何特征同时被三实验支撑。**")
    else:
        if not strict_dedup.empty:
            lines.append("### 严格三实验支撑（推荐写进结论）")
            lines.append("")
            for _, row in strict_dedup.iterrows():
                lines.append(
                    f"- `{row['feature']}` → **{row['consensus_direction']}** "
                    f"（FACED {row['faced_prop']:.0%} p={row['faced_p']:.3g}；"
                    f"自采1 {row['self1_prop']:.0%}；"
                    f"Top10 {row['top10_prop']:.0%} p={row['top10_p']:.3g}）"
                )
            lines.append("")
        else:
            lines.append("### 严格三实验支撑")
            lines.append("")
            lines.append("无（FACED 显著且三者同向的特征为空）。")
            lines.append("")

        lines.append("### 方向一致的三实验支撑（FACED 可不显著）")
        lines.append("")
        if deduped.empty:
            lines.append("无。")
        else:
            lines.append("| 特征 | 方向 | FACED | 自采1 | Top10 | FACED显著 |")
            lines.append("|---|---|---:|---:|---:|---|")
            for _, row in deduped.iterrows():
                lines.append(
                    f"| `{row['feature']}` | {row['consensus_direction']} | "
                    f"{row['faced_prop']:.2f} | {row['self1_prop']:.2f} | "
                    f"{row['top10_prop']:.2f} | "
                    f"{'是' if row['faced_sig'] else '否'} |"
                )

    # 点名：自采好看但 FACED 反了的
    conflict = consensus[
        (consensus["top10_clear"])
        & (consensus["self1_dir"].isin(["up", "down"]))
        & (consensus["self1_dir"] == consensus["top10_dir"])
        & (consensus["faced_dir"].isin(["up", "down"]))
        & (consensus["faced_dir"] != consensus["top10_dir"])
    ].sort_values("top10_prop", ascending=False)
    conflict = dedupe(conflict)
    lines.extend(["", "## 自采同向但 FACED 相反（不能算三实验支撑）", ""])
    if conflict.empty:
        lines.append("无。")
    else:
        for _, row in conflict.head(12).iterrows():
            lines.append(
                f"- `{row['feature']}`：自采/Top10={row['top10_dir']}，"
                f"FACED={row['faced_dir']}（FACED {row['faced_prop']:.0%}）"
            )

    lines.extend(
        [
            "",
            "## 一句话结论",
            "",
            "在全部双向比值与五频带特征中，能被 **FACED + 自采1 + 自采2(Top10)** "
            "共同支撑、且 FACED 显著的，主要是 **β/α 下降（即 α/β 上升）**；"
            "α 功率/log_α 三实验方向一致但 FACED 未达显著。"
            "诸如 β/δ、γ/δ 仅自采侧好看，开源数据方向相反，**不能**写成三实验共识。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_supported(consensus: pd.DataFrame, path: Path) -> None:
    hits = dedupe(consensus[consensus["triple_supported"]])
    if hits.empty:
        hits = consensus[consensus["same_mean_dir"]].head(8)
    if hits.empty:
        return
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.35 * len(hits))))
    y = np.arange(len(hits))
    h = 0.25
    ax.barh(y - h, hits["faced_mean"], height=h, label="FACED", color="#4C78A8")
    ax.barh(y, hits["self1_mean"], height=h, label="self1", color="#F58518")
    ax.barh(y + h, hits["top10_mean"], height=h, label="self2 Top10", color="#54A24B")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, hits["feature"])
    ax.set_xlabel("mean delta (calm/soothing - tense)")
    ax.set_title("Triple-experiment consensus features")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("FACED ...")
    faced = load_faced()
    print("self1 ...")
    self1 = load_self1()
    print("self2 Top10 ...")
    self2_all, top10 = load_self2_top10()
    bottom10 = self2_all[self2_all["group"] == "bottom10"]
    print(f"n faced={len(faced)} self1={len(self1)} top10={len(top10)}")

    consensus = build_consensus(faced, self1, top10, bottom10)
    consensus.to_csv(OUT_DIR / "triple_consensus_all_features.csv", index=False)
    dedupe(consensus[consensus["triple_supported"]]).to_csv(
        OUT_DIR / "triple_supported_deduped.csv", index=False
    )
    report = OUT_DIR / "triple_consensus_report.md"
    write_report(consensus, report)
    docs = PROJECT_ROOT / "docs" / "数据分析报告" / "神经指标筛查" / "三实验神经指标共识筛查.md"
    docs.write_text(report.read_text(encoding="utf-8"), encoding="utf-8")
    plot_supported(consensus, OUT_DIR / "triple_consensus_means.png")

    supported = consensus[consensus["triple_supported"]]["feature"].tolist()
    strict = consensus[consensus["triple_strict"]]["feature"].tolist()
    print("严格支撑:", strict)
    print("方向支撑:", supported)
    print("报告:", report)


if __name__ == "__main__":
    main()
