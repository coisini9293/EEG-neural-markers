"""全量五频带 + 双向比值筛查：开源 FACED、自采实验1、自采实验2。

目标
----
在统一频带定义下，计算：
  - 五频带功率与 log 功率
  - 任意两频带比值（分子分母互换，共 20 个）
并比较“情绪安抚侧 − 紧张侧”的变化量，找出**三个实验同向且各自有
明显趋势**的指标。

安抚对比定义（问题不等价，但方向可比）
------------------------------------
* FACED：温情(+激励)均值 − 四类负性情绪均值（被试内）
* 自采1：音乐末 30 s − 紧邻前段游戏末 30 s
* 自采2：音乐窗 − 诱发末 30 s（主分析用音乐末窗；同时报告早/中窗）

注意：FACED 无音乐干预，只能作情绪敏感性交叉证据，不能单独证明音乐疗效。
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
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
    BAND_NAMES,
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
    default_remarks_dir,
    list_feature_files,
    load_feature_cube,
    load_subject_scores,
)

FS: Final = 250
WINDOW_SECONDS: Final = 30
WINDOW_SAMPLES: Final = FS * WINDOW_SECONDS
CHANNELS_16: Final = tuple(f"CH{index:02d}" for index in range(1, 17))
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
STAGE1_FILES: Final = (
    ("S01", PROJECT_ROOT / "data" / "stage1" / "eeg_filtered_20260723_151742.csv"),
    ("S02", PROJECT_ROOT / "data" / "stage1" / "eeg_filtered_20260725_100920.csv"),
)
STAGE1_SUBJECTS: Final = ("S01", "S02")
STAGE1_MUSIC: Final = ("pop", "lofi", "classical", "meditation")
EXPERIMENT_DIR: Final = PROJECT_ROOT / "data" / "stage2"
EXCLUDED_CONDITIONS: Final = frozenset({"T1R1B1D1", "T2R2B1D3", "T2R3B3D2"})
OUTPUT_DIR: Final = PROJECT_ROOT / "results" / "full_band_ratio_screen"
ALPHA: Final = 0.05
FACED_STRESS: Final = ("Anger", "Disgust", "Fear", "Sadness")
FACED_CALM: Final = ("Tenderness", "Inspiration")


@dataclass(frozen=True)
class DirectionSummary:
    """单个实验、单个特征的方向检验结果。"""

    n: int
    median_delta: float
    mean_delta: float
    n_up: int
    n_down: int
    proportion_up: float
    proportion_down: float
    preferred_direction: str
    preferred_proportion: float
    binomial_p_one_sided: float
    wilcoxon_p_one_sided: float
    supports_trend: bool


def find_positive_segments(labels: np.ndarray) -> tuple[tuple[int, int], ...]:
    """返回 label=1 的半开连续区间。"""
    active = np.asarray(labels) == 1
    changes = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return tuple(zip(starts.tolist(), ends.tolist(), strict=True))


def select_window(data: np.ndarray, position: str) -> np.ndarray:
    """从一段数据中取开始、中间或末尾的等长窗。"""
    if len(data) < WINDOW_SAMPLES:
        raise ValueError(f"数据不足 {WINDOW_SECONDS} 秒：仅 {len(data) / FS:.1f} 秒")
    if position == "early":
        start = 0
    elif position == "middle":
        start = (len(data) - WINDOW_SAMPLES) // 2
    elif position == "late":
        start = len(data) - WINDOW_SAMPLES
    else:
        raise ValueError(f"未知窗口位置：{position}")
    return np.asarray(data[start : start + WINDOW_SAMPLES], dtype=np.float64)


def summarize_deltas(values: np.ndarray) -> DirectionSummary:
    """对一组变化量做方向与单侧检验（不预先锁定升降）。"""
    clean = np.asarray(values, dtype=np.float64)
    clean = clean[np.isfinite(clean)]
    n = int(clean.size)
    if n == 0:
        return DirectionSummary(
            n=0,
            median_delta=float("nan"),
            mean_delta=float("nan"),
            n_up=0,
            n_down=0,
            proportion_up=float("nan"),
            proportion_down=float("nan"),
            preferred_direction="none",
            preferred_proportion=float("nan"),
            binomial_p_one_sided=float("nan"),
            wilcoxon_p_one_sided=float("nan"),
            supports_trend=False,
        )
    n_up = int((clean > 0).sum())
    n_down = int((clean < 0).sum())
    # 零变化不计入方向分子，但仍保留在 n 中用于比例分母
    if n_up > n_down:
        preferred = "up"
        successes = n_up
        oriented = clean
    elif n_down > n_up:
        preferred = "down"
        successes = n_down
        oriented = -clean
    else:
        preferred = "tie"
        successes = n_up
        oriented = clean

    binomial = stats.binomtest(successes, n, p=0.5, alternative="greater")
    if n >= 2 and np.any(oriented != 0):
        wilcoxon = stats.wilcoxon(oriented, alternative="greater")
        wilcoxon_p = float(wilcoxon.pvalue)
    else:
        wilcoxon_p = float("nan")

    preferred_proportion = successes / n
    supports = (
        preferred in {"up", "down"}
        and preferred_proportion > 0.5
        and float(binomial.pvalue) < ALPHA
    )
    return DirectionSummary(
        n=n,
        median_delta=float(np.median(clean)),
        mean_delta=float(np.mean(clean)),
        n_up=n_up,
        n_down=n_down,
        proportion_up=n_up / n,
        proportion_down=n_down / n,
        preferred_direction=preferred,
        preferred_proportion=preferred_proportion,
        binomial_p_one_sided=float(binomial.pvalue),
        wilcoxon_p_one_sided=wilcoxon_p,
        supports_trend=supports,
    )


def summary_to_dict(summary: DirectionSummary) -> dict[str, float | int | str | bool]:
    """DirectionSummary → 可序列化字典。"""
    return {
        "n": summary.n,
        "median_delta": summary.median_delta,
        "mean_delta": summary.mean_delta,
        "n_up": summary.n_up,
        "n_down": summary.n_down,
        "proportion_up": summary.proportion_up,
        "proportion_down": summary.proportion_down,
        "preferred_direction": summary.preferred_direction,
        "preferred_proportion": summary.preferred_proportion,
        "binomial_p_one_sided": summary.binomial_p_one_sided,
        "wilcoxon_p_one_sided": summary.wilcoxon_p_one_sided,
        "supports_trend": summary.supports_trend,
    }


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """对有效 p 值做 BH-FDR；无效值保持 NaN。"""
    arr = np.asarray(p_values, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    if not np.any(valid):
        return out.tolist()
    p = arr[valid]
    order = np.argsort(p)
    ranked = p[order]
    m = ranked.size
    adjusted = ranked * m / (np.arange(1, m + 1))
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    restored = np.empty_like(ranked)
    restored[order] = adjusted
    out[valid] = restored
    return out.tolist()


def video_band_powers(cube: np.ndarray, feature: str) -> np.ndarray:
    """特征立方体 → (28, 5) 视频级五频带功率。"""
    power = de_to_band_power(cube) if feature.lower() == "de" else cube
    scalp = power[:, :DEFAULT_N_CHANNELS, :, :]
    return scalp.mean(axis=(1, 2))


def load_faced_deltas(feature: str = "de") -> pd.DataFrame:
    """FACED：被试内 calm − stress 的全特征变化。"""
    files = list_feature_files(feature, default_feature_dir(feature))
    rem_dir = default_remarks_dir()
    rows: list[dict[str, float | int | str]] = []
    stress_vids = [vid for name in FACED_STRESS for vid in EMOTION_VIDEOS[name]]
    calm_vids = [vid for name in FACED_CALM for vid in EMOTION_VIDEOS[name]]

    for path in files:
        sid = int(path.name.split(".")[0].replace("sub", ""))
        cube = load_feature_cube(path)
        band = video_band_powers(cube, feature)
        stress_power = powers_from_band_vector(band[stress_vids].mean(axis=0))
        calm_power = powers_from_band_vector(band[calm_vids].mean(axis=0))
        before = features_from_powers(stress_power)
        after = features_from_powers(calm_power)
        deltas = delta_features(after, before)

        scores, _ = load_subject_scores(rem_dir, sid)
        arousal = scores[:, 8]
        video_features = np.stack(
            [
                feature_vector_from_band_row(band[vid])
                for vid in range(band.shape[0])
            ],
            axis=0,
        )

        row: dict[str, float | int | str] = {
            "experiment": "faced",
            "unit_id": f"sub{sid:03d}",
            "contrast": "calm_minus_stress",
        }
        for index, name in enumerate(FEATURE_NAMES):
            row[f"delta_{name}"] = float(deltas[name])
            x = video_features[:, index]
            if np.std(x) < 1e-12 or np.std(arousal) < 1e-12:
                row[f"r_arousal_{name}"] = float("nan")
            else:
                row[f"r_arousal_{name}"] = float(np.corrcoef(x, arousal)[0, 1])
        rows.append(row)
    return pd.DataFrame(rows)


def feature_vector_from_band_row(band_row: np.ndarray) -> np.ndarray:
    """单视频五频带 → 特征向量。"""
    features = features_from_powers(powers_from_band_vector(band_row))
    return np.asarray([features[name] for name in FEATURE_NAMES], dtype=np.float64)


def load_stage1_deltas() -> pd.DataFrame:
    """自采实验1：音乐末窗 − 游戏末窗。"""
    rows: list[dict[str, float | str]] = []
    for subject, path in STAGE1_FILES:
        if not path.exists():
            raise FileNotFoundError(f"缺少自采实验1：{path}")
        frame = pd.read_csv(path, usecols=["label", *STAGE1_CHANNELS])
        segments = find_positive_segments(frame["label"].to_numpy())
        if len(segments) < 8:
            raise ValueError(f"{subject} 仅找到 {len(segments)} 个 label=1 段")
        eeg = frame.loc[:, STAGE1_CHANNELS].to_numpy(dtype=np.float64)
        for music_index, music_name in enumerate(STAGE1_MUSIC):
            game = select_window(eeg[slice(*segments[music_index * 2])], "late")
            music = select_window(eeg[slice(*segments[music_index * 2 + 1])], "late")
            before = features_from_powers(powers_from_welch(game, FS))
            after = features_from_powers(powers_from_welch(music, FS))
            deltas = delta_features(after, before)
            row: dict[str, float | str] = {
                "experiment": "self1",
                "unit_id": f"{subject}_{music_name}",
                "subject": subject,
                "music": music_name,
                "contrast": "music_late_minus_game_late",
                "window": "late",
            }
            for name, value in deltas.items():
                row[f"delta_{name}"] = value
            rows.append(row)
    return pd.DataFrame(rows)


def load_stage2_deltas() -> pd.DataFrame:
    """自采实验2：三个音乐时间窗相对诱发末窗。"""
    rows: list[dict[str, float | str]] = []
    errors: list[dict[str, str]] = []
    for score_path in sorted(EXPERIMENT_DIR.glob("T*/a/soothing_score.json")):
        condition = score_path.parents[1].name
        if condition in EXCLUDED_CONDITIONS:
            continue
        try:
            payload = json.loads(score_path.read_text(encoding="utf-8"))
            csv_path = score_path.parent / str(payload["csv"])
            if not csv_path.exists():
                raise FileNotFoundError(f"缺少 EEG：{csv_path}")
            frame = pd.read_csv(csv_path, usecols=["label", *CHANNELS_16])
            segments = find_positive_segments(frame["label"].to_numpy())
            if len(segments) < 2:
                raise ValueError("label=1 连续段少于 2")
            eeg = frame.loc[:, CHANNELS_16].to_numpy(dtype=np.float64)
            tense = select_window(eeg[slice(*segments[-2])], "late")
            music_full = eeg[slice(*segments[-1])]
            before = features_from_powers(powers_from_welch(tense, FS))
            stai_pre = float(payload["stai_pre"])
            stai_post = float(payload["stai_post"])
            for position in ("early", "middle", "late"):
                after = features_from_powers(
                    powers_from_welch(select_window(music_full, position), FS)
                )
                deltas = delta_features(after, before)
                row: dict[str, float | str] = {
                    "experiment": "self2",
                    "unit_id": condition,
                    "condition": condition,
                    "contrast": f"music_{position}_minus_tense_late",
                    "window": position,
                    "delta_stai": stai_pre - stai_post,
                }
                for name, value in deltas.items():
                    row[f"delta_{name}"] = value
                rows.append(row)
        except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError) as error:
            errors.append({"condition": condition, "error": str(error)})
    if not rows:
        raise RuntimeError(f"自采实验2无可用记录：{errors[:3]}")
    frame = pd.DataFrame(rows)
    frame.attrs["errors"] = errors
    return frame


def evaluate_experiment(
    frame: pd.DataFrame,
    experiment: str,
    *,
    window: str | None = None,
) -> pd.DataFrame:
    """对一个实验（可选窗口）汇总全部特征方向。"""
    subset = frame
    if window is not None and "window" in frame.columns:
        subset = frame[frame["window"] == window]
    rows: list[dict[str, float | int | str | bool]] = []
    for name in FEATURE_NAMES:
        column = f"delta_{name}"
        summary = summarize_deltas(subset[column].to_numpy(dtype=np.float64))
        row = {
            "experiment": experiment,
            "window": window or "na",
            "feature": name,
            **summary_to_dict(summary),
        }
        if "delta_stai" in subset.columns:
            oriented = subset[column].to_numpy(dtype=np.float64)
            stai = subset["delta_stai"].to_numpy(dtype=np.float64)
            valid = np.isfinite(oriented) & np.isfinite(stai)
            if valid.sum() >= 3 and np.std(oriented[valid]) > 0 and np.std(stai[valid]) > 0:
                rho, p_value = stats.spearmanr(oriented[valid], stai[valid])
                row["spearman_vs_stai"] = float(rho)
                row["spearman_p"] = float(p_value)
            else:
                row["spearman_vs_stai"] = float("nan")
                row["spearman_p"] = float("nan")
        if experiment == "faced":
            r_col = f"r_arousal_{name}"
            if r_col in subset.columns:
                r_vals = subset[r_col].to_numpy(dtype=np.float64)
                r_vals = r_vals[np.isfinite(r_vals)]
                if r_vals.size:
                    z = np.arctanh(np.clip(r_vals, -0.999999, 0.999999))
                    t_stat, p_two = stats.ttest_1samp(z, 0.0)
                    row["mean_r_arousal"] = float(np.tanh(z.mean()))
                    row["r_arousal_p_two"] = float(p_two)
                    row["r_arousal_direction"] = (
                        "neg" if row["mean_r_arousal"] < 0 else "pos"
                    )
        rows.append(row)
    result = pd.DataFrame(rows)
    result["binomial_p_fdr"] = benjamini_hochberg(
        result["binomial_p_one_sided"].tolist()
    )
    result["supports_trend_fdr"] = (
        (result["preferred_direction"].isin(["up", "down"]))
        & (result["preferred_proportion"] > 0.5)
        & (result["binomial_p_fdr"] < ALPHA)
    )
    return result


def cross_experiment_consensus(
    faced: pd.DataFrame,
    self1: pd.DataFrame,
    self2: pd.DataFrame,
) -> pd.DataFrame:
    """三实验同向一致表。"""
    rows: list[dict[str, object]] = []
    for name in FEATURE_NAMES:
        f_row = faced.loc[faced["feature"] == name].iloc[0]
        s1_row = self1.loc[self1["feature"] == name].iloc[0]
        s2_row = self2.loc[self2["feature"] == name].iloc[0]
        directions = [
            str(f_row["preferred_direction"]),
            str(s1_row["preferred_direction"]),
            str(s2_row["preferred_direction"]),
        ]
        same_direction = (
            len(set(directions)) == 1 and directions[0] in {"up", "down"}
        )
        all_support_raw = bool(
            f_row["supports_trend"]
            and s1_row["supports_trend"]
            and s2_row["supports_trend"]
            and same_direction
        )
        all_support_fdr = bool(
            f_row["supports_trend_fdr"]
            and s1_row["supports_trend_fdr"]
            and s2_row["supports_trend_fdr"]
            and same_direction
        )
        # 宽松：三实验中位变化同号（不要求显著性）
        medians = [
            float(f_row["median_delta"]),
            float(s1_row["median_delta"]),
            float(s2_row["median_delta"]),
        ]
        signs = [np.sign(value) for value in medians if np.isfinite(value) and value != 0]
        same_median_sign = len(signs) == 3 and len(set(signs)) == 1
        rows.append(
            {
                "feature": name,
                "faced_direction": f_row["preferred_direction"],
                "faced_prop": f_row["preferred_proportion"],
                "faced_p": f_row["binomial_p_one_sided"],
                "faced_median": f_row["median_delta"],
                "faced_supports": bool(f_row["supports_trend"]),
                "self1_direction": s1_row["preferred_direction"],
                "self1_prop": s1_row["preferred_proportion"],
                "self1_p": s1_row["binomial_p_one_sided"],
                "self1_median": s1_row["median_delta"],
                "self1_supports": bool(s1_row["supports_trend"]),
                "self2_direction": s2_row["preferred_direction"],
                "self2_prop": s2_row["preferred_proportion"],
                "self2_p": s2_row["binomial_p_one_sided"],
                "self2_median": s2_row["median_delta"],
                "self2_supports": bool(s2_row["supports_trend"]),
                "same_preferred_direction": same_direction,
                "same_median_sign": same_median_sign,
                "triple_support_uncorrected": all_support_raw,
                "triple_support_fdr": all_support_fdr,
                "consensus_direction": directions[0] if same_direction else "none",
            }
        )
    return pd.DataFrame(rows).sort_values(
        by=[
            "triple_support_fdr",
            "triple_support_uncorrected",
            "same_preferred_direction",
            "same_median_sign",
            "feature",
        ],
        ascending=[False, False, False, False, True],
    )


def plot_consensus(consensus: pd.DataFrame, path: Path) -> None:
    """绘制三实验同向特征的中位变化条形图。"""
    hits = consensus[
        consensus["same_preferred_direction"] | consensus["same_median_sign"]
    ].copy()
    if hits.empty:
        hits = consensus.head(12)
    else:
        hits = hits.head(20)
    fig, ax = plt.subplots(figsize=(11, max(4.5, 0.35 * len(hits))))
    y = np.arange(len(hits))
    height = 0.25
    ax.barh(y - height, hits["faced_median"], height=height, label="FACED", color="#4C78A8")
    ax.barh(y, hits["self1_median"], height=height, label="self1", color="#F58518")
    ax.barh(y + height, hits["self2_median"], height=height, label="self2", color="#54A24B")
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(hits["feature"].tolist())
    ax.set_xlabel("median delta (calm - tense)")
    ax.set_title("Cross-experiment same-direction features")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_report(
    consensus: pd.DataFrame,
    faced_sum: pd.DataFrame,
    self1_sum: pd.DataFrame,
    self2_sum: pd.DataFrame,
    path: Path,
    *,
    consensus_early: pd.DataFrame | None = None,
) -> None:
    """写出中文结论报告。"""
    strict = consensus[consensus["triple_support_uncorrected"]]
    fdr_hits = consensus[consensus["triple_support_fdr"]]
    direction_hits = consensus[consensus["same_preferred_direction"]]
    median_hits = consensus[consensus["same_median_sign"]]

    lines = [
        "# 五频带与双向比值全量筛查报告",
        "",
        "## 方法摘要",
        "",
        f"- 频带（Hz）：`{FREQUENCY_BANDS}`",
        f"- 特征数：{len(FEATURE_NAMES)}（5 功率 + 5 log 功率 + 20 双向比值）",
        "- FACED 对比：温情+激励 − 愤怒/厌恶/恐惧/悲伤（被试内）",
        "- 自采1：音乐末 30 s − 游戏末 30 s（S01–S02 × 4 音乐，n=8）",
        "- 自采2 主分析：音乐末 30 s − 诱发末 30 s；并报告音乐开始 30 s 敏感性",
        "- “明显趋势”：偏好方向占比 > 50% 且单侧精确二项 p < 0.05",
        "- “三实验支持”：三套数据偏好方向相同，且各自满足明显趋势",
        "",
        "## 结论先行",
        "",
    ]
    if not fdr_hits.empty:
        lines.append(
            f"在 BH-FDR 校正后，共有 **{len(fdr_hits)}** 个特征被三实验共同支持："
            + "、".join(fdr_hits["feature"].tolist())
            + "。"
        )
    elif not strict.empty:
        lines.append(
            f"未校正显著性下，共有 **{len(strict)}** 个特征被三实验共同支持："
            + "、".join(strict["feature"].tolist())
            + "。经 FDR 后无特征通过，解释时需谨慎。"
        )
    else:
        lines.append(
            "在“三实验同向且各自显著”的严格标准下，**没有特征全部通过**。"
            "下面给出同向偏好与同号中位变化的宽松结果，供候选筛选，"
            "不能写成已验证安抚生物标志。"
        )
    lines.extend(["", "### 严格三实验支持（未校正）", ""])
    if strict.empty:
        lines.append("无。")
    else:
        lines.append("| 特征 | 方向 | FACED比例 | 自采1比例 | 自采2比例 |")
        lines.append("|---|---|---:|---:|---:|")
        for _, row in strict.iterrows():
            lines.append(
                f"| `{row['feature']}` | {row['consensus_direction']} | "
                f"{row['faced_prop']:.2f} | {row['self1_prop']:.2f} | "
                f"{row['self2_prop']:.2f} |"
            )

    lines.extend(["", "### 三实验偏好方向相同（可不显著）", ""])
    if direction_hits.empty:
        lines.append("无。")
    else:
        lines.append("| 特征 | 方向 | FACED p | 自采1 p | 自采2 p | 各自显著? |")
        lines.append("|---|---|---:|---:|---:|---|")
        for _, row in direction_hits.iterrows():
            flags = (
                f"{int(row['faced_supports'])}/"
                f"{int(row['self1_supports'])}/"
                f"{int(row['self2_supports'])}"
            )
            lines.append(
                f"| `{row['feature']}` | {row['consensus_direction']} | "
                f"{row['faced_p']:.4g} | {row['self1_p']:.4g} | "
                f"{row['self2_p']:.4g} | {flags} |"
            )

    lines.extend(["", "### 三实验中位 Δ 同号", ""])
    if median_hits.empty:
        lines.append("无。")
    else:
        for feature in median_hits["feature"].tolist():
            lines.append(f"- `{feature}`")

    # 各实验单独显著最多的若干项
    lines.extend(["", "## 各实验单独显著（未校正，供对照）", ""])
    for label, table in (
        ("FACED", faced_sum),
        ("自采1", self1_sum),
        ("自采2(末窗)", self2_sum),
    ):
        hits = table[table["supports_trend"]].sort_values("binomial_p_one_sided")
        lines.append(f"### {label}（n 显著 = {len(hits)}）")
        lines.append("")
        if hits.empty:
            lines.append("无。")
        else:
            for _, row in hits.head(15).iterrows():
                lines.append(
                    f"- `{row['feature']}` {row['preferred_direction']} "
                    f"prop={row['preferred_proportion']:.2f} "
                    f"p={row['binomial_p_one_sided']:.4g}"
                )
        lines.append("")

    if consensus_early is not None:
        early_dir = consensus_early[consensus_early["same_preferred_direction"]]
        early_strict = consensus_early[consensus_early["triple_support_uncorrected"]]
        lines.extend(["", "## 敏感性：自采2改用音乐开始30秒", ""])
        if early_strict.empty:
            lines.append("严格三实验支持仍为无。")
        else:
            lines.append(
                "严格三实验支持："
                + "、".join(f"`{x}`" for x in early_strict["feature"].tolist())
            )
        if early_dir.empty:
            lines.append("同向偏好：无。")
        else:
            lines.append("同向偏好特征：")
            for _, row in early_dir.iterrows():
                lines.append(
                    f"- `{row['feature']}` {row['consensus_direction']} "
                    f"(FACED/自采1/自采2显著="
                    f"{int(row['faced_supports'])}/"
                    f"{int(row['self1_supports'])}/"
                    f"{int(row['self2_supports'])})"
                )
        lines.append("")

    lines.extend(
        [
            "## 解读边界",
            "",
            "1. FACED 是情绪视频，不是音乐安抚实验。",
            "2. 自采1 只有 12 个配对，检验力低；不显著不等于无趋势。",
            "3. 自采2 条件记录缺少可审计被试编号，存在伪重复风险。",
            "4. 本筛查是探索性的；正式结论应预先锁定少量指标再复验。",
            "5. `alpha_over_beta` 与 `beta_over_alpha` 是同一比值的互逆，计数时只算一条证据。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """运行全量筛查并落盘。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("加载 FACED ...")
    faced_rows = load_faced_deltas("de")
    print(f"  被试数 = {len(faced_rows)}")

    print("加载自采实验1 ...")
    self1_rows = load_stage1_deltas()
    print(f"  配对数 = {len(self1_rows)}")

    print("加载自采实验2 ...")
    self2_rows = load_stage2_deltas()
    print(
        f"  条件×窗 = {len(self2_rows)}；错误 = {len(self2_rows.attrs.get('errors', []))}"
    )

    faced_sum = evaluate_experiment(faced_rows, "faced")
    self1_sum = evaluate_experiment(self1_rows, "self1", window="late")
    self2_late = evaluate_experiment(self2_rows, "self2", window="late")
    self2_early = evaluate_experiment(self2_rows, "self2", window="early")
    self2_middle = evaluate_experiment(self2_rows, "self2", window="middle")

    consensus_late = cross_experiment_consensus(faced_sum, self1_sum, self2_late)
    consensus_early = cross_experiment_consensus(faced_sum, self1_sum, self2_early)

    faced_rows.to_csv(OUTPUT_DIR / "faced_unit_deltas.csv", index=False)
    self1_rows.to_csv(OUTPUT_DIR / "self1_unit_deltas.csv", index=False)
    self2_rows.to_csv(OUTPUT_DIR / "self2_unit_deltas.csv", index=False)
    faced_sum.to_csv(OUTPUT_DIR / "faced_feature_summary.csv", index=False)
    self1_sum.to_csv(OUTPUT_DIR / "self1_feature_summary.csv", index=False)
    self2_late.to_csv(OUTPUT_DIR / "self2_late_feature_summary.csv", index=False)
    self2_early.to_csv(OUTPUT_DIR / "self2_early_feature_summary.csv", index=False)
    self2_middle.to_csv(OUTPUT_DIR / "self2_middle_feature_summary.csv", index=False)
    consensus_late.to_csv(OUTPUT_DIR / "consensus_self2_late.csv", index=False)
    consensus_early.to_csv(OUTPUT_DIR / "consensus_self2_early.csv", index=False)

    plot_consensus(consensus_late, OUTPUT_DIR / "consensus_median_deltas_late.png")
    write_report(
        consensus_late,
        faced_sum,
        self1_sum,
        self2_late,
        OUTPUT_DIR / "full_band_ratio_screen_report.md",
        consensus_early=consensus_early,
    )
    # 同步一份到 docs，方便阅读
    docs_copy = PROJECT_ROOT / "docs" / "数据分析报告" / "神经指标筛查" / "五频带双向比值全量筛查报告.md"
    docs_copy.write_text(
        (OUTPUT_DIR / "full_band_ratio_screen_report.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    payload = {
        "definitions": {
            "bands_hz": FREQUENCY_BANDS,
            "features": list(FEATURE_NAMES),
            "faced_contrast": {
                "calm": list(FACED_CALM),
                "stress": list(FACED_STRESS),
            },
            "self1_contrast": "music_late_minus_game_late",
            "self2_primary_window": "late",
            "support_rule": (
                "preferred direction proportion > 0.5 and one-sided exact binomial p < 0.05"
            ),
            "triple_support_rule": (
                "same preferred direction across faced/self1/self2 and each supports_trend"
            ),
        },
        "n_units": {
            "faced": int(len(faced_rows)),
            "self1": int(len(self1_rows)),
            "self2_conditions_late": int(
                self2_rows[self2_rows["window"] == "late"]["unit_id"].nunique()
            ),
        },
        "self2_errors": self2_rows.attrs.get("errors", []),
        "triple_support_uncorrected_late": consensus_late[
            consensus_late["triple_support_uncorrected"]
        ]["feature"].tolist(),
        "triple_support_fdr_late": consensus_late[consensus_late["triple_support_fdr"]][
            "feature"
        ].tolist(),
        "same_direction_late": consensus_late[
            consensus_late["same_preferred_direction"]
        ]["feature"].tolist(),
        "same_median_sign_late": consensus_late[consensus_late["same_median_sign"]][
            "feature"
        ].tolist(),
        "triple_support_uncorrected_early": consensus_early[
            consensus_early["triple_support_uncorrected"]
        ]["feature"].tolist(),
        "same_direction_early": consensus_early[
            consensus_early["same_preferred_direction"]
        ]["feature"].tolist(),
    }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== 主结论（自采2用末窗）===")
    print("严格三实验支持:", payload["triple_support_uncorrected_late"])
    print("FDR 后三实验支持:", payload["triple_support_fdr_late"])
    print("同向偏好:", payload["same_direction_late"])
    print("中位同号:", payload["same_median_sign_late"])
    print(f"报告: {OUTPUT_DIR / 'full_band_ratio_screen_report.md'}")


if __name__ == "__main__":
    main()
