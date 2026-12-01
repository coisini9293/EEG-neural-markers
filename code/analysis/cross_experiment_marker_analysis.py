"""统一复核阶段二 EEG 神经标志的方向与稳健性。

本脚本不沿用综合评分中的双重对数 ``log10(mean(DE))``，而是从 EEG
时序统一重算标准频带功率：

* beta_alpha = mean(beta power) / mean(alpha power)
* theta_alpha = mean(theta power) / mean(alpha power)
* alpha_log = log10(mean(alpha power))

基线与音乐均使用等长 30 秒窗，并分别检查音乐开始、中段、末段，避免把
30 秒诱发基线与数分钟完整音乐段直接比较。统计单位是一次条件记录；由于
数据文件没有可审计的被试编号，结果只能视为本批记录的探索性描述。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import welch

FS: Final = 250
WINDOW_SECONDS: Final = 30
WINDOW_SAMPLES: Final = FS * WINDOW_SECONDS
CHANNELS: Final = tuple(f"CH{index:02d}" for index in range(1, 17))
FREQUENCY_BANDS: Final = {
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}
EXCLUDED_CONDITIONS: Final = frozenset(
    {
        "T1R1B1D1",  # 问卷使用默认值，非实测
        "T2R2B1D3",  # 8 个坏通道
    }
)

PROJECT_ROOT: Final = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR: Final = PROJECT_ROOT / "data" / "stage2"
QC_PATH: Final = (
    PROJECT_ROOT
    / "code"
    / "student"
    / "Results"
    / "qc_experimental_data"
    / "quality_metrics_post_label1_practical.csv"
)
OUTPUT_DIR: Final = PROJECT_ROOT / "results" / "cross_experiment"
STAGE1_FILES: Final = (
    ("S01", PROJECT_ROOT / "data" / "stage1" / "eeg_filtered_20260723_151742.csv"),
    ("S02", PROJECT_ROOT / "data" / "stage1" / "eeg_filtered_20260725_100920.csv"),
)
STAGE1_SUBJECTS: Final = ("S01", "S02")
STAGE1_MUSIC: Final = ("pop", "lofi", "classical", "meditation")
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


@dataclass(frozen=True)
class MarkerSet:
    """三个统一定义的神经标志。"""

    beta_alpha: float
    theta_alpha: float
    alpha_log: float


def find_positive_segments(labels: np.ndarray) -> tuple[tuple[int, int], ...]:
    """返回 label=1 的半开连续区间。"""
    active = np.asarray(labels) == 1
    changes = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return tuple(zip(starts.tolist(), ends.tolist(), strict=True))


def select_window(data: np.ndarray, position: str) -> np.ndarray:
    """从一段数据中取开始、中间或末尾的 30 秒窗。"""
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


def band_powers(data: np.ndarray) -> dict[str, np.ndarray]:
    """用 Welch PSD 计算每通道标准频带功率。"""
    centered = data - np.mean(data, axis=0, keepdims=True)
    frequencies, psd = welch(
        centered,
        fs=FS,
        nperseg=FS * 2,
        noverlap=FS,
        axis=0,
        detrend="constant",
        scaling="density",
    )
    powers: dict[str, np.ndarray] = {}
    for name, (low, high) in FREQUENCY_BANDS.items():
        mask = (frequencies >= low) & (frequencies < high)
        powers[name] = np.trapz(psd[mask], frequencies[mask], axis=0)
    return powers


def compute_markers(data: np.ndarray, aggregation: str) -> MarkerSet:
    """按全局均值或通道中位数聚合频带功率。"""
    powers = band_powers(data)
    epsilon = np.finfo(np.float64).tiny
    if aggregation == "global":
        theta = float(np.mean(powers["theta"]))
        alpha = float(np.mean(powers["alpha"]))
        beta = float(np.mean(powers["beta"]))
        return MarkerSet(
            beta_alpha=beta / max(alpha, epsilon),
            theta_alpha=theta / max(alpha, epsilon),
            alpha_log=float(np.log10(max(alpha, epsilon))),
        )
    if aggregation == "channel_median":
        alpha = np.maximum(powers["alpha"], epsilon)
        return MarkerSet(
            beta_alpha=float(np.median(powers["beta"] / alpha)),
            theta_alpha=float(np.median(powers["theta"] / alpha)),
            alpha_log=float(np.median(np.log10(alpha))),
        )
    raise ValueError(f"未知聚合方法：{aggregation}")


def read_stai(score_path: Path) -> tuple[float, float]:
    """读取实测 STAI 前后分。"""
    payload = json.loads(score_path.read_text(encoding="utf-8"))
    return float(payload["stai_pre"]), float(payload["stai_post"])


def extract_record_rows(score_path: Path) -> list[dict[str, float | str]]:
    """统一重算一个条件在三个音乐时间窗下的指标。"""
    payload = json.loads(score_path.read_text(encoding="utf-8"))
    condition = score_path.parents[1].name
    csv_path = score_path.parent / str(payload["csv"])
    if not csv_path.exists():
        raise FileNotFoundError(f"缺少 EEG 文件：{csv_path}")

    frame = pd.read_csv(csv_path, usecols=["label", *CHANNELS])
    segments = find_positive_segments(frame["label"].to_numpy())
    if len(segments) < 2:
        raise ValueError(f"{condition} 的 label=1 连续段少于 2 段")

    tense_bounds, music_bounds = segments[-2], segments[-1]
    eeg = frame.loc[:, CHANNELS].to_numpy(dtype=np.float64)
    tense = eeg[slice(*tense_bounds)]
    music = eeg[slice(*music_bounds)]
    baseline = select_window(tense, "late")
    stai_pre, stai_post = read_stai(score_path)
    date_match = re.search(r"(\d{8})", csv_path.name)
    acquisition_date = date_match.group(1) if date_match else "unknown"

    rows: list[dict[str, float | str]] = []
    for aggregation in ("global", "channel_median"):
        before = compute_markers(baseline, aggregation)
        for position in ("early", "middle", "late"):
            after = compute_markers(select_window(music, position), aggregation)
            rows.append(
                {
                    "condition": condition,
                    "acquisition_date": acquisition_date,
                    "aggregation": aggregation,
                    "window": position,
                    "stai_pre": stai_pre,
                    "stai_post": stai_post,
                    "delta_stai": stai_pre - stai_post,
                    "delta_beta_alpha": after.beta_alpha - before.beta_alpha,
                    "delta_theta_alpha": after.theta_alpha - before.theta_alpha,
                    "delta_alpha_log": after.alpha_log - before.alpha_log,
                }
            )
    return rows


def exact_direction_summary(values: pd.Series, expected_sign: int) -> dict[str, float | int]:
    """方向比例、精确区间、符号检验与 Wilcoxon 检验。"""
    clean = values.dropna().astype(float)
    oriented = clean * expected_sign
    successes = int((oriented > 0).sum())
    n = int(len(clean))
    binomial = stats.binomtest(successes, n, p=0.5, alternative="greater")
    interval = stats.binomtest(successes, n, p=0.5).proportion_ci(
        confidence_level=0.95,
        method="exact",
    )
    wilcoxon = stats.wilcoxon(oriented, alternative="greater")
    return {
        "n": n,
        "expected_count": successes,
        "expected_proportion": successes / n,
        "proportion_ci95_low": float(interval.low),
        "proportion_ci95_high": float(interval.high),
        "binomial_p_one_sided": float(binomial.pvalue),
        "median_oriented_delta": float(np.median(oriented)),
        "wilcoxon_p_one_sided": float(wilcoxon.pvalue),
    }


def summarize_subset(frame: pd.DataFrame) -> dict[str, object]:
    """汇总一个窗口与聚合口径。"""
    directions = {
        "beta_alpha_down": ("delta_beta_alpha", -1),
        "theta_alpha_up": ("delta_theta_alpha", 1),
        "alpha_log_up": ("delta_alpha_log", 1),
    }
    marker_results: dict[str, object] = {}
    for label, (column, expected_sign) in directions.items():
        summary = exact_direction_summary(frame[column], expected_sign)
        oriented = frame[column] * expected_sign
        valid = oriented.notna() & frame["delta_stai"].notna()
        rho, p_value = stats.spearmanr(
            oriented[valid],
            frame.loc[valid, "delta_stai"],
        )
        marker_results[label] = {
            **summary,
            "spearman_vs_stai_improvement": float(rho),
            "spearman_p": float(p_value),
        }
    all_three = (
        (frame["delta_beta_alpha"] < 0)
        & (frame["delta_theta_alpha"] > 0)
        & (frame["delta_alpha_log"] > 0)
    )
    return {
        "n_records": int(len(frame)),
        "all_three_count": int(all_three.sum()),
        "all_three_proportion": float(all_three.mean()),
        "markers": marker_results,
    }


def recompute_stage1() -> tuple[pd.DataFrame, dict[str, object]]:
    """用相同 Welch 定义重算阶段一三份完整记录。"""
    rows: list[dict[str, float | str]] = []
    for subject, path in STAGE1_FILES:
        if not path.exists():
            raise FileNotFoundError(f"缺少阶段一数据：{path}")
        frame = pd.read_csv(path, usecols=["label", *STAGE1_CHANNELS])
        segments = find_positive_segments(frame["label"].to_numpy())
        if len(segments) < 8:
            raise ValueError(f"{subject} 仅找到 {len(segments)} 个 label=1 段")
        eeg = frame.loc[:, STAGE1_CHANNELS].to_numpy(dtype=np.float64)
        for music_index, music_name in enumerate(STAGE1_MUSIC):
            game_bounds = segments[music_index * 2]
            music_bounds = segments[music_index * 2 + 1]
            game = select_window(eeg[slice(*game_bounds)], "late")
            music = select_window(eeg[slice(*music_bounds)], "late")
            before = compute_markers(game, "global")
            after = compute_markers(music, "global")
            rows.append(
                {
                    "subject": subject,
                    "music": music_name,
                    "delta_beta_alpha": after.beta_alpha - before.beta_alpha,
                    "delta_theta_alpha": after.theta_alpha - before.theta_alpha,
                    "delta_alpha_log": after.alpha_log - before.alpha_log,
                }
            )
    result = pd.DataFrame(rows)
    summary: dict[str, object] = {
        "definitions": {
            "windows": "last 30 s of each game and following music segment",
            "channels": list(STAGE1_CHANNELS),
            "subjects": list(STAGE1_SUBJECTS),
        },
        "overall": summarize_subset(result.assign(delta_stai=np.nan)),
        "by_music": {
            str(music): summarize_subset(subset.assign(delta_stai=np.nan))
            for music, subset in result.groupby("music")
        },
        "theta_alpha_down_count": int((result["delta_theta_alpha"] < 0).sum()),
        "theta_alpha_up_count": int((result["delta_theta_alpha"] > 0).sum()),
    }
    return result, summary


def main() -> None:
    """重算全部可用条件并保存机器可读结果。"""
    if not QC_PATH.exists():
        raise FileNotFoundError(f"缺少 QC 汇总：{QC_PATH}")
    qc = pd.read_csv(QC_PATH)
    qc_columns = [
        "condition",
        "practical_tier",
        "valid_data_rate",
        "mean_rms_uv",
        "bad_channel_count",
    ]

    rows: list[dict[str, float | str]] = []
    errors: list[dict[str, str]] = []
    score_paths = sorted(EXPERIMENT_DIR.glob("T*/a/soothing_score.json"))
    for score_path in score_paths:
        condition = score_path.parents[1].name
        if condition in EXCLUDED_CONDITIONS:
            continue
        try:
            rows.extend(extract_record_rows(score_path))
        except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError) as error:
            errors.append({"condition": condition, "error": str(error)})

    if not rows:
        raise RuntimeError("没有成功重算任何阶段二记录")
    result = pd.DataFrame(rows).merge(
        qc.loc[:, qc_columns],
        on="condition",
        how="left",
        validate="many_to_one",
    )

    summaries: dict[str, object] = {}
    for (aggregation, window), subset in result.groupby(["aggregation", "window"]):
        summaries[f"{aggregation}_{window}"] = summarize_subset(subset)

    primary = result[
        (result["aggregation"] == "global") & (result["window"] == "late")
    ]
    date_summaries = {
        str(date): summarize_subset(subset)
        for date, subset in primary.groupby("acquisition_date")
    }
    stage1_rows, stage1_summary = recompute_stage1()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_DIR / "stage2_recomputed_markers.csv", index=False)
    stage1_rows.to_csv(OUTPUT_DIR / "stage1_recomputed_markers.csv", index=False)
    output = {
        "definitions": {
            "baseline": "last 30 s of final tense label=1 segment",
            "music_windows": "first, middle, and last 30 s of final music label=1 segment",
            "bands_hz": FREQUENCY_BANDS,
            "alpha_log": "log10(mean Welch alpha-band power)",
            "statistical_unit": (
                "condition record; subject IDs are absent, so inferential results are exploratory"
            ),
        },
        "excluded_conditions": sorted(EXCLUDED_CONDITIONS),
        "successful_conditions": int(result["condition"].nunique()),
        "errors": errors,
        "summaries": summaries,
        "primary_by_acquisition_date": date_summaries,
        "stage1_recomputed": stage1_summary,
    }
    (OUTPUT_DIR / "stage2_recomputed_summary.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
