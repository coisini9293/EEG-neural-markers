"""按「自采1三份 + 自采2 E Top10/Bottom10」筛全部频带功率与双向比值。

思路（与听前→听后高低分组主图一致）：
  1. 自采1：只用 Useful Results 三份完整记录（12 个游戏→音乐配对）
  2. 自采2：全部有效条件按综合分 E 排序，重点看 Top10 / Bottom10
  3. 对 30 个特征（5 功率 + 5 log + 20 双向比值）统一算听前→听后 Δ
  4. 找出：Top10 有清晰趋势，且自采1同向；并标注与 Bottom10 是否分化

输出目录：results_ratio_trend_topbottom/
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
sys.path.insert(0, str(PROJECT_ROOT / "analysis"))

from band_ratio_features import (  # noqa: E402
    FEATURE_NAMES,
    FREQUENCY_BANDS,
    delta_features,
    features_from_powers,
    powers_from_welch,
)

FS: Final = 250
WINDOW_SAMPLES: Final = FS * 30
USEFUL_DIR: Final = PROJECT_ROOT / "data" / "stage1"
EXPERIMENT_DIR: Final = PROJECT_ROOT / "data" / "stage2"
OUT_DIR: Final = PROJECT_ROOT / "results" / "ratio_trend_topbottom"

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


def find_positive_segments(labels: np.ndarray) -> tuple[tuple[int, int], ...]:
    """label=1 半开区间。"""
    active = np.asarray(labels) == 1
    changes = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return tuple(zip(starts.tolist(), ends.tolist(), strict=True))


def select_late(data: np.ndarray) -> np.ndarray:
    """末 30 秒。"""
    if len(data) < WINDOW_SAMPLES:
        raise ValueError(f"不足 30 秒：{len(data) / FS:.1f}s")
    return np.asarray(data[-WINDOW_SAMPLES:], dtype=np.float64)


def window_features(data: np.ndarray, channels: tuple[str, ...] | None = None) -> dict[str, float]:
    """一段 EEG → 全特征。"""
    return features_from_powers(powers_from_welch(data, FS))


def summarize_deltas(values: np.ndarray) -> dict[str, float | int | str]:
    """方向摘要：个数、中位/均值、二项与 Wilcoxon。"""
    clean = np.asarray(values, dtype=np.float64)
    clean = clean[np.isfinite(clean)]
    n = int(clean.size)
    if n == 0:
        return {
            "n": 0,
            "n_up": 0,
            "n_down": 0,
            "preferred": "none",
            "preferred_prop": float("nan"),
            "median_delta": float("nan"),
            "mean_delta": float("nan"),
            "binomial_p": float("nan"),
            "wilcoxon_p": float("nan"),
            "mean_direction": "none",
        }
    n_up = int((clean > 0).sum())
    n_down = int((clean < 0).sum())
    if n_up > n_down:
        preferred, successes = "up", n_up
    elif n_down > n_up:
        preferred, successes = "down", n_down
    else:
        preferred, successes = "tie", n_up
    binomial_p = float(stats.binomtest(successes, n, 0.5, alternative="greater").pvalue)
    if n >= 2 and np.any(clean != 0):
        wilcoxon_p = float(stats.wilcoxon(clean, alternative="two-sided").pvalue)
    else:
        wilcoxon_p = float("nan")
    mean_delta = float(np.mean(clean))
    if mean_delta > 0:
        mean_direction = "up"
    elif mean_delta < 0:
        mean_direction = "down"
    else:
        mean_direction = "tie"
    return {
        "n": n,
        "n_up": n_up,
        "n_down": n_down,
        "preferred": preferred,
        "preferred_prop": successes / n if preferred != "tie" else 0.5,
        "median_delta": float(np.median(clean)),
        "mean_delta": mean_delta,
        "binomial_p": binomial_p,
        "wilcoxon_p": wilcoxon_p,
        "mean_direction": mean_direction,
    }


def load_self1_deltas() -> pd.DataFrame:
    """自采1：三份 × 四音乐，末窗音乐 − 末窗游戏。"""
    rows: list[dict[str, float | str]] = []
    for subject, path in STAGE1_FILES:
        frame = pd.read_csv(path, usecols=["label", *STAGE1_CHANNELS])
        segments = find_positive_segments(frame["label"].to_numpy())
        if len(segments) < 8:
            raise ValueError(f"{subject} 段数不足")
        eeg = frame.loc[:, STAGE1_CHANNELS].to_numpy(dtype=np.float64)
        for index, music in enumerate(STAGE1_MUSIC):
            before = window_features(select_late(eeg[slice(*segments[index * 2])]))
            after = window_features(select_late(eeg[slice(*segments[index * 2 + 1])]))
            deltas = delta_features(after, before)
            row: dict[str, float | str] = {
                "experiment": "self1",
                "unit_id": f"{subject}_{music}",
                "subject": subject,
                "music": music,
            }
            for name, value in deltas.items():
                row[f"delta_{name}"] = value
            rows.append(row)
    return pd.DataFrame(rows)


def load_self2_ranked() -> pd.DataFrame:
    """自采2：重算全特征 Δ，并按 E 分高低分组。"""
    score_rows: list[dict[str, float | str]] = []
    for path in sorted(EXPERIMENT_DIR.glob("T*/a/soothing_score.json")):
        condition = path.parents[1].name
        if condition in EXCLUDED:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        score = payload.get("total_score")
        if score is None or not np.isfinite(float(score)):
            continue
        csv_name = payload.get("csv")
        if not csv_name:
            continue
        csv_path = path.parent / str(csv_name)
        if not csv_path.exists():
            continue
        frame = pd.read_csv(csv_path, usecols=["label", *CHANNELS_16])
        segments = find_positive_segments(frame["label"].to_numpy())
        if len(segments) < 2:
            continue
        eeg = frame.loc[:, CHANNELS_16].to_numpy(dtype=np.float64)
        try:
            before = window_features(select_late(eeg[slice(*segments[-2])]))
            after = window_features(select_late(eeg[slice(*segments[-1])]))
        except ValueError:
            continue
        deltas = delta_features(after, before)
        row: dict[str, float | str] = {
            "experiment": "self2",
            "condition": condition,
            "unit_id": condition,
            "E": float(score),
        }
        for name, value in deltas.items():
            row[f"delta_{name}"] = value
            row[f"pre_{name}"] = before[name]
            row[f"post_{name}"] = after[name]
        score_rows.append(row)

    frame = pd.DataFrame(score_rows).sort_values("E", ascending=False).reset_index(drop=True)
    frame["rank"] = np.arange(1, len(frame) + 1)
    top = set(frame.head(10)["condition"])
    bottom = set(frame.tail(10)["condition"])
    frame["group"] = "mid"
    frame.loc[frame["condition"].isin(top), "group"] = "top10"
    frame.loc[frame["condition"].isin(bottom), "group"] = "bottom10"
    return frame


def feature_summaries(self1: pd.DataFrame, self2: pd.DataFrame) -> pd.DataFrame:
    """每个特征在自采1 / 全部 / Top10 / Bottom10 上的趋势。"""
    subsets = {
        "self1": self1,
        "self2_all": self2,
        "self2_top10": self2[self2["group"] == "top10"],
        "self2_bottom10": self2[self2["group"] == "bottom10"],
    }
    rows: list[dict[str, object]] = []
    for feature in FEATURE_NAMES:
        col = f"delta_{feature}"
        packed: dict[str, object] = {"feature": feature}
        for label, subset in subsets.items():
            summary = summarize_deltas(subset[col].to_numpy(dtype=np.float64))
            for key, value in summary.items():
                packed[f"{label}_{key}"] = value
        # Top10 相对 Bottom10：均值是否同号分化
        top_mean = float(packed["self2_top10_mean_delta"])  # type: ignore[arg-type]
        bot_mean = float(packed["self2_bottom10_mean_delta"])  # type: ignore[arg-type]
        packed["top_bottom_mean_opposite"] = bool(
            np.isfinite(top_mean)
            and np.isfinite(bot_mean)
            and top_mean != 0
            and bot_mean != 0
            and np.sign(top_mean) != np.sign(bot_mean)
        )
        packed["self1_top_same_mean_dir"] = bool(
            packed["self1_mean_direction"] in {"up", "down"}
            and packed["self1_mean_direction"] == packed["self2_top10_mean_direction"]
        )
        packed["self1_top_same_preferred"] = bool(
            packed["self1_preferred"] in {"up", "down"}
            and packed["self1_preferred"] == packed["self2_top10_preferred"]
        )
        # 趋势分：Top10 清晰 + 自采1同向
        top_clear = bool(
            packed["self2_top10_preferred"] in {"up", "down"}
            and (
                float(packed["self2_top10_preferred_prop"]) >= 0.7  # type: ignore[arg-type]
                or float(packed["self2_top10_binomial_p"]) < 0.05  # type: ignore[arg-type]
                or (
                    float(packed["self2_top10_wilcoxon_p"]) < 0.05  # type: ignore[arg-type]
                    and packed["self2_top10_mean_direction"]
                    == packed["self2_top10_preferred"]
                )
            )
        )
        packed["top10_clear_trend"] = top_clear
        packed["candidate_trend"] = bool(
            top_clear and packed["self1_top_same_mean_dir"]
        )
        packed["strong_candidate"] = bool(
            packed["candidate_trend"] and packed["top_bottom_mean_opposite"]
        )
        # 互逆对去重标签
        if "_over_" in feature:
            left, right = feature.split("_over_", 1)
            packed["inverse_of"] = f"{right}_over_{left}"
            packed["is_ratio"] = True
        else:
            packed["inverse_of"] = ""
            packed["is_ratio"] = feature.startswith("power_") or feature.startswith("log_")
        rows.append(packed)
    return pd.DataFrame(rows)


def dedupe_inverse_ratios(candidates: pd.DataFrame) -> pd.DataFrame:
    """互逆比值只保留一条（优先 Top10 偏好比例更高者）。"""
    keep: list[str] = []
    seen: set[str] = set()
    ordered = candidates.sort_values(
        by=[
            "strong_candidate",
            "candidate_trend",
            "self2_top10_preferred_prop",
            "self2_top10_binomial_p",
        ],
        ascending=[False, False, False, True],
    )
    for _, row in ordered.iterrows():
        name = str(row["feature"])
        if name in seen:
            continue
        inv = str(row.get("inverse_of") or "")
        keep.append(name)
        seen.add(name)
        if inv:
            seen.add(inv)
    return ordered[ordered["feature"].isin(keep)].copy()


def plot_top_candidates(self2: pd.DataFrame, features: list[str], path: Path) -> None:
    """对入选特征画全部/Top10/Bottom10 听前→听后均值。"""
    if not features:
        return
    plt.rcParams.update(
        {
            "font.sans-serif": ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.facecolor": "#F7F3EA",
            "axes.grid": True,
            "grid.alpha": 0.28,
        }
    )
    n = len(features)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.2 * rows), squeeze=False)
    colors = {"全部": "#4A4A4A", "Top10": "#2E7D4F", "Bottom10": "#B23A3A"}
    groups = {
        "全部": self2,
        "Top10": self2[self2["group"] == "top10"],
        "Bottom10": self2[self2["group"] == "bottom10"],
    }
    for index, feature in enumerate(features):
        ax = axes[index // cols][index % cols]
        for label, subset in groups.items():
            pre = subset[f"pre_{feature}"].mean()
            post = subset[f"post_{feature}"].mean()
            ax.plot(
                [0, 1],
                [pre, post],
                marker="o",
                linewidth=2,
                color=colors[label],
                label=f"{label}(n={len(subset)})",
            )
        ax.set_xticks([0, 1], ["pre", "post"])
        ax.set_title(feature, fontsize=9)
        if index == 0:
            ax.legend(fontsize=7)
    for index in range(n, rows * cols):
        axes[index // cols][index % cols].axis("off")
    fig.suptitle("Self2 pre->post means for trend candidates", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_report(
    summary: pd.DataFrame,
    self1: pd.DataFrame,
    self2: pd.DataFrame,
    path: Path,
) -> None:
    """中文结论。"""
    candidates = summary[summary["candidate_trend"]].copy()
    strong = summary[summary["strong_candidate"]].copy()
    deduped = dedupe_inverse_ratios(candidates)

    lines = [
        "# 全比值趋势筛查（自采1三份 + 自采2 Top10/Bottom10）",
        "",
        "## 方法",
        "",
        f"- 频带：`{FREQUENCY_BANDS}`",
        f"- 特征数：{len(FEATURE_NAMES)}（含功率、log、双向比值）",
        f"- 自采1：Useful Results 三份，n={len(self1)}",
        f"- 自采2：有效且可重算条件 n={len(self2)}；Top10 E="
        f"{self2[self2.group=='top10']['E'].min():.2f}–"
        f"{self2[self2.group=='top10']['E'].max():.2f}；"
        f"Bottom10 E={self2[self2.group=='bottom10']['E'].min():.2f}–"
        f"{self2[self2.group=='bottom10']['E'].max():.2f}",
        "- **有趋势候选**：Top10 清晰（偏好≥70% 或 p<0.05）且自采1均值方向与 Top10 相同",
        "- **强候选**：上述成立，且 Top10 与 Bottom10 的均值 Δ 方向相反（高低分化）",
        "- 互逆比值（如 α/β 与 β/α）报告时去重，只保留一条",
        "",
        "## 结论先行",
        "",
    ]
    if deduped.empty:
        lines.append("在本口径下，**没有**同时满足「Top10清晰 + 自采1同向」的特征。")
    else:
        lines.append(
            f"去重后共 **{len(deduped)}** 个有趋势候选"
            f"（其中强候选 {int(strong['feature'].isin(deduped['feature']).sum())} 个）。"
        )
        ratio_strong = deduped[
            deduped["feature"].astype(str).str.contains("_over_")
            & deduped["feature"].isin(strong["feature"])
        ]
        ratio_cand = deduped[deduped["feature"].astype(str).str.contains("_over_")]
        lines.extend(
            [
                "",
                "### 优先看比值（更抗整体幅度漂移）",
                "",
            ]
        )
        if ratio_strong.empty:
            lines.append("无「高低分化」的强比值候选。")
        else:
            lines.append("**强比值（Top10清晰 + 自采1同向 + 高低均值相反）**：")
            for _, row in ratio_strong.iterrows():
                lines.append(
                    f"- `{row['feature']}` → Top10 **{row['self2_top10_mean_direction']}** "
                    f"（{row['self2_top10_preferred_prop']:.0%}，p={row['self2_top10_binomial_p']:.3g}）"
                )
        lines.append("")
        lines.append("**其他同向比值候选（高低未分化）**：")
        other = ratio_cand[~ratio_cand["feature"].isin(ratio_strong["feature"])]
        if other.empty:
            lines.append("无。")
        else:
            for _, row in other.iterrows():
                lines.append(
                    f"- `{row['feature']}` → {row['self2_top10_mean_direction']} "
                    f"（Top10 {row['self2_top10_preferred_prop']:.0%}）"
                )
        lines.extend(
            [
                "",
                "### 完整候选表（含功率/log，去重）",
                "",
                "| 特征 | Top10方向 | Top10比例 | Top10 p | 自采1方向 | 高低均值相反 |",
                "|---|---|---:|---:|---|---|",
            ]
        )
        for _, row in deduped.iterrows():
            lines.append(
                f"| `{row['feature']}` | {row['self2_top10_mean_direction']} | "
                f"{row['self2_top10_preferred_prop']:.2f} | "
                f"{row['self2_top10_binomial_p']:.3g} | "
                f"{row['self1_mean_direction']} | "
                f"{'是' if row['top_bottom_mean_opposite'] else '否'} |"
            )

    lines.extend(["", "## 全部候选明细（含互逆，未去重）", ""])
    if candidates.empty:
        lines.append("无。")
    else:
        show = candidates.sort_values(
            ["strong_candidate", "self2_top10_preferred_prop"],
            ascending=[False, False],
        )
        for _, row in show.iterrows():
            tag = "强" if row["strong_candidate"] else "候选"
            lines.append(
                f"- [{tag}] `{row['feature']}`：Top10 {row['self2_top10_preferred']} "
                f"{row['self2_top10_n_up']}↑/{row['self2_top10_n_down']}↓ "
                f"(prop={row['self2_top10_preferred_prop']:.2f}, "
                f"p={row['self2_top10_binomial_p']:.3g})；"
                f"自采1均值{row['self1_mean_direction']}；"
                f"Bottom10均值{row['self2_bottom10_mean_direction']}"
            )

    # Top10 单独清晰但自采1不同向 —— 供对照
    top_only = summary[
        summary["top10_clear_trend"] & ~summary["candidate_trend"]
    ].sort_values("self2_top10_preferred_prop", ascending=False)
    lines.extend(["", "## 仅 Top10 清晰、但自采1不同向（不纳入主候选）", ""])
    if top_only.empty:
        lines.append("无。")
    else:
        for _, row in top_only.head(15).iterrows():
            lines.append(
                f"- `{row['feature']}` Top10 {row['self2_top10_preferred']} "
                f"prop={row['self2_top10_preferred_prop']:.2f}；"
                f"自采1={row['self1_mean_direction']}"
            )

    lines.extend(
        [
            "",
            "## 说明",
            "",
            "1. 这是探索性筛查，n(Top10)=10、n(自采1)=12，显著不等于已验证标志。",
            "2. 主结论优先看「强候选」：高低安抚分组均值方向分化，且自采1同向。",
            "3. `A_over_B` 与 `B_over_A` 是同一比值的正反写法，证据只计一次。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """运行全比值趋势筛查。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("加载自采1 ...")
    self1 = load_self1_deltas()
    print(f"  n={len(self1)}")
    print("加载自采2并重算全特征 ...")
    self2 = load_self2_ranked()
    print(f"  n={len(self2)}")
    print("Top10:", ", ".join(self2[self2.group == "top10"]["condition"].tolist()))
    print("Bottom10:", ", ".join(self2[self2.group == "bottom10"]["condition"].tolist()))

    summary = feature_summaries(self1, self2)
    candidates = summary[summary["candidate_trend"]]
    strong = summary[summary["strong_candidate"]]
    deduped = dedupe_inverse_ratios(candidates)

    self1.to_csv(OUT_DIR / "self1_all_feature_deltas.csv", index=False)
    self2.to_csv(OUT_DIR / "self2_all_feature_ranked.csv", index=False)
    summary.to_csv(OUT_DIR / "feature_trend_summary.csv", index=False)
    deduped.to_csv(OUT_DIR / "trend_candidates_deduped.csv", index=False)

    plot_features = deduped["feature"].tolist()[:9]
    plot_top_candidates(self2, plot_features, OUT_DIR / "trend_candidates_pre_post.png")

    report = OUT_DIR / "ratio_trend_topbottom_report.md"
    write_report(summary, self1, self2, report)
    docs = PROJECT_ROOT / "docs" / "数据分析报告" / "神经指标筛查" / "全比值趋势筛查_Top10Bottom10.md"
    docs.write_text(report.read_text(encoding="utf-8"), encoding="utf-8")

    print("\n有趋势候选(去重):", deduped["feature"].tolist())
    print("强候选:", strong["feature"].tolist())
    print("报告:", report)


if __name__ == "__main__":
    main()
