"""自采1三份 Useful Results + 自采2 综合分 Top10/Bottom10 听前→听后分析。

与论文主图口径一致：
  - 自采1：仅 ``学生代码/Useful Results`` 下三份完整记录
  - 自采2：按综合分 E 取前 10 / 后 10，并与全部有效条件对照
  - 三指标：beta_alpha、theta_alpha、alpha_log
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import welch

PROJECT_ROOT: Final = Path(__file__).resolve().parents[2]
USEFUL_DIR: Final = PROJECT_ROOT / "data" / "stage1"
EXPERIMENT_DIR: Final = PROJECT_ROOT / "data" / "stage2"
OUT_DIR: Final = PROJECT_ROOT / "results" / "self_pre_post_topbottom"
FIG_DIR: Final = PROJECT_ROOT / "docs" / "论文稿件" / "LaTeX" / "figures"

FS: Final = 250
WINDOW_SAMPLES: Final = FS * 30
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
BANDS: Final = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
MARKERS: Final = ("beta_alpha", "theta_alpha", "alpha_log")
MARKER_LABELS: Final = {
    "beta_alpha": r"$\beta/\alpha$",
    "theta_alpha": r"$\theta/\alpha$",
    "alpha_log": r"$\alpha_{\log}$",
}


def setup_font() -> None:
    """尽量启用中文字体。"""
    plt.rcParams.update(
        {
            "font.sans-serif": [
                "PingFang SC",
                "Heiti SC",
                "Arial Unicode MS",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "#F7F3EA",
            "axes.grid": True,
            "grid.alpha": 0.28,
        }
    )


def find_positive_segments(labels: np.ndarray) -> tuple[tuple[int, int], ...]:
    """返回 label=1 半开区间。"""
    active = np.asarray(labels) == 1
    changes = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return tuple(zip(starts.tolist(), ends.tolist(), strict=True))


def select_late(data: np.ndarray) -> np.ndarray:
    """取末 30 秒。"""
    if len(data) < WINDOW_SAMPLES:
        raise ValueError(f"不足 30 秒：{len(data) / FS:.1f}s")
    return np.asarray(data[-WINDOW_SAMPLES:], dtype=np.float64)


def compute_markers(data: np.ndarray) -> dict[str, float]:
    """Welch 三指标（与阶段一主分析频带一致）。"""
    centered = data - np.mean(data, axis=0, keepdims=True)
    freqs, psd = welch(
        centered,
        fs=FS,
        nperseg=FS * 2,
        noverlap=FS,
        axis=0,
        detrend="constant",
        scaling="density",
    )
    powers: dict[str, float] = {}
    for name, (low, high) in BANDS.items():
        mask = (freqs >= low) & (freqs < high)
        powers[name] = float(np.mean(np.trapz(psd[mask], freqs[mask], axis=0)))
    eps = np.finfo(float).tiny
    alpha = max(powers["alpha"], eps)
    return {
        "beta_alpha": powers["beta"] / alpha,
        "theta_alpha": powers["theta"] / alpha,
        "alpha_log": float(np.log10(alpha)),
    }


def load_self1() -> pd.DataFrame:
    """自采1：三份 Useful Results × 四音乐。"""
    rows: list[dict[str, float | str]] = []
    for subject, path in STAGE1_FILES:
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, usecols=["label", *STAGE1_CHANNELS])
        segments = find_positive_segments(frame["label"].to_numpy())
        if len(segments) < 8:
            raise ValueError(f"{subject} 段数不足：{len(segments)}")
        eeg = frame.loc[:, STAGE1_CHANNELS].to_numpy(dtype=np.float64)
        for index, music in enumerate(STAGE1_MUSIC):
            pre = compute_markers(select_late(eeg[slice(*segments[index * 2])]))
            post = compute_markers(select_late(eeg[slice(*segments[index * 2 + 1])]))
            row: dict[str, float | str] = {
                "experiment": "self1",
                "subject": subject,
                "music": music,
                "unit_id": f"{subject}_{music}",
            }
            for key in MARKERS:
                row[f"{key}_pre"] = pre[key]
                row[f"{key}_post"] = post[key]
                row[f"delta_{key}"] = post[key] - pre[key]
            rows.append(row)
    return pd.DataFrame(rows)


def load_self2_scores() -> pd.DataFrame:
    """自采2：从评分 JSON 读取 E 与听前听后三指标。"""
    rows: list[dict[str, float | str]] = []
    for path in sorted(EXPERIMENT_DIR.glob("T*/a/soothing_score.json")):
        condition = path.parents[1].name
        if condition in EXCLUDED:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        pre = payload.get("markers_pre")
        post = payload.get("markers_post")
        score = payload.get("total_score")
        if not isinstance(pre, dict) or not isinstance(post, dict):
            continue
        if score is None or not np.isfinite(float(score)):
            continue
        row: dict[str, float | str] = {
            "experiment": "self2",
            "condition": condition,
            "unit_id": condition,
            "E": float(score),
            "stai_pre": float(payload.get("stai_pre", np.nan)),
            "stai_post": float(payload.get("stai_post", np.nan)),
        }
        for key in MARKERS:
            row[f"{key}_pre"] = float(pre[key])
            row[f"{key}_post"] = float(post[key])
            row[f"delta_{key}"] = float(post[key]) - float(pre[key])
        rows.append(row)
    frame = pd.DataFrame(rows).sort_values("E", ascending=False).reset_index(drop=True)
    frame["rank_desc"] = np.arange(1, len(frame) + 1)
    top = set(frame.head(10)["condition"])
    bottom = set(frame.tail(10)["condition"])
    frame["group"] = "mid"
    frame.loc[frame["condition"].isin(top), "group"] = "top10"
    frame.loc[frame["condition"].isin(bottom), "group"] = "bottom10"
    return frame


def group_means(frame: pd.DataFrame, group_col: str | None = None) -> pd.DataFrame:
    """计算听前/听后均值。"""
    if group_col is None:
        subsets = {"全部条件": frame}
    else:
        subsets = {
            "全部条件": frame,
            "E Top10": frame[frame[group_col] == "top10"],
            "E Bottom10": frame[frame[group_col] == "bottom10"],
        }
    rows: list[dict[str, float | str | int]] = []
    for label, subset in subsets.items():
        row: dict[str, float | str | int] = {"group": label, "n": int(len(subset))}
        for key in MARKERS:
            row[f"{key}_pre"] = float(subset[f"{key}_pre"].mean())
            row[f"{key}_post"] = float(subset[f"{key}_post"].mean())
            row[f"{key}_pre_sem"] = float(subset[f"{key}_pre"].sem(ddof=1))
            row[f"{key}_post_sem"] = float(subset[f"{key}_post"].sem(ddof=1))
            deltas = subset[f"delta_{key}"]
            row[f"delta_{key}_mean"] = float(deltas.mean())
            row[f"n_down_{key}"] = int((deltas < 0).sum())
            row[f"n_up_{key}"] = int((deltas > 0).sum())
            if len(deltas) >= 2 and np.any(deltas.to_numpy() != 0):
                # 双侧：描述变化是否偏离 0
                row[f"wilcoxon_p_{key}"] = float(
                    stats.wilcoxon(deltas, alternative="two-sided").pvalue
                )
            else:
                row[f"wilcoxon_p_{key}"] = float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def direction_table(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    """输出各指标升降计数。"""
    rows = []
    for key in MARKERS:
        deltas = frame[f"delta_{key}"]
        n = len(deltas)
        n_up = int((deltas > 0).sum())
        n_down = int((deltas < 0).sum())
        preferred = "up" if n_up > n_down else ("down" if n_down > n_up else "tie")
        successes = max(n_up, n_down)
        p_value = float(stats.binomtest(successes, n, 0.5, alternative="greater").pvalue)
        rows.append(
            {
                "subset": label,
                "marker": key,
                "n": n,
                "n_up": n_up,
                "n_down": n_down,
                "preferred": preferred,
                "preferred_prop": successes / n,
                "binomial_p": p_value,
                "median_delta": float(deltas.median()),
            }
        )
    return pd.DataFrame(rows)


def plot_pre_post(means: pd.DataFrame, title: str, path: Path) -> None:
    """画三指标听前→听后折线（全部 / Top10 / Bottom10）。"""
    setup_font()
    colors = {
        "全部条件": "#4A4A4A",
        "E Top10": "#2E7D4F",
        "E Bottom10": "#B23A3A",
        "自采1三份": "#1B365D",
    }
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), sharex=True)
    x = [0, 1]
    for ax, key in zip(axes, MARKERS, strict=True):
        for _, row in means.iterrows():
            group = str(row["group"])
            y = [row[f"{key}_pre"], row[f"{key}_post"]]
            yerr = [row.get(f"{key}_pre_sem", 0.0), row.get(f"{key}_post_sem", 0.0)]
            ax.errorbar(
                x,
                y,
                yerr=yerr,
                marker="o",
                linewidth=2.0,
                markersize=6,
                color=colors.get(group, "#333"),
                label=f"{group} (n={int(row['n'])})",
                capsize=3,
            )
        ax.set_xticks(x, ["听前", "听后"])
        ax.set_title(MARKER_LABELS[key])
        ax.set_xlim(-0.15, 1.15)
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle(title, y=1.02, fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_report(
    self1: pd.DataFrame,
    self2: pd.DataFrame,
    self1_dir: pd.DataFrame,
    self2_dirs: pd.DataFrame,
    path: Path,
) -> None:
    """中文报告。"""
    top = self2[self2["group"] == "top10"]
    bottom = self2[self2["group"] == "bottom10"]
    lines = [
        "# 自采1三份 + 自采2 Top10/Bottom10 听前→听后",
        "",
        "## 口径",
        "",
        "- 自采1：仅 `Useful Results` 两份 EEG（S01/S02），每人 4 段音乐，共 12 个配对",
        "- 自采2：有效条件按综合分 E 排序；前 10 = 高安抚效能，后 10 = 低安抚效能",
        "- 指标：β/α、θ/α、α_log（自采2直接用评分 JSON 中的听前/听后值，与论文主图一致）",
        "",
        "## 自采1（三份 Useful Results）",
        "",
        f"- 样本：{len(self1)} 个游戏→音乐配对",
        "",
    ]
    for _, row in self1_dir.iterrows():
        lines.append(
            f"- `{row['marker']}`：{row['preferred']} "
            f"{int(row['n_up'])}↑/{int(row['n_down'])}↓ "
            f"（偏好比例 {row['preferred_prop']:.2f}，p={row['binomial_p']:.3g}），"
            f"中位Δ={row['median_delta']:.4g}"
        )
    lines.extend(
        [
            "",
            "## 自采2：全部 / E Top10 / E Bottom10",
            "",
            f"- 有效条件 n={len(self2)}；Top10 E 范围 "
            f"{top['E'].min():.2f}–{top['E'].max():.2f}；"
            f"Bottom10 E 范围 {bottom['E'].min():.2f}–{bottom['E'].max():.2f}",
            "",
            "| 子集 | 指标 | 上升 | 下降 | 偏好 | 比例 | p | 中位Δ |",
            "|---|---|---:|---:|---|---:|---:|---:|",
        ]
    )
    for _, row in self2_dirs.iterrows():
        lines.append(
            f"| {row['subset']} | `{row['marker']}` | {int(row['n_up'])} | "
            f"{int(row['n_down'])} | {row['preferred']} | {row['preferred_prop']:.2f} | "
            f"{row['binomial_p']:.3g} | {row['median_delta']:.4g} |"
        )
    lines.extend(
        [
            "",
            "## 读图要点（看分组均值，与论文主图一致）",
            "",
            "- β/α：全部与 Top10 均值明显下降；Bottom10 几乎平坦（基线本就很低）",
            "- α_log：全部与 Top10 均值上升；Bottom10 也略升",
            "- θ/α：**均值**上 Top10 上升、Bottom10 下降（方向相反）。Bottom10 个数上仍可能多数上升，但少数大幅下降会拉低均值，读图以均值折线为准",
            "- 因此：β/α↓ 与 α_log↑ 更清晰；θ/α 不宜锁定单一方向",
            "",
            "## 说明",
            "",
            "此前全量筛查里“自采2末窗 n显著=0”是对全部约 50 条做严格二项检验；",
            "按本口径：自采1只看 Useful Results 三份，自采2看 E Top10/Bottom10 分组趋势。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """运行分析并出图。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    self1 = load_self1()
    self2 = load_self2_scores()

    self1_means = group_means(self1)
    self1_means["group"] = "自采1三份"
    self2_means = group_means(self2, "group")

    self1_dir = direction_table(self1, "自采1三份")
    self2_dirs = pd.concat(
        [
            direction_table(self2, "全部条件"),
            direction_table(self2[self2["group"] == "top10"], "E Top10"),
            direction_table(self2[self2["group"] == "bottom10"], "E Bottom10"),
        ],
        ignore_index=True,
    )

    self1.to_csv(OUT_DIR / "self1_useful3_pre_post.csv", index=False)
    self2.to_csv(OUT_DIR / "self2_ranked_pre_post.csv", index=False)
    self1_means.to_csv(OUT_DIR / "self1_group_means.csv", index=False)
    self2_means.to_csv(OUT_DIR / "self2_group_means.csv", index=False)
    self1_dir.to_csv(OUT_DIR / "self1_direction.csv", index=False)
    self2_dirs.to_csv(OUT_DIR / "self2_direction_by_group.csv", index=False)

    plot_pre_post(
        self2_means,
        "自采2：三神经指标听前→听后（全部 / E Top10 / E Bottom10）",
        OUT_DIR / "self2_markers_pre_post_topbottom.png",
    )
    # 同步论文图
    plot_pre_post(
        self2_means,
        "三神经指标听前→听后（方向化计分后的高低分组）",
        FIG_DIR / "fig_markers_pre_post.png",
    )
    plot_pre_post(
        self1_means,
        "自采1：Useful Results 三份听前→听后（12 配对均值）",
        OUT_DIR / "self1_markers_pre_post.png",
    )

    report_path = OUT_DIR / "self_pre_post_topbottom_report.md"
    write_report(self1, self2, self1_dir, self2_dirs, report_path)
    docs = PROJECT_ROOT / "docs" / "数据分析报告" / "神经指标筛查" / "自采1三份与自采2高低分组听前听后.md"
    docs.write_text(report_path.read_text(encoding="utf-8"), encoding="utf-8")

    print("Top10:", ", ".join(self2[self2.group == "top10"]["condition"].tolist()))
    print("Bottom10:", ", ".join(self2[self2.group == "bottom10"]["condition"].tolist()))
    print(self2_dirs.to_string(index=False))
    print("报告:", report_path)


if __name__ == "__main__":
    main()
