"""九类 FACED 情绪下的神经标志差异分析（主分析入口）。

研究目标：
  比较九种真实情绪标签诱发条件下，β/α、θ/α、α_log 是否存在可重复差异，
  并检验这些指标与主观唤醒度/效价的被试内相关。

边界：
  FACED 是情绪视频数据集，不是音乐干预实验。
  本分析不证明音乐安抚效应，只验证情绪相关神经指标的敏感性。
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

_PKG = Path(__file__).resolve().parent
_FACED = _PKG.parent
if str(_FACED) not in sys.path:
    sys.path.insert(0, str(_FACED))

from neuro_markers.data import (  # noqa: E402
    DEFAULT_N_CHANNELS,
    EMOTION_CN,
    EMOTION_ORDER,
    build_emotion_tables,
)
from neuro_markers.stats import (  # noqa: E402
    apply_gg_correction,
    greenhouse_geisser_epsilon,
    holm_adjust,
    mauchly_sphericity,
    repeated_measures_anova,
)

MARKER_META = [
    ("beta_alpha", "β/α", "唤醒相关代理：通常随紧张/警觉升高"),
    ("theta_alpha", "θ/α", "探索性指标：方向需结合数据解释"),
    ("alpha_log", "α_log", "放松相关代理：通常随皮层抑制增强升高"),
]


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="九类情绪神经标志差异分析")
    parser.add_argument("--feature", choices=["de", "psd"], default="de")
    parser.add_argument("--n-channels", type=int, default=DEFAULT_N_CHANNELS)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=_FACED / "results_neuro_markers",
    )
    return parser.parse_args()


def summarize_within_r(
    values: np.ndarray,
    expect_negative: bool | None = None,
) -> dict[str, float | bool | int]:
    """汇总被试内相关。"""
    vals = values[np.isfinite(values)]
    z = np.arctanh(np.clip(vals, -0.999999, 0.999999))
    t_stat, p_two = stats.ttest_1samp(z, 0.0)
    mean_r = float(np.tanh(z.mean()))
    if expect_negative is True:
        direction_ok = mean_r < 0
        p_one = float(p_two / 2) if t_stat < 0 else float(1.0 - p_two / 2)
    elif expect_negative is False:
        direction_ok = mean_r > 0
        p_one = float(p_two / 2) if t_stat > 0 else float(1.0 - p_two / 2)
    else:
        direction_ok = True
        p_one = float(p_two)
    return {
        "mean_r": mean_r,
        "se_r": float(np.std(vals, ddof=1) / np.sqrt(len(vals))),
        "p_two_tailed": float(p_two),
        "p_one_tailed": p_one,
        "direction_ok": direction_ok,
        "n": int(len(vals)),
    }


def analyze_emotion_marker(
    data: np.ndarray,
    marker_name: str,
    emotion_names: list[str],
) -> dict:
    """对单个指标做九情绪 RM-ANOVA、球形性、GG 与事后检验。"""
    anova = repeated_measures_anova(data)
    epsilon = greenhouse_geisser_epsilon(data)
    gg = apply_gg_correction(anova, epsilon)
    mauchly = mauchly_sphericity(data)

    pairs = list(itertools.combinations(range(data.shape[1]), 2))
    posthoc: list[dict] = []
    for i, j in pairs:
        t_stat, p_raw = stats.ttest_rel(data[:, i], data[:, j])
        diff = data[:, i] - data[:, j]
        posthoc.append(
            {
                "a": emotion_names[i],
                "b": emotion_names[j],
                "a_cn": EMOTION_CN[emotion_names[i]],
                "b_cn": EMOTION_CN[emotion_names[j]],
                "mean_difference": float(diff.mean()),
                "t": float(t_stat),
                "p_raw": float(p_raw),
                "cohens_d": float(diff.mean() / (diff.std(ddof=1) + 1e-12)),
            }
        )
    adjusted = holm_adjust([row["p_raw"] for row in posthoc])
    for row, p_holm in zip(posthoc, adjusted):
        row["p_holm"] = float(p_holm)
        row["significant_holm_05"] = bool(p_holm < 0.05)

    means = {
        name: {
            "mean": float(data[:, i].mean()),
            "se": float(data[:, i].std(ddof=1) / np.sqrt(data.shape[0])),
        }
        for i, name in enumerate(emotion_names)
    }
    return {
        "marker": marker_name,
        "emotion_means": means,
        "rm_anova": anova,
        "mauchly": mauchly,
        "gg_corrected": gg,
        "posthoc_holm": posthoc,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    """写出字典行 CSV。"""
    if not rows:
        raise ValueError(f"没有可写入的数据: {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _style() -> None:
    """统一中文字体。"""
    plt.rcParams.update(
        {
            "font.sans-serif": [
                "PingFang SC",
                "Heiti SC",
                "Arial Unicode MS",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "figure.dpi": 140,
            "savefig.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_emotion_bars(
    markers: np.ndarray,
    emotion_names: list[str],
    path: Path,
) -> None:
    """九情绪 × 三指标均值±SE 柱状图。"""
    _style()
    labels = [EMOTION_CN[name] for name in emotion_names]
    x = np.arange(len(emotion_names))
    colors = [
        "#C45C26",
        "#D97757",
        "#B85C38",
        "#A67C52",
        "#8A8A8A",
        "#5B8C6A",
        "#3D7A6A",
        "#2F6B6B",
        "#3A6B8C",
    ]
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    fig.suptitle(
        f"九类情绪下三项神经标志（均值±SE，n={markers.shape[0]}）",
        fontsize=14,
        y=0.98,
    )
    for ax, (marker_idx, (key, title, hint)) in zip(axes, enumerate(MARKER_META)):
        values = markers[:, :, marker_idx]
        means = values.mean(axis=0)
        ses = values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
        ax.bar(x, means, yerr=ses, color=colors, edgecolor="#333333", linewidth=0.4, capsize=3)
        ax.set_ylabel(title)
        ax.set_title(f"{title}（{hint}）", fontsize=11, loc="left", pad=6)
        ax.axhline(means.mean(), color="#999999", linestyle="--", linewidth=0.8, alpha=0.8)
        for i, mean in enumerate(means):
            ax.text(i, mean + ses[i], f"{mean:.2f}", ha="center", va="bottom", fontsize=7)
    axes[-1].set_xticks(x, labels)
    axes[-1].set_xlabel("情绪类别（FACED 真实标签）")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def plot_emotion_trend(markers: np.ndarray, emotion_names: list[str], path: Path) -> None:
    """三指标相对走势折线图。"""
    _style()
    labels = [EMOTION_CN[name] for name in emotion_names]
    x = np.arange(len(emotion_names))
    styles = [
        (0, "β/α", "#C45C26", "o"),
        (1, "θ/α", "#3D7A6A", "s"),
        (2, "α_log", "#3A6B8C", "^"),
    ]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for marker_idx, name, color, marker in styles:
        values = markers[:, :, marker_idx]
        means = values.mean(axis=0)
        z = (means - means.mean()) / (means.std() + 1e-12)
        ses = values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
        z_se = ses / (means.std() + 1e-12)
        ax.errorbar(
            x,
            z,
            yerr=z_se,
            label=name,
            color=color,
            marker=marker,
            linewidth=2,
            capsize=3,
        )
    ax.axhline(0, color="#999999", linestyle="--", linewidth=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("相对九类均值的标准化变化（z）")
    ax.set_xlabel("情绪类别")
    ax.set_title("三项神经标志随九类情绪的相对变化")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def build_report(
    config: dict,
    analyses: list[dict],
    within: dict[str, dict],
) -> str:
    """生成人可读报告。"""
    lines = [
        "# FACED 九类情绪神经标志差异分析",
        "",
        "## 研究目标与边界",
        "",
        "本分析比较九种 FACED 真实情绪标签诱发条件下，β/α、θ/α、α_log 的差异，",
        "并检验它们与主观唤醒度、效价的被试内相关。",
        "FACED 是情绪视频数据集，不是音乐干预实验；结果不能直接证明音乐安抚效应。",
        "",
        "## 方法要点",
        "",
        f"- 特征：{config['feature'].upper()}（DE 还原频带方差代理）",
        f"- 被试数：{config['n_subjects']}",
        f"- 通道：前 {config['n_channels']} 个头皮通道（排除 A1/A2）",
        "- 聚合：先对通道与 30 秒取均值，再计算视频级比值；再按情绪视频平均",
        "- 统计单位：被试；九情绪重复测量 ANOVA + Mauchly + GG + Holm 事后比较",
        "",
        "## 九情绪总体差异",
        "",
    ]
    for analysis in analyses:
        gg = analysis["gg_corrected"]
        mauchly = analysis["mauchly"]
        means = ", ".join(
            f"{EMOTION_CN[name]}={value['mean']:.4f}"
            for name, value in analysis["emotion_means"].items()
        )
        lines.append(
            f"- {analysis['marker']}: F={gg['F']:.3f}, p_gg={gg['p_gg']:.4g}, "
            f"η²p={gg['partial_eta_squared']:.4f}; "
            f"Mauchly W={mauchly['W']:.3f}, p={mauchly['p']:.4g}; {means}"
        )

    lines += ["", "## Holm 校正后显著的情绪对", ""]
    any_sig = False
    for analysis in analyses:
        significant = [
            row for row in analysis["posthoc_holm"] if row["significant_holm_05"]
        ]
        if not significant:
            continue
        any_sig = True
        lines.append(f"### {analysis['marker']}")
        for row in significant:
            lines.append(
                f"- {row['a_cn']} − {row['b_cn']}: Δ={row['mean_difference']:.4f}, "
                f"d={row['cohens_d']:.3f}, p_holm={row['p_holm']:.4g}"
            )
        lines.append("")
    if not any_sig:
        lines.append("- 没有任何情绪对在 Holm 校正后显著。")
        lines.append("")

    lines += ["## 被试内相关（28 视频）", ""]
    for key, result in within.items():
        lines.append(
            f"- {key}: mean_r={result['mean_r']:.3f}, "
            f"p1={result['p_one_tailed']:.4g}, direction_ok={result['direction_ok']}"
        )

    lines += [
        "",
        "## 解释注意事项",
        "",
        "- 九类情绪差异显著，只说明这些指标对具体情绪类别有一定敏感性。",
        "- 效应量若较小，说明差异存在但强度有限，不能用于个体精确判断。",
        "- 主观唤醒相关若显著但 |r| 很小，只能说明方向一致的弱趋势。",
        "- 本结果用于后续音乐实验的候选指标筛选，不等于音乐安抚已被验证。",
        "",
        f"结果目录：{config['output_dir']}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """运行九情绪主分析。"""
    args = parse_args()
    if args.feature == "psd":
        print(
            "警告：PSD 为相对能量代理，α_log 不能解释为绝对 α 功率；"
            "主分析请优先使用 --feature de。"
        )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_root / f"emotion9_{args.feature}_{stamp}"
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=False)

    print(f"加载 FACED {args.feature.upper()} 并按九类情绪汇总…")
    tables = build_emotion_tables(
        max_subjects=args.max_subjects,
        feature=args.feature,
        n_channels=args.n_channels,
    )
    markers = np.asarray(tables["markers_by_emotion"])
    emotion_names = list(tables["emotion_names"])
    marker_names = list(tables["marker_names"])
    n_subjects = int(markers.shape[0])
    print(f"被试数={n_subjects} 情绪={emotion_names} 通道={args.n_channels}")

    long_rows: list[dict] = []
    for subject_idx, subject_id in enumerate(tables["subject_ids"]):
        for emotion_idx, emotion in enumerate(emotion_names):
            long_rows.append(
                {
                    "subject_id": int(subject_id),
                    "emotion": emotion,
                    "emotion_cn": EMOTION_CN[emotion],
                    "beta_alpha": float(markers[subject_idx, emotion_idx, 0]),
                    "theta_alpha": float(markers[subject_idx, emotion_idx, 1]),
                    "alpha_log": float(markers[subject_idx, emotion_idx, 2]),
                }
            )
    write_csv(output_dir / "emotion_markers_long.csv", long_rows)

    summary_rows: list[dict] = []
    for emotion_idx, emotion in enumerate(emotion_names):
        row: dict = {"emotion": emotion, "emotion_cn": EMOTION_CN[emotion]}
        for marker_idx, marker_name in enumerate(marker_names):
            values = markers[:, emotion_idx, marker_idx]
            row[f"{marker_name}_mean"] = float(values.mean())
            row[f"{marker_name}_se"] = float(
                values.std(ddof=1) / np.sqrt(len(values))
            )
        summary_rows.append(row)
    write_csv(output_dir / "emotion_markers_summary.csv", summary_rows)

    analyses = [
        analyze_emotion_marker(markers[:, :, marker_idx], marker_name, emotion_names)
        for marker_idx, marker_name in enumerate(marker_names)
    ]

    within = {
        "beta_alpha_arousal": summarize_within_r(
            np.asarray(tables["within_r_beta_alpha_arousal"]),
            expect_negative=False,
        ),
        "theta_alpha_arousal": summarize_within_r(
            np.asarray(tables["within_r_theta_alpha_arousal"]),
            expect_negative=None,
        ),
        "alpha_log_arousal": summarize_within_r(
            np.asarray(tables["within_r_alpha_log_arousal"]),
            expect_negative=True,
        ),
        "beta_alpha_valence": summarize_within_r(
            np.asarray(tables["within_r_beta_alpha_valence"]),
            expect_negative=None,
        ),
        "theta_alpha_valence": summarize_within_r(
            np.asarray(tables["within_r_theta_alpha_valence"]),
            expect_negative=None,
        ),
        "alpha_log_valence": summarize_within_r(
            np.asarray(tables["within_r_alpha_log_valence"]),
            expect_negative=None,
        ),
    }

    plot_emotion_bars(
        markers,
        emotion_names,
        figures_dir / f"emotion_markers_bars_{args.feature}.png",
    )
    plot_emotion_trend(
        markers,
        emotion_names,
        figures_dir / f"emotion_markers_trend_{args.feature}.png",
    )

    # 同步一份到旧 figures 目录，方便快速查看
    legacy_figures = args.output_root / "figures"
    legacy_figures.mkdir(parents=True, exist_ok=True)
    plot_emotion_bars(
        markers,
        emotion_names,
        legacy_figures / f"emotion_markers_bars_{args.feature}.png",
    )
    plot_emotion_trend(
        markers,
        emotion_names,
        legacy_figures / f"emotion_markers_trend_{args.feature}.png",
    )
    write_csv(legacy_figures / f"emotion_markers_{args.feature}.csv", summary_rows)

    config = {
        "analysis_name": "FACED nine-emotion neural marker comparison",
        "research_goal": "比较九类真实情绪标签下神经标志差异",
        "feature": args.feature,
        "n_subjects": n_subjects,
        "n_channels": args.n_channels,
        "emotion_names": emotion_names,
        "aggregation": (
            "channel+second mean -> video ratios -> emotion video mean"
        ),
        "limitations": [
            "非音乐干预实验",
            "全局功率比不是每秒比值平均",
            "九情绪差异不等于音乐安抚效应",
        ],
        "output_dir": str(output_dir),
    }
    summary = {
        "config": config,
        "emotion_anova": analyses,
        "within_subject_correlations": within,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = build_report(config, analyses, within)
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    # 主报告也更新到 results_neuro_markers/report.md
    (args.output_root / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
