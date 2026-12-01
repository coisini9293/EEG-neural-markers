"""FACED 开源数据集上的神经标志验证试验（对齐研究方案 H1/H2）。

边界说明：
  FACED 是情绪视频诱发数据集，不是音乐干预实验。
  本脚本用「四梯度情绪代理分组」同构验证三指标神经标志管线：
    calm_high  ← Tenderness + Inspiration   （代理最高安抚）
    calm_mid   ← Joy + Amusement            （代理中高安抚）
    neutral    ← Neutral
    stress_high← Anger/Disgust/Fear/Sadness （代理高唤醒对照）
  Δ = calm_high - stress_high（对应文档：安抚后 − 诱发后）

默认特征：DE 还原近似绝对功率（推荐）。相对 PSD 可用 --feature psd。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

_PKG = Path(__file__).resolve().parent
_FACED = _PKG.parent
if str(_FACED) not in sys.path:
    sys.path.insert(0, str(_FACED))

from neuro_markers.data import build_subject_tables  # noqa: E402
from neuro_markers.stats import (  # noqa: E402
    apply_gg_correction,
    greenhouse_geisser_epsilon,
    gpower_required_n,
    pearson_with_ci,
    repeated_measures_anova,
)

OUT = _FACED / "results_neuro_markers"


def _patch_bonferroni_names(data: np.ndarray, names: list[str]) -> list[dict]:
    """功能：事后配对 t + Bonferroni。"""
    import itertools

    combos = list(itertools.combinations(range(data.shape[1]), 2))
    thr = 0.05 / len(combos)
    out = []
    for i, j in combos:
        t_stat, p = stats.ttest_rel(data[:, i], data[:, j])
        d = data[:, i] - data[:, j]
        out.append(
            {
                "a": names[i],
                "b": names[j],
                "t": float(t_stat),
                "p_raw": float(p),
                "alpha_bonferroni": thr,
                "significant_bonferroni": bool(p < thr),
                "cohens_d": float(d.mean() / (d.std(ddof=1) + 1e-12)),
            }
        )
    return out


def one_sample_direction_test(delta: np.ndarray, expect_positive: bool) -> dict:
    """功能：检验 Δ 是否按假设方向显著偏离 0。"""
    delta = delta[np.isfinite(delta)]
    t_stat, p_two = stats.ttest_1samp(delta, 0.0)
    if expect_positive:
        p_one = float(p_two / 2) if t_stat > 0 else float(1.0 - p_two / 2)
        direction_ok = bool(delta.mean() > 0)
    else:
        p_one = float(p_two / 2) if t_stat < 0 else float(1.0 - p_two / 2)
        direction_ok = bool(delta.mean() < 0)
    return {
        "mean_delta": float(delta.mean()),
        "se": float(delta.std(ddof=1) / np.sqrt(len(delta))),
        "t": float(t_stat),
        "p_two_tailed": float(p_two),
        "p_one_tailed": p_one,
        "direction_matches_H1": direction_ok,
        "significant_one_tailed_05": bool(p_one < 0.05 and direction_ok),
        "n": int(len(delta)),
    }


def summarize_within_r(values: np.ndarray, expect_negative: bool | None = None) -> dict:
    """功能：汇总被试内相关（Fisher z 后检验均值是否≠0）。"""
    vals = values[np.isfinite(values)]
    # Fisher z
    z = np.arctanh(np.clip(vals, -0.999999, 0.999999))
    t_stat, p_two = stats.ttest_1samp(z, 0.0)
    mean_r = float(np.tanh(z.mean()))
    direction_ok = True
    if expect_negative is True:
        direction_ok = mean_r < 0
        p_one = float(p_two / 2) if t_stat < 0 else float(1.0 - p_two / 2)
    elif expect_negative is False:
        direction_ok = mean_r > 0
        p_one = float(p_two / 2) if t_stat > 0 else float(1.0 - p_two / 2)
    else:
        p_one = float(p_two)
    return {
        "mean_r": mean_r,
        "se_r": float(np.std(vals, ddof=1) / np.sqrt(len(vals))),
        "p_two_tailed": float(p_two),
        "p_one_tailed": p_one,
        "direction_ok": direction_ok,
        "n": int(len(vals)),
    }


def analyze_marker(
    markers_by_gradient: np.ndarray,
    marker_idx: int,
    marker_name: str,
    gradient_names: list[str],
) -> dict:
    """功能：对单个神经标志做 RM-ANOVA + GG + 事后检验。"""
    data = markers_by_gradient[:, :, marker_idx]
    anova = repeated_measures_anova(data)
    eps = greenhouse_geisser_epsilon(data)
    gg = apply_gg_correction(anova, eps)
    posthoc = _patch_bonferroni_names(data, gradient_names)
    cond_means = {
        name: {
            "mean": float(data[:, i].mean()),
            "se": float(data[:, i].std(ddof=1) / np.sqrt(data.shape[0])),
        }
        for i, name in enumerate(gradient_names)
    }
    return {
        "marker": marker_name,
        "condition_means": cond_means,
        "rm_anova": anova,
        "gg_corrected": gg,
        "posthoc_bonferroni": posthoc,
    }


def main() -> None:
    """功能：跑 FACED 神经标志验证并写出结果。"""
    parser = argparse.ArgumentParser(description="FACED 神经标志验证试验")
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument(
        "--feature",
        choices=["de", "psd"],
        default="de",
        help="de=绝对功率代理（推荐）；psd=相对功率",
    )
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"加载 FACED {args.feature.upper()} + 主观评分…")
    tables = build_subject_tables(
        max_subjects=args.max_subjects,
        feature=args.feature,
    )
    X = tables["markers_by_gradient"]
    names = list(tables["gradient_names"])
    marker_names = list(tables["marker_names"])
    delta = tables["delta"]
    n_sub = X.shape[0]
    print(f"被试数={n_sub} 条件={names} feature={args.feature}")

    rows = []
    for s, sid in enumerate(tables["subject_ids"]):
        for c, gname in enumerate(names):
            rows.append(
                {
                    "subject_id": int(sid),
                    "gradient": gname,
                    "beta_alpha": float(X[s, c, 0]),
                    "theta_alpha": float(X[s, c, 1]),
                    "alpha_log": float(X[s, c, 2]),
                }
            )
    with (OUT / "markers_long.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    delta_rows = []
    for s, sid in enumerate(tables["subject_ids"]):
        delta_rows.append(
            {
                "subject_id": int(sid),
                "delta_beta_alpha": float(delta[s, 0]),
                "delta_theta_alpha": float(delta[s, 1]),
                "delta_alpha_log": float(delta[s, 2]),
                "delta_arousal": float(tables["delta_arousal"][s]),
                "delta_valence": float(tables["delta_valence"][s]),
            }
        )
    with (OUT / "delta_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(delta_rows[0].keys()))
        w.writeheader()
        w.writerows(delta_rows)

    # H1a：情绪标签代理 Δ
    h1_emotion = {
        "definition": (
            "探索性新假设：Δ = calm_high(Tenderness+Inspiration) − "
            "stress_high(负情绪)，预期 θ/α < 0"
        ),
        "beta_alpha": one_sample_direction_test(delta[:, 0], expect_positive=False),
        "theta_alpha": one_sample_direction_test(delta[:, 1], expect_positive=False),
        "alpha_log": one_sample_direction_test(delta[:, 2], expect_positive=True),
    }

    # H1b：按主观唤醒三分位（低唤醒 − 高唤醒）。
    # θ/α 方向属于查看本数据后提出的探索性新假设，不能当作原假设的验证。
    aro_d = tables["delta_low_minus_high_arousal"]
    h1_arousal = {
        "definition": (
            "探索性新假设：Δ = 低唤醒视频三分位 − "
            "高唤醒视频三分位（被试内），预期 θ/α < 0"
        ),
        "beta_alpha": one_sample_direction_test(aro_d[:, 0], expect_positive=False),
        "theta_alpha": one_sample_direction_test(aro_d[:, 1], expect_positive=False),
        "alpha_log": one_sample_direction_test(aro_d[:, 2], expect_positive=True),
    }

    anova_reports = [
        analyze_marker(X, i, marker_names[i], names) for i in range(3)
    ]

    # H2a：跨被试 ΔEEG ↔ Δ主观
    h2_between = {
        "delta_beta_alpha_vs_delta_arousal": pearson_with_ci(
            delta[:, 0], tables["delta_arousal"]
        ),
        "delta_beta_alpha_vs_delta_valence": pearson_with_ci(
            delta[:, 0], tables["delta_valence"]
        ),
        "delta_theta_alpha_vs_delta_arousal": pearson_with_ci(
            delta[:, 1], tables["delta_arousal"]
        ),
        "delta_theta_alpha_vs_delta_valence": pearson_with_ci(
            delta[:, 1], tables["delta_valence"]
        ),
        "delta_alpha_log_vs_delta_arousal": pearson_with_ci(
            delta[:, 2], tables["delta_arousal"]
        ),
        "delta_alpha_log_vs_delta_valence": pearson_with_ci(
            delta[:, 2], tables["delta_valence"]
        ),
    }

    # H2b：被试内 28 视频相关（更贴近 FACED 官方相关分析）
    # 预期：β/α 与唤醒正相关；α 与唤醒负相关；α 与效价正相关
    h2_within = {
        "beta_alpha_arousal": summarize_within_r(
            tables["within_r_beta_alpha_arousal"], expect_negative=False
        ),
        "theta_alpha_arousal": summarize_within_r(
            tables["within_r_theta_alpha_arousal"], expect_negative=False
        ),
        "alpha_log_arousal": summarize_within_r(
            tables["within_r_alpha_log_arousal"], expect_negative=True
        ),
        "beta_alpha_valence": summarize_within_r(
            tables["within_r_beta_alpha_valence"], expect_negative=True
        ),
        "alpha_log_valence": summarize_within_r(
            tables["within_r_alpha_log_valence"], expect_negative=False
        ),
    }

    gpower = gpower_required_n(n_measurements=4)

    h1a_pass = {
        "beta_alpha_down": h1_emotion["beta_alpha"]["significant_one_tailed_05"],
        "theta_alpha_down": h1_emotion["theta_alpha"]["significant_one_tailed_05"],
        "alpha_log_up": h1_emotion["alpha_log"]["significant_one_tailed_05"],
    }
    h1b_pass = {
        "beta_alpha_down": h1_arousal["beta_alpha"]["significant_one_tailed_05"],
        "theta_alpha_down": h1_arousal["theta_alpha"]["significant_one_tailed_05"],
        "alpha_log_up": h1_arousal["alpha_log"]["significant_one_tailed_05"],
    }

    summary = {
        "disclaimer": (
            "FACED 为情绪视频数据集，非音乐干预实验。"
            "本验证用四梯度情绪代理 + 主观唤醒分层检验三指标神经标志；"
            "不能直接等同于文档中的音乐安抚结论。"
        ),
        "feature": args.feature,
        "n_subjects": int(n_sub),
        "gradient_groups": {
            "calm_high": ["Tenderness", "Inspiration"],
            "calm_mid": ["Joy", "Amusement"],
            "neutral": ["Neutral"],
            "stress_high": ["Anger", "Disgust", "Fear", "Sadness"],
        },
        "H1a_emotion_proxy_delta": h1_emotion,
        "H1a_pass": h1a_pass,
        "H1b_arousal_tertile_delta": h1_arousal,
        "H1b_pass": h1b_pass,
        "condition_anova": anova_reports,
        "H2_between_subject": h2_between,
        "H2_within_subject": h2_within,
        "gpower_sample_size": gpower,
        "output_dir": str(OUT),
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    def _fmt_h1(block: dict, pass_dict: dict) -> list[str]:
        return [
            f"- Δβ/α 均值={block['beta_alpha']['mean_delta']:.4f} "
            f"(预期<0) p1={block['beta_alpha']['p_one_tailed']:.4g} "
            f"通过={pass_dict['beta_alpha_down']}",
            f"- Δθ/α 均值={block['theta_alpha']['mean_delta']:.4f} "
            f"(探索性预期<0) p1={block['theta_alpha']['p_one_tailed']:.4g} "
            f"通过={pass_dict['theta_alpha_down']}",
            f"- Δα_log 均值={block['alpha_log']['mean_delta']:.4f} "
            f"(预期>0) p1={block['alpha_log']['p_one_tailed']:.4g} "
            f"通过={pass_dict['alpha_log_up']}",
        ]

    lines = [
        "# FACED 神经标志验证试验报告",
        "",
        summary["disclaimer"],
        "",
        f"特征：{args.feature} | 被试数：{n_sub}",
        "",
        "## H1a：情绪标签代理 Δ = calm_high − stress_high",
        *(_fmt_h1(h1_emotion, h1a_pass)),
        "",
        "## H1b：主观唤醒分层 Δ = 低唤醒 − 高唤醒",
        *(_fmt_h1(h1_arousal, h1b_pass)),
        "",
        "## 四条件 RM-ANOVA（GG 校正）",
    ]
    for rep in anova_reports:
        gg = rep["gg_corrected"]
        means = ", ".join(
            f"{k}={v['mean']:.4f}" for k, v in rep["condition_means"].items()
        )
        lines.append(
            f"- {rep['marker']}: F={gg['F']:.3f}, p_gg={gg['p_gg']:.4g}, "
            f"η²p={gg['partial_eta_squared']:.4f} | {means}"
        )
    lines += ["", "## H2 被试内相关（28 视频，跨被试平均 r）"]
    for key, val in h2_within.items():
        lines.append(
            f"- {key}: mean_r={val['mean_r']:.3f}, "
            f"p1={val['p_one_tailed']:.4g}, direction_ok={val['direction_ok']}"
        )
    lines += [
        "",
        f"G*Power 近似所需 n：{gpower['required_n']}",
        f"结果目录：{OUT}",
    ]
    report_text = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()
