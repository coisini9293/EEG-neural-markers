"""以被试为独立单位的配对统计。"""

from __future__ import annotations

import numpy as np
from scipy import stats


def paired_sign_flip_test(
    positive: np.ndarray,
    negative: np.ndarray,
    rng: np.random.Generator,
    n_permutations: int = 20_000,
    n_bootstrap: int = 5_000,
) -> dict[str, float | int | list[float]]:
    """双侧符号翻转检验、均值差 bootstrap CI 和 Cohen dz。"""
    positive_values = np.asarray(positive, dtype=np.float64)
    negative_values = np.asarray(negative, dtype=np.float64)
    if positive_values.shape != negative_values.shape:
        raise ValueError("配对数组形状不一致")
    valid = np.isfinite(positive_values) & np.isfinite(negative_values)
    differences = positive_values[valid] - negative_values[valid]
    if differences.size < 3:
        raise ValueError("有效配对少于 3")

    observed = float(differences.mean())
    extreme = 0
    batch_size = 1_000
    completed = 0
    while completed < n_permutations:
        size = min(batch_size, n_permutations - completed)
        signs = rng.choice((-1.0, 1.0), size=(size, differences.size))
        permuted = np.mean(signs * differences, axis=1)
        extreme += int(np.sum(np.abs(permuted) >= abs(observed)))
        completed += size
    p_value = (extreme + 1) / (n_permutations + 1)

    indices = rng.integers(
        0,
        differences.size,
        size=(n_bootstrap, differences.size),
    )
    bootstrap_means = differences[indices].mean(axis=1)
    ci = np.quantile(bootstrap_means, [0.025, 0.975])
    standard_deviation = differences.std(ddof=1)
    effect_dz = observed / standard_deviation if standard_deviation > 0 else 0.0
    return {
        "n": int(differences.size),
        "positive_mean": float(positive_values[valid].mean()),
        "negative_mean": float(negative_values[valid].mean()),
        "mean_difference": observed,
        "ci95": [float(ci[0]), float(ci[1])],
        "cohen_dz": float(effect_dz),
        "p_raw": float(p_value),
        "n_permutations": int(n_permutations),
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    """返回与输入顺序一致的 Holm 校正 p 值。"""
    values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(values)
    adjusted_sorted = np.maximum.accumulate(
        (len(values) - np.arange(len(values))) * values[order]
    )
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted.tolist()


def friedman_emotion_test(
    subject_emotion_rows: list[dict[str, object]],
    metric_names: list[str],
    emotion_names: list[str],
) -> dict[str, object]:
    """在独立验证被试中检验九类情绪总体差异。"""
    validation = [
        row for row in subject_emotion_rows if row["split"] == "validation"
    ]
    by_subject: dict[int, dict[str, dict[str, object]]] = {}
    for row in validation:
        by_subject.setdefault(int(row["subject_id"]), {})[str(row["emotion"])] = row
    subjects = [
        subject
        for subject, rows in sorted(by_subject.items())
        if all(emotion in rows for emotion in emotion_names)
    ]
    results: list[dict[str, object]] = []
    for metric in metric_names:
        columns = [
            np.asarray(
                [by_subject[subject][emotion][metric] for subject in subjects],
                dtype=float,
            )
            for emotion in emotion_names
        ]
        statistic, p_value = stats.friedmanchisquare(*columns)
        kendall_w = statistic / (len(subjects) * (len(emotion_names) - 1))
        results.append(
            {
                "metric": metric,
                "n": len(subjects),
                "chi_square": float(statistic),
                "df": len(emotion_names) - 1,
                "p_raw": float(p_value),
                "kendall_w": float(kendall_w),
            }
        )
    adjusted = holm_adjust([float(result["p_raw"]) for result in results])
    corrected = [
        {**result, "p_holm": p_value, "significant_holm_05": p_value < 0.05}
        for result, p_value in zip(results, adjusted)
    ]
    return {
        "test": "Friedman repeated-measures test",
        "split": "validation only",
        "emotions": emotion_names,
        "tests": corrected,
    }


def pairwise_emotion_posthoc(
    subject_emotion_rows: list[dict[str, object]],
    metric_names: list[str],
    emotion_names: list[str],
    seed: int,
) -> list[dict[str, object]]:
    """对显著总体效应执行被试级配对置换并做 Holm 校正。"""
    validation = [
        row for row in subject_emotion_rows if row["split"] == "validation"
    ]
    by_subject: dict[int, dict[str, dict[str, object]]] = {}
    for row in validation:
        by_subject.setdefault(int(row["subject_id"]), {})[str(row["emotion"])] = row
    subjects = sorted(by_subject)
    rng = np.random.default_rng(seed)
    results: list[dict[str, object]] = []
    for metric in metric_names:
        for first_index, first in enumerate(emotion_names):
            for second in emotion_names[first_index + 1 :]:
                first_values = np.asarray(
                    [by_subject[subject][first][metric] for subject in subjects],
                    dtype=float,
                )
                second_values = np.asarray(
                    [by_subject[subject][second][metric] for subject in subjects],
                    dtype=float,
                )
                result = paired_sign_flip_test(
                    first_values,
                    second_values,
                    rng,
                    n_permutations=20_000,
                    n_bootstrap=2_000,
                )
                results.append(
                    {
                        "metric": metric,
                        "first_emotion": first,
                        "second_emotion": second,
                        **result,
                    }
                )
    adjusted = holm_adjust([float(result["p_raw"]) for result in results])
    return [
        {**result, "p_holm": p_value, "significant_holm_05": p_value < 0.05}
        for result, p_value in zip(results, adjusted)
    ]
