"""运行 FACED DE 频带功率共波动状态分析并保存完整结果。"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

_PACKAGE_DIR = Path(__file__).resolve().parent
_FACED_DIR = _PACKAGE_DIR.parent
if str(_FACED_DIR) not in sys.path:
    sys.path.insert(0, str(_FACED_DIR))

from dynamic_network.clustering import StateModel, fit_state_model  # noqa: E402
from dynamic_network.connectivity import (  # noqa: E402
    ConnectivityConfig,
    extract_window_features,
    feature_to_matrices,
)
from dynamic_network.metrics import summarize_state_sequence  # noqa: E402
from dynamic_network.plotting import (  # noqa: E402
    plot_emotion_composition,
    plot_k_selection,
    plot_state_matrices,
    plot_valence_occupancy,
)
from dynamic_network.statistics import (  # noqa: E402
    friedman_emotion_test,
    holm_adjust,
    paired_sign_flip_test,
    pairwise_emotion_posthoc,
)
from neuro_markers.data import (  # noqa: E402
    EMOTION_VIDEOS,
    list_feature_files,
    load_feature_cube,
)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="FACED DE 共波动状态分析")
    parser.add_argument("--window-seconds", type=int, default=15)
    parser.add_argument("--stride-seconds", type=int, default=1)
    parser.add_argument("--fit-stride-seconds", type=int, default=3)
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--discovery-fraction", type=float, default=2 / 3)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=_FACED_DIR / "results_dynamic_network",
    )
    return parser.parse_args()


def subject_id_from_path(path: Path) -> int:
    """从 subXXX 文件名取得被试编号。"""
    return int(path.name.split(".")[0].replace("sub", ""))


def split_subjects(
    subject_ids: np.ndarray,
    discovery_fraction: float,
    seed: int,
) -> tuple[set[int], set[int]]:
    """在不使用情绪标签的前提下随机拆分被试。"""
    if not 0.5 <= discovery_fraction < 1.0:
        raise ValueError("discovery_fraction 必须在 [0.5, 1.0) 内")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(subject_ids)
    n_discovery = int(round(len(shuffled) * discovery_fraction))
    discovery = set(int(value) for value in shuffled[:n_discovery])
    validation = set(int(value) for value in shuffled[n_discovery:])
    if len(validation) < 3:
        raise ValueError("独立验证集至少需要 3 名被试")
    return discovery, validation


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """写出非空字典行列表。"""
    if not rows:
        raise ValueError(f"没有可写入的数据: {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect_discovery_fit_features(
    files: list[Path],
    discovery_ids: set[int],
    config: ConnectivityConfig,
    fit_stride_seconds: int,
) -> np.ndarray:
    """等量提取发现被试的稀疏拟合窗口。"""
    rows: list[np.ndarray] = []
    for index, path in enumerate(files, start=1):
        subject_id = subject_id_from_path(path)
        if subject_id not in discovery_ids:
            continue
        features, _ = extract_window_features(
            load_feature_cube(path),
            config,
            stride_seconds=fit_stride_seconds,
        )
        rows.append(features)
        print(f"拟合窗口 {index}/{len(files)} · sub{subject_id:03d}")
    return np.concatenate(rows, axis=0)


def trial_row(
    subject_id: int,
    split: str,
    video_index: int,
    emotion: str,
    summary: dict[str, object],
    n_states: int,
) -> dict[str, object]:
    """把一个视频的状态摘要转换为 CSV 行。"""
    row: dict[str, object] = {
        "subject_id": subject_id,
        "split": split,
        "video_index": video_index,
        "emotion": emotion,
        "valence_group": (
            "negative"
            if video_index < 12
            else "neutral"
            if video_index < 16
            else "positive"
        ),
        "switch_count": summary["switch_count"],
        "switch_rate": summary["switch_rate"],
        "entropy": summary["entropy"],
    }
    occupancy = np.asarray(summary["occupancy"])
    dwell = np.asarray(summary["dwell_windows"])
    for state in range(n_states):
        row[f"state_{state + 1}_occupancy"] = float(occupancy[state])
        row[f"state_{state + 1}_dwell_windows"] = float(dwell[state])
    return row


def analyze_subject(
    path: Path,
    split: str,
    config: ConnectivityConfig,
    model: StateModel,
    video_to_emotion: dict[int, str],
) -> tuple[list[dict[str, object]], list[dict[str, object]], np.ndarray]:
    """映射单被试状态并输出窗口、视频指标和转移矩阵。"""
    subject_id = subject_id_from_path(path)
    features, metadata = extract_window_features(load_feature_cube(path), config)
    states = model.predict(features)
    window_rows = [
        {
            "subject_id": subject_id,
            "split": split,
            "video_index": video,
            "window_start_second": start,
            "window_end_second": end,
            "state": int(state) + 1,
        }
        for (video, start, end), state in zip(metadata, states)
    ]

    trial_rows: list[dict[str, object]] = []
    transitions = np.zeros((28, model.n_states, model.n_states), dtype=np.int64)
    metadata_array = np.asarray(metadata)
    for video_index in range(28):
        video_states = states[metadata_array[:, 0] == video_index]
        summary = summarize_state_sequence(video_states, model.n_states)
        trial_rows.append(
            trial_row(
                subject_id,
                split,
                video_index,
                video_to_emotion[video_index],
                summary,
                model.n_states,
            )
        )
        transitions[video_index] = np.asarray(summary["transition_counts"])
    return window_rows, trial_rows, transitions


def aggregate_subject_conditions(
    trial_rows: list[dict[str, object]],
    n_states: int,
) -> list[dict[str, object]]:
    """按被试汇总正性、负性和中性视频指标。"""
    by_subject: dict[int, list[dict[str, object]]] = {}
    for row in trial_rows:
        by_subject.setdefault(int(row["subject_id"]), []).append(row)
    output: list[dict[str, object]] = []
    metric_names = ["switch_rate", "entropy"] + [
        f"state_{state + 1}_occupancy" for state in range(n_states)
    ]
    for subject_id, rows in sorted(by_subject.items()):
        for condition in ("negative", "neutral", "positive"):
            selected = [row for row in rows if row["valence_group"] == condition]
            result: dict[str, object] = {
                "subject_id": subject_id,
                "split": selected[0]["split"],
                "condition": condition,
            }
            result.update(
                {
                    metric: float(np.mean([float(row[metric]) for row in selected]))
                    for metric in metric_names
                }
            )
            output.append(result)
    return output


def aggregate_emotions(
    trial_rows: list[dict[str, object]],
    n_states: int,
) -> list[dict[str, object]]:
    """按被试和九类情绪汇总状态占比。"""
    groups: dict[tuple[int, str, str], list[dict[str, object]]] = {}
    for row in trial_rows:
        key = (int(row["subject_id"]), str(row["split"]), str(row["emotion"]))
        groups.setdefault(key, []).append(row)
    output: list[dict[str, object]] = []
    for (subject_id, split, emotion), rows in sorted(groups.items()):
        result: dict[str, object] = {
            "subject_id": subject_id,
            "split": split,
            "emotion": emotion,
        }
        result.update(
            {
                f"state_{state + 1}_occupancy": float(
                    np.mean(
                        [float(row[f"state_{state + 1}_occupancy"]) for row in rows]
                    )
                )
                for state in range(n_states)
            }
        )
        output.append(result)
    return output


def validation_statistics(
    condition_rows: list[dict[str, object]],
    n_states: int,
    seed: int,
) -> dict[str, object]:
    """只在独立验证被试上检验正性与负性差异。"""
    validation = [row for row in condition_rows if row["split"] == "validation"]
    by_subject: dict[int, dict[str, dict[str, object]]] = {}
    for row in validation:
        by_subject.setdefault(int(row["subject_id"]), {})[str(row["condition"])] = row
    subjects = sorted(by_subject)
    metrics = [f"state_{state + 1}_occupancy" for state in range(n_states)]
    metrics += ["switch_rate", "entropy"]
    rng = np.random.default_rng(seed)
    results: list[dict[str, object]] = []
    for metric in metrics:
        positive = np.asarray(
            [by_subject[subject]["positive"][metric] for subject in subjects],
            dtype=float,
        )
        negative = np.asarray(
            [by_subject[subject]["negative"][metric] for subject in subjects],
            dtype=float,
        )
        result = paired_sign_flip_test(positive, negative, rng)
        results.append({"metric": metric, **result})
    adjusted = holm_adjust([float(result["p_raw"]) for result in results])
    corrected = [
        {**result, "p_holm": p_value, "significant_holm_05": p_value < 0.05}
        for result, p_value in zip(results, adjusted)
    ]
    return {
        "contrast": "positive minus negative videos",
        "independent_unit": "subject",
        "split": "validation only",
        "tests": corrected,
    }


def save_state_centroids(
    model: StateModel,
    config: ConnectivityConfig,
    output_dir: Path,
) -> dict[str, np.ndarray]:
    """保存可解释的按频带状态相关矩阵。"""
    by_state = [
        feature_to_matrices(model.raw_centroids[state], config)
        for state in range(model.n_states)
    ]
    matrices = {
        band: np.stack([state[band] for state in by_state])
        for band in config.band_names
    }
    np.savez_compressed(output_dir / "state_centroids.npz", **matrices)
    return matrices


def build_report(
    config: dict[str, object],
    k_rows: list[dict[str, float]],
    statistics: dict[str, object],
) -> str:
    """生成人可读结果报告。"""
    selected_k = int(config["selected_k"])
    selected = next(row for row in k_rows if int(row["k"]) == selected_k)
    lines = [
        "# FACED 频带功率共波动状态分析",
        "",
        "## 方法边界",
        "",
        "本分析使用每秒 DE 特征在单个 30 秒视频内估计滑窗通道共波动。"
        "它不是相位同步、相干、源空间连接或因果网络，不能跨视频解释连续状态转移。",
        "",
        "## 状态发现",
        "",
        f"- 被试：发现集 {config['n_discovery_subjects']} 人；"
        f"独立验证集 {config['n_validation_subjects']} 人",
        f"- 窗口：{config['window_seconds']} 秒，步长 "
        f"{config['stride_seconds']} 秒；拟合抽样步长 "
        f"{config['fit_stride_seconds']} 秒",
        f"- 节点：前 {config['n_channels']} 个头皮通道；频带：theta/alpha/beta",
        f"- PCA 解释方差：{config['pca_explained_variance']:.3f}",
        f"- 无标签 silhouette 选择 K={selected_k}："
        f"score={selected['silhouette']:.4f}，"
        f"最小状态占比={selected['minimum_occupancy']:.4f}",
        "",
        "## 独立验证：正性视频 − 负性视频",
        "",
    ]
    for result in statistics["valence"]["tests"]:
        lines.append(
            f"- {result['metric']}: Δ={result['mean_difference']:.4f}, "
            f"95% CI [{result['ci95'][0]:.4f}, {result['ci95'][1]:.4f}], "
            f"dz={result['cohen_dz']:.3f}, p_raw={result['p_raw']:.4g}, "
            f"p_holm={result['p_holm']:.4g}, "
            f"显著={result['significant_holm_05']}"
        )
    lines += ["", "## 独立验证：九类情绪总体差异", ""]
    for result in statistics["nine_emotions"]["tests"]:
        lines.append(
            f"- {result['metric']}: χ²({result['df']})="
            f"{result['chi_square']:.3f}, Kendall W={result['kendall_w']:.3f}, "
            f"p_raw={result['p_raw']:.4g}, p_holm={result['p_holm']:.4g}, "
            f"显著={result['significant_holm_05']}"
        )
    significant_pairs = [
        result
        for result in statistics["nine_emotion_posthoc"]
        if result["significant_holm_05"]
    ]
    lines += ["", "### 九情绪显著事后比较（Holm 校正）", ""]
    if significant_pairs:
        for result in significant_pairs:
            lines.append(
                f"- {result['metric']} · {result['first_emotion']} − "
                f"{result['second_emotion']}: Δ={result['mean_difference']:.4f}, "
                f"p_holm={result['p_holm']:.4g}"
            )
    else:
        lines.append("- 没有配对比较通过 Holm 校正。")
    lines += [
        "",
        "## 解释注意事项",
        "",
        "- 所有推断以被试为独立单位，滑窗数量没有被当作样本量。",
        "- PCA、KMeans、状态数和质心只由发现被试拟合。",
        "- 状态编号按平均共波动强度从低到高排序，不代表好坏或安抚等级。",
        "- 15 秒重叠窗的驻留时间只能视为标签持续代理，状态占比更可靠。",
        "- FACED 是情绪视频数据，结果不能直接证明音乐安抚效果。",
        "",
        f"结果目录：{config['output_dir']}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """执行完整分析。"""
    args = parse_args()
    files = list_feature_files("de")
    if args.max_subjects is not None:
        files = files[: max(args.max_subjects, 6)]
    subject_ids = np.asarray([subject_id_from_path(path) for path in files])
    discovery_ids, validation_ids = split_subjects(
        subject_ids,
        args.discovery_fraction,
        args.seed,
    )
    config = ConnectivityConfig(
        window_seconds=args.window_seconds,
        stride_seconds=args.stride_seconds,
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_root / f"de_states_{stamp}"
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=False)

    split_rows = [
        {
            "subject_id": int(subject_id),
            "split": "discovery" if subject_id in discovery_ids else "validation",
        }
        for subject_id in sorted(subject_ids)
    ]
    write_csv(output_dir / "subject_split.csv", split_rows)

    print("提取发现集窗口并拟合状态模型…")
    fit_features = collect_discovery_fit_features(
        files,
        discovery_ids,
        config,
        args.fit_stride_seconds,
    )
    model, k_rows, explained = fit_state_model(
        fit_features,
        args.k_min,
        args.k_max,
        args.seed,
    )
    del fit_features
    write_csv(output_dir / "k_selection.csv", k_rows)
    joblib.dump(model, output_dir / "state_model.joblib")

    video_to_emotion = {
        video: emotion
        for emotion, videos in EMOTION_VIDEOS.items()
        for video in videos
    }
    all_window_rows: list[dict[str, object]] = []
    all_trial_rows: list[dict[str, object]] = []
    transition_rows: list[np.ndarray] = []
    print("把全部被试映射到固定状态…")
    for index, path in enumerate(files, start=1):
        subject_id = subject_id_from_path(path)
        split = "discovery" if subject_id in discovery_ids else "validation"
        window_rows, trial_rows, transitions = analyze_subject(
            path,
            split,
            config,
            model,
            video_to_emotion,
        )
        all_window_rows.extend(window_rows)
        all_trial_rows.extend(trial_rows)
        transition_rows.append(transitions)
        print(f"状态映射 {index}/{len(files)} · sub{subject_id:03d}")

    write_csv(output_dir / "window_states.csv", all_window_rows)
    write_csv(output_dir / "trial_metrics.csv", all_trial_rows)
    condition_rows = aggregate_subject_conditions(all_trial_rows, model.n_states)
    emotion_rows = aggregate_emotions(all_trial_rows, model.n_states)
    write_csv(output_dir / "subject_condition_metrics.csv", condition_rows)
    write_csv(output_dir / "subject_emotion_metrics.csv", emotion_rows)
    np.savez_compressed(
        output_dir / "transition_matrices.npz",
        subject_ids=subject_ids,
        counts=np.stack(transition_rows),
    )

    statistical_results = {
        "valence": validation_statistics(
            condition_rows,
            model.n_states,
            args.seed,
        ),
        "nine_emotions": friedman_emotion_test(
            emotion_rows,
            [
                f"state_{state + 1}_occupancy"
                for state in range(max(model.n_states - 1, 1))
            ],
            list(EMOTION_VIDEOS),
        ),
        "nine_emotion_posthoc": pairwise_emotion_posthoc(
            emotion_rows,
            [
                f"state_{state + 1}_occupancy"
                for state in range(max(model.n_states - 1, 1))
            ],
            list(EMOTION_VIDEOS),
            args.seed,
        ),
    }
    (output_dir / "statistical_results.json").write_text(
        json.dumps(statistical_results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    matrices = save_state_centroids(model, config, output_dir)
    validation_conditions = [
        row for row in condition_rows if row["split"] == "validation"
    ]
    positive = np.asarray(
        [
            [
                row[f"state_{state + 1}_occupancy"]
                for state in range(model.n_states)
            ]
            for row in validation_conditions
            if row["condition"] == "positive"
        ],
        dtype=float,
    )
    negative = np.asarray(
        [
            [
                row[f"state_{state + 1}_occupancy"]
                for state in range(model.n_states)
            ]
            for row in validation_conditions
            if row["condition"] == "negative"
        ],
        dtype=float,
    )
    emotion_names = list(EMOTION_VIDEOS)
    validation_emotions = [row for row in emotion_rows if row["split"] == "validation"]
    emotion_composition = np.asarray(
        [
            [
                np.mean(
                    [
                        row[f"state_{state + 1}_occupancy"]
                        for row in validation_emotions
                        if row["emotion"] == emotion
                    ]
                )
                for state in range(model.n_states)
            ]
            for emotion in emotion_names
        ]
    )
    plot_k_selection(k_rows, figures_dir / "k_selection.png")
    plot_state_matrices(
        matrices,
        model.n_states,
        figures_dir / "state_centroid_matrices.png",
    )
    plot_valence_occupancy(
        positive,
        negative,
        figures_dir / "validation_valence_occupancy.png",
    )
    plot_emotion_composition(
        emotion_names,
        emotion_composition,
        figures_dir / "validation_emotion_composition.png",
    )

    run_config: dict[str, object] = {
        "analysis_name": "FACED DE band-power co-fluctuation states",
        "feature": "de",
        "n_subjects": len(files),
        "n_discovery_subjects": len(discovery_ids),
        "n_validation_subjects": len(validation_ids),
        **asdict(config),
        "fit_stride_seconds": args.fit_stride_seconds,
        "k_min": args.k_min,
        "k_max": args.k_max,
        "selected_k": model.n_states,
        "seed": args.seed,
        "pca_explained_variance": explained,
        "output_dir": str(output_dir),
        "limitations": [
            "DE 共波动不是相位连接、相干或因果连接",
            "窗口不得跨越视频边界",
            "状态模型仅由发现被试拟合",
            "独立统计单位为被试",
        ],
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = build_report(run_config, k_rows, statistical_results)
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
