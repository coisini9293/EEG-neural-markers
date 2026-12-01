"""分析入口：质控 → 特征 → 状态/连续轴 → 配对结果 → 报告。"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from self_network_states.channels import (
    apply_fixed_channels,
    select_fixed_channels,
    stage_has_unique_fixed_channels,
)
from self_network_states.clustering import (
    StabilityResult,
    assign_window_states,
    evaluate_stability,
)
from self_network_states.config import MUSIC_PAIRS, AnalysisConfig
from self_network_states.connectivity import (
    WindowFeature,
    extract_windows,
    feature_to_matrices,
)
from self_network_states.features import StageFeatures, extract_stage_features
from self_network_states.io import electrode_for_channel, load_all_subjects
from self_network_states.plotting import (
    plot_centroids,
    plot_consistency,
    plot_limitations,
    plot_paired_deltas,
    plot_quality,
    plot_sensitivity,
    plot_stage_timeline,
)
from self_network_states.quality import (
    assess_recording,
    assess_stage,
    quality_rows_to_dicts,
)
from self_network_states.report import write_report
from self_network_states.statistics import paired_music_rows, stage_metric_rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _complete_pair_stages(
    usable: list[Any],
) -> set[tuple[str, str]]:
    """返回配对完整的 (subject, stage) 集合。"""
    present = {(stage.subject_id, stage.stage_name) for stage in usable}
    keep: set[tuple[str, str]] = set()
    subjects = sorted({stage.subject_id for stage in usable})
    for subject in subjects:
        for _, game, music in MUSIC_PAIRS:
            if (subject, game) in present and (subject, music) in present:
                keep.add((subject, game))
                keep.add((subject, music))
    return keep


def _run_branch(
    config: AnalysisConfig,
    channel_mode: str,
    subject_ids: tuple[str, ...] | None,
    out_dir: Path,
    branch_name: str,
) -> dict[str, Any]:
    recordings, stages = load_all_subjects(config, channel_mode, subject_ids)
    recording_rows = [assess_recording(item) for item in recordings]

    fixed_channels, channel_diag, step_diag = select_fixed_channels(stages, config)
    reduced = [apply_fixed_channels(stage, fixed_channels) for stage in stages]
    unique_ok = [
        stage
        for stage in reduced
        if stage_has_unique_fixed_channels(stage, config.channel_corr_threshold)
        and stage.data_uv_proxy.shape[0] >= config.min_unique_channels
    ]
    keep_keys = _complete_pair_stages(unique_ok)
    analysis_stages = [
        stage
        for stage in unique_ok
        if (stage.subject_id, stage.stage_name) in keep_keys
    ]
    included_keys = {(stage.subject_id, stage.stage_name) for stage in analysis_stages}

    quality = [
        assess_stage(
            stage,
            config,
            included_in_analysis=(stage.subject_id, stage.stage_name) in included_keys,
        )
        for stage in reduced
    ]
    quality_dicts = quality_rows_to_dicts(quality)
    _write_csv(out_dir / "channel_selection.csv", channel_diag)
    _write_csv(out_dir / "channel_selection_steps.csv", step_diag)

    if len(analysis_stages) < 4:
        raise RuntimeError(
            f"{branch_name}: 可用于分析的阶段过少（{len(analysis_stages)}）"
        )

    stage_features: list[StageFeatures] = []
    windows: list[WindowFeature] = []
    for stage in analysis_stages:
        features = extract_stage_features(stage, config)
        stage_features.append(features)
        windows.extend(extract_windows(features, config))

    rng = np.random.default_rng(config.seed)
    model, stability = evaluate_stability(
        windows,
        n_states=config.n_states,
        seeds=config.stability_seeds,
        min_centroid_correlation=config.min_centroid_correlation,
        min_occupancy_stability=config.min_occupancy_stability,
        rng=rng,
    )
    window_rows = assign_window_states(windows, model)
    stage_rows = stage_metric_rows(
        window_rows,
        stage_features,
        mode=model.mode,
        n_states=config.n_states,
    )
    pair_rows = paired_music_rows(stage_rows)

    if model.mode == "discrete":
        primary_metric = "state_1_occupancy"
        n_channels = len(fixed_channels)
        matrices = {
            band: [
                feature_to_matrices(
                    model.raw_centroids[state],
                    n_channels,
                    config.band_names,
                )[band]
                for state in range(config.n_states)
            ]
            for band in config.band_names
        }
        electrodes = analysis_stages[0].electrode_names
        plot_centroids(matrices, electrodes, out_dir / "figures" / "centroids")
    else:
        primary_metric = "mean_cofluctuation"

    figures = out_dir / "figures"
    plot_quality(quality_dicts, figures / "quality")
    plot_stage_timeline(stage_rows, primary_metric, figures / "timeline_primary")
    plot_stage_timeline(stage_rows, "beta_alpha", figures / "timeline_beta_alpha")
    plot_paired_deltas(pair_rows, primary_metric, figures / "paired_primary")
    plot_consistency(pair_rows, primary_metric, figures / "consistency_primary")
    plot_limitations(figures / "limitations")

    _write_csv(out_dir / "recording_summary.csv", recording_rows)
    _write_csv(out_dir / "quality_metrics.csv", quality_dicts)
    _write_csv(out_dir / "window_states.csv", window_rows)
    _write_csv(out_dir / "stage_metrics.csv", stage_rows)
    _write_csv(out_dir / "paired_music_deltas.csv", pair_rows)

    np.savez_compressed(
        out_dir / "state_centroids.npz",
        centroids=model.raw_centroids,
        mode=np.array(model.mode),
        fixed_channels=np.array(fixed_channels),
    )

    summary = {
        "branch": branch_name,
        "channel_mode": channel_mode,
        "fixed_channels": list(fixed_channels),
        "subjects": [row["subject_id"] for row in recording_rows],
        "n_stages_loaded": len(stages),
        "n_stages_analyzed": len(analysis_stages),
        "mode": model.mode,
        "primary_metric": primary_metric,
        "n_windows": len(window_rows),
        "n_stage_rows": len(stage_rows),
        "stability": {
            "mean_centroid_correlation": stability.mean_centroid_correlation,
            "min_centroid_correlation": stability.min_centroid_correlation,
            "mean_ari": stability.mean_ari,
            "occupancy_stability": stability.occupancy_stability,
            "half_split_correlation": stability.half_split_correlation,
            "surrogate_exceedance": stability.surrogate_exceedance,
            "details": stability.details,
        },
        "direction_consistency": _direction_summary(pair_rows, primary_metric),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "summary": summary,
        "pair_rows": pair_rows,
        "stage_rows": stage_rows,
        "quality_rows": quality_dicts,
        "stability": stability,
        "primary_metric": primary_metric,
        "mode": model.mode,
    }


def _direction_summary(
    pair_rows: list[dict[str, Any]],
    metric: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    musics = list(dict.fromkeys(str(row["music"]) for row in pair_rows))
    for music in musics:
        deltas = [
            float(row[f"delta_{metric}"])
            for row in pair_rows
            if row["music"] == music
        ]
        result[music] = {
            "n": len(deltas),
            "mean_delta": float(np.mean(deltas)),
            "positive_count": int(sum(value > 0 for value in deltas)),
            "negative_count": int(sum(value < 0 for value in deltas)),
        }
    return result


def run(config: AnalysisConfig | None = None) -> Path:
    """执行主分析与敏感性分析。"""
    config = config or AnalysisConfig()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = config.output_root / f"self_states_{stamp}"
    main_dir = run_dir / "main_common13"
    sens_dir = run_dir / "sensitivity_full16_noS01"
    main_dir.mkdir(parents=True, exist_ok=True)
    sens_dir.mkdir(parents=True, exist_ok=True)

    config_dict = {
        "sample_rate": config.sample_rate,
        "edge_trim_seconds": config.edge_trim_seconds,
        "network_window_seconds": config.network_window_seconds,
        "network_stride_seconds": config.network_stride_seconds,
        "bands": list(config.band_names),
        "n_states": config.n_states,
        "seed": config.seed,
        "stability_seeds": list(config.stability_seeds),
        "min_centroid_correlation": config.min_centroid_correlation,
        "min_occupancy_stability": config.min_occupancy_stability,
        "definition": "band-power co-fluctuation states/axis",
        "not": [
            "phase synchrony",
            "source-space connectivity",
            "causal network",
            "music efficacy biomarker",
        ],
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(config_dict, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    main = _run_branch(
        config,
        channel_mode="common13",
        subject_ids=None,
        out_dir=main_dir,
        branch_name="main_common13",
    )
    sensitivity = _run_branch(
        config,
        channel_mode="full16",
        subject_ids=("S02", "S03", "S04"),
        out_dir=sens_dir,
        branch_name="sensitivity_full16_noS01",
    )

    sensitivity_summary = {
        "main_mode": main["mode"],
        "sensitivity_mode": sensitivity["mode"],
        "main_direction": main["summary"]["direction_consistency"],
        "sensitivity_direction": sensitivity["summary"]["direction_consistency"],
        "note": "敏感性分析排除 S01（重复通道）并使用 16 通道。",
    }
    plot_sensitivity(
        main["pair_rows"],
        sensitivity["pair_rows"],
        main["primary_metric"],
        run_dir / "figures" / "sensitivity_compare",
    )
    plot_limitations(run_dir / "figures" / "limitations")

    fixed_channels = list(main["summary"].get("fixed_channels", []))
    write_report(
        run_dir / "report.md",
        mode=str(main["mode"]),
        stability=main["stability"],
        stage_rows=main["stage_rows"],
        pair_rows=main["pair_rows"],
        quality_rows=main["quality_rows"],
        sensitivity_summary=sensitivity_summary,
        primary_metric=str(main["primary_metric"]),
        config_dict=config_dict,
        fixed_channels=fixed_channels,
        fixed_electrodes=[electrode_for_channel(channel) for channel in fixed_channels],
        n_stages_analyzed=int(main["summary"].get("n_stages_analyzed", 0)),
    )
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "main": main["summary"],
                "sensitivity": sensitivity["summary"],
                "sensitivity_summary": sensitivity_summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 同步简短 docx（若 python-docx 可用）
    _try_write_docx(run_dir / "report.docx", run_dir / "report.md")
    (run_dir / "LATEST").write_text(str(run_dir), encoding="utf-8")
    latest_link = config.output_root / "latest_report.md"
    latest_link.write_text((run_dir / "report.md").read_text(encoding="utf-8"), encoding="utf-8")
    return run_dir


def _try_write_docx(docx_path: Path, markdown_path: Path) -> None:
    try:
        from docx import Document
    except ImportError:
        return
    document = Document()
    for line in markdown_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            document.add_heading(line[2:], level=1)
        elif line.startswith("## "):
            document.add_heading(line[3:], level=2)
        elif line.startswith("### "):
            document.add_heading(line[4:], level=3)
        elif line.startswith("- "):
            document.add_paragraph(line[2:], style="List Bullet")
        elif line.strip():
            document.add_paragraph(line)
    document.save(docx_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="自采 EEG 网络状态分析")
    parser.add_argument("--data-dir", type=Path, default=Path("data/stage1"))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/self_network_states"),
    )
    args = parser.parse_args()
    config = AnalysisConfig(data_dir=args.data_dir, output_root=args.output_root)
    run_dir = run(config)
    print(f"完成：{run_dir}")


if __name__ == "__main__":
    main()
