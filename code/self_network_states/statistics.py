"""阶段级与配对级汇总指标。"""

from __future__ import annotations

import numpy as np

from self_network_states.config import MUSIC_PAIRS
from self_network_states.features import StageFeatures, spectral_markers


def summarize_state_sequence(states: np.ndarray, n_states: int) -> dict[str, object]:
    """计算占比、切换率、熵与驻留代理。"""
    values = np.asarray(states, dtype=np.int64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("states 必须是一维非空数组")
    counts = np.bincount(values, minlength=n_states)
    occupancy = counts / values.size
    switch_rate = float(np.mean(values[1:] != values[:-1])) if values.size > 1 else 0.0
    nonzero = occupancy[occupancy > 0]
    entropy = float(-np.sum(nonzero * np.log(nonzero)))
    normalized_entropy = entropy / np.log(n_states) if n_states > 1 else 0.0
    return {
        "occupancy": occupancy,
        "switch_rate": switch_rate,
        "entropy": normalized_entropy,
        "n_windows": int(values.size),
    }


def stage_metric_rows(
    window_rows: list[dict[str, object]],
    stage_features: list[StageFeatures],
    mode: str,
    n_states: int,
) -> list[dict[str, object]]:
    """按被试×阶段汇总。"""
    features_by_key = {
        (item.subject_id, item.stage_name): item for item in stage_features
    }
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in window_rows:
        key = (str(row["subject_id"]), str(row["stage_name"]))
        grouped.setdefault(key, []).append(row)

    output: list[dict[str, object]] = []
    for (subject_id, stage_name), rows in sorted(grouped.items()):
        markers = spectral_markers(features_by_key[(subject_id, stage_name)].band_power)
        cofluct = float(np.mean([float(row["cofluctuation"]) for row in rows]))
        result: dict[str, object] = {
            "subject_id": subject_id,
            "stage_name": stage_name,
            "mode": mode,
            "n_windows": len(rows),
            "mean_cofluctuation": cofluct,
            **markers,
        }
        if mode == "discrete":
            states = np.asarray([int(row["state"]) for row in rows], dtype=np.int64)
            summary = summarize_state_sequence(states, n_states)
            occupancy = summary["occupancy"]
            assert isinstance(occupancy, np.ndarray)
            for state_index, value in enumerate(occupancy):
                result[f"state_{state_index + 1}_occupancy"] = float(value)
            result["switch_rate"] = summary["switch_rate"]
            result["entropy"] = summary["entropy"]
        output.append(result)
    return output


def paired_music_rows(stage_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """计算每名被试上音乐相对前一游戏诱发的差值。"""
    by_key = {(row["subject_id"], row["stage_name"]): row for row in stage_rows}
    pairs: list[dict[str, object]] = []
    metric_keys = [
        key
        for key in stage_rows[0]
        if key
        not in {
            "subject_id",
            "stage_name",
            "mode",
            "n_windows",
        }
    ]
    for music_name, game_stage, music_stage in MUSIC_PAIRS:
        for subject_id in sorted({row["subject_id"] for row in stage_rows}):
            game = by_key.get((subject_id, game_stage))
            music = by_key.get((subject_id, music_stage))
            if game is None or music is None:
                continue
            row: dict[str, object] = {
                "subject_id": subject_id,
                "music": music_name,
                "game_stage": game_stage,
                "music_stage": music_stage,
            }
            for metric in metric_keys:
                delta = float(music[metric]) - float(game[metric])
                row[f"game_{metric}"] = float(game[metric])
                row[f"music_{metric}"] = float(music[metric])
                row[f"delta_{metric}"] = delta
            pairs.append(row)
    return pairs
