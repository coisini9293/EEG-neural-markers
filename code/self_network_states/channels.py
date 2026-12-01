"""阶段内近重复通道裁剪与固定分析通道选择。"""

from __future__ import annotations

from collections import Counter

import numpy as np

from self_network_states.config import CHANNEL_KEEP_PRIORITY, AnalysisConfig
from self_network_states.io import StageSegment


def unique_channel_mask(
    data: np.ndarray,
    channel_names: tuple[str, ...],
    threshold: float,
) -> np.ndarray:
    """按优先级贪心保留彼此 |r|<threshold 的通道。"""
    if data.ndim != 2:
        raise ValueError("data 期望 (channels, samples)")
    priority = {name: index for index, name in enumerate(CHANNEL_KEEP_PRIORITY)}
    order = sorted(
        range(len(channel_names)),
        key=lambda index: priority.get(channel_names[index], 10_000 + index),
    )
    keep: list[int] = []
    for index in order:
        if not keep:
            keep.append(index)
            continue
        candidate = data[index]
        ok = True
        for kept in keep:
            corr = np.corrcoef(candidate, data[kept])[0, 1]
            if np.isfinite(corr) and abs(float(corr)) >= threshold:
                ok = False
                break
        if ok:
            keep.append(index)
    mask = np.zeros(len(channel_names), dtype=bool)
    mask[np.asarray(keep, dtype=np.int64)] = True
    return mask


def _bad_pair_counts(
    stages: list[StageSegment],
    channels: list[str],
    threshold: float,
) -> tuple[int, Counter[str]]:
    """返回干净阶段数，以及各通道卷入高相关的次数。"""
    bad_counts: Counter[str] = Counter()
    clean = 0
    for stage in stages:
        indices = [stage.channel_names.index(name) for name in channels]
        data = stage.data_uv_proxy[indices]
        corr = np.corrcoef(data)
        rows, cols = np.triu_indices(len(channels), k=1)
        stage_bad = False
        for row, col in zip(rows, cols):
            value = corr[row, col]
            if np.isfinite(value) and abs(float(value)) >= threshold:
                stage_bad = True
                bad_counts[channels[row]] += 1
                bad_counts[channels[col]] += 1
        if not stage_bad:
            clean += 1
    return clean, bad_counts


def select_fixed_channels(
    stages: list[StageSegment],
    config: AnalysisConfig,
) -> tuple[tuple[str, ...], list[dict[str, object]], list[dict[str, object]]]:
    """贪心剔除最常塌缩通道，最大化干净阶段数。"""
    remaining = list(stages[0].channel_names)
    priority = {name: index for index, name in enumerate(CHANNEL_KEEP_PRIORITY)}
    history: list[dict[str, object]] = []

    while len(remaining) > config.min_unique_channels:
        clean, bad_counts = _bad_pair_counts(
            stages,
            remaining,
            config.channel_corr_threshold,
        )
        history.append(
            {
                "n_channels": len(remaining),
                "clean_stages": clean,
                "channels": list(remaining),
            }
        )
        if clean == len(stages) or not bad_counts:
            break
        # 优先剔除：高相关卷入多、且保留优先级低
        worst = max(
            bad_counts,
            key=lambda name: (
                bad_counts[name],
                priority.get(name, 10_000),
            ),
        )
        remaining.remove(worst)

    clean, _ = _bad_pair_counts(stages, remaining, config.channel_corr_threshold)
    history.append(
        {
            "n_channels": len(remaining),
            "clean_stages": clean,
            "channels": list(remaining),
            "final": True,
        }
    )

    # 按电极优先级排序，便于报告阅读
    fixed = tuple(
        sorted(remaining, key=lambda name: priority.get(name, 10_000))
    )
    channel_rows = [
        {
            "channel": name,
            "selected": name in fixed,
            "priority": priority.get(name, 10_000),
        }
        for name in stages[0].channel_names
    ]
    step_rows = [
        {
            "selection_step": index,
            "n_channels": row["n_channels"],
            "clean_stages": row["clean_stages"],
            "channels": ",".join(row["channels"]),
            "final": bool(row.get("final", False)),
        }
        for index, row in enumerate(history)
    ]
    return fixed, channel_rows, step_rows


def apply_fixed_channels(
    stage: StageSegment,
    fixed_channels: tuple[str, ...],
) -> StageSegment:
    """把阶段数据裁到固定通道集合。"""
    indices = [stage.channel_names.index(name) for name in fixed_channels]
    electrodes = tuple(stage.electrode_names[index] for index in indices)
    return StageSegment(
        subject_id=stage.subject_id,
        stage_name=stage.stage_name,
        stage_index=stage.stage_index,
        start_frame=stage.start_frame,
        end_frame=stage.end_frame,
        start_sample=stage.start_sample,
        end_sample=stage.end_sample,
        n_samples_raw=stage.n_samples_raw,
        n_samples_trimmed=stage.n_samples_trimmed,
        data_uv_proxy=stage.data_uv_proxy[indices],
        channel_names=fixed_channels,
        electrode_names=electrodes,
    )


def stage_has_unique_fixed_channels(
    stage: StageSegment,
    threshold: float,
) -> bool:
    """固定通道在该阶段是否仍彼此可分。"""
    if stage.data_uv_proxy.shape[0] < 2:
        return False
    corr = np.corrcoef(stage.data_uv_proxy)
    upper = np.abs(corr[np.triu_indices(corr.shape[0], k=1)])
    return bool(np.all(upper < threshold))
