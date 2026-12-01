"""CSV 读取、阶段切分与通道选择。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from self_network_states.config import (
    CHANNEL_MONTAGES,
    DUPLICATE_DROP_CHANNELS,
    STAGE_ORDER,
    SUBJECT_FILES,
    AnalysisConfig,
)


@dataclass(frozen=True)
class StageSegment:
    """单个有效实验阶段。"""

    subject_id: str
    stage_name: str
    stage_index: int
    start_frame: int
    end_frame: int
    start_sample: int
    end_sample: int
    n_samples_raw: int
    n_samples_trimmed: int
    data_uv_proxy: np.ndarray  # (channels, samples)，相对单位
    channel_names: tuple[str, ...]
    electrode_names: tuple[str, ...]


@dataclass(frozen=True)
class SubjectRecording:
    """单被试原始记录摘要。"""

    subject_id: str
    path: Path
    frames: np.ndarray
    labels: np.ndarray
    data: np.ndarray
    channel_names: tuple[str, ...]
    electrode_names: tuple[str, ...]
    leading_zero_samples: int


def electrode_for_channel(channel: str) -> str:
    """返回 CSV 通道对应的 10-20 电极名。"""
    mapping = dict(CHANNEL_MONTAGES)
    if channel not in mapping:
        raise KeyError(f"未知通道: {channel}")
    return mapping[channel]


def select_channels(mode: str) -> tuple[str, ...]:
    """返回主分析或敏感性分析使用的通道列表。"""
    all_channels = tuple(name for name, _ in CHANNEL_MONTAGES)
    if mode == "common13":
        return tuple(ch for ch in all_channels if ch not in DUPLICATE_DROP_CHANNELS)
    if mode == "full16":
        return all_channels
    raise ValueError(f"未知通道模式: {mode}")


def load_subject_csv(path: Path, subject_id: str) -> SubjectRecording:
    """读取自采 CSV 并做基础结构校验。"""
    frame = pd.read_csv(path)
    expected = ["frame", *[name for name, _ in CHANNEL_MONTAGES], "label"]
    if list(frame.columns) != expected:
        raise ValueError(f"{path.name} 列结构不符合预期: {list(frame.columns)}")

    frames = frame["frame"].to_numpy(dtype=np.int64)
    labels = frame["label"].to_numpy(dtype=np.int64)
    channels = tuple(name for name, _ in CHANNEL_MONTAGES)
    data = frame.loc[:, list(channels)].to_numpy(dtype=np.float64).T
    if frames.size == 0:
        raise ValueError(f"{path.name} 为空")
    if frames[0] != 1 or not np.all(np.diff(frames) == 1):
        raise ValueError(f"{path.name} frame 不连续")
    if set(np.unique(labels)) - {0, 1}:
        raise ValueError(f"{path.name} label 不是 0/1")

    leading_zero = 0
    while leading_zero < data.shape[1] and np.all(data[:, leading_zero] == 0.0):
        leading_zero += 1

    return SubjectRecording(
        subject_id=subject_id,
        path=path,
        frames=frames,
        labels=labels,
        data=data,
        channel_names=channels,
        electrode_names=tuple(electrode_for_channel(ch) for ch in channels),
        leading_zero_samples=int(leading_zero),
    )


def label1_runs(labels: np.ndarray) -> list[tuple[int, int]]:
    """返回 label=1 连续段的 [start, end) 样本索引。"""
    values = np.asarray(labels, dtype=np.int64)
    padded = np.concatenate(([0], values, [0]))
    starts = np.flatnonzero((padded[:-1] == 0) & (padded[1:] == 1))
    ends = np.flatnonzero((padded[:-1] == 1) & (padded[1:] == 0))
    if starts.size != ends.size:
        raise ValueError("label=1 段起止不匹配")
    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def adc_to_relative_uv(data: np.ndarray) -> np.ndarray:
    """将 ADC 码转为相对电压代理（/8388608），不报告绝对 μV。"""
    return np.asarray(data, dtype=np.float64) / 8_388_608.0


def extract_stages(
    recording: SubjectRecording,
    config: AnalysisConfig,
    channel_mode: str,
) -> list[StageSegment]:
    """切分 8 个有效 label=1 阶段并去边界。"""
    runs = label1_runs(recording.labels)
    if len(runs) != 8:
        raise ValueError(
            f"{recording.subject_id} 期望 8 个 label=1 段，实际 {len(runs)}"
        )

    keep = select_channels(channel_mode)
    keep_index = [recording.channel_names.index(name) for name in keep]
    electrodes = tuple(electrode_for_channel(name) for name in keep)
    trim = config.edge_trim_samples
    stages: list[StageSegment] = []

    for stage_index, ((start, end), stage_name) in enumerate(zip(runs, STAGE_ORDER)):
        if recording.leading_zero_samples > 0:
            start = max(start, recording.leading_zero_samples)
        if end - start <= 2 * trim:
            raise ValueError(
                f"{recording.subject_id}/{stage_name} 去边界后长度不足"
            )
        trimmed_start = start + trim
        trimmed_end = end - trim
        block = adc_to_relative_uv(recording.data[keep_index, trimmed_start:trimmed_end])
        stages.append(
            StageSegment(
                subject_id=recording.subject_id,
                stage_name=stage_name,
                stage_index=stage_index,
                start_frame=int(recording.frames[start]),
                end_frame=int(recording.frames[end - 1]),
                start_sample=trimmed_start,
                end_sample=trimmed_end,
                n_samples_raw=end - start,
                n_samples_trimmed=trimmed_end - trimmed_start,
                data_uv_proxy=block,
                channel_names=keep,
                electrode_names=electrodes,
            )
        )
    return stages


def load_all_subjects(
    config: AnalysisConfig,
    channel_mode: str,
    subject_ids: tuple[str, ...] | None = None,
) -> tuple[list[SubjectRecording], list[StageSegment]]:
    """加载全部或指定被试并切段。"""
    allowed = set(subject_ids) if subject_ids is not None else None
    recordings: list[SubjectRecording] = []
    stages: list[StageSegment] = []
    for subject_id, filename in SUBJECT_FILES:
        if allowed is not None and subject_id not in allowed:
            continue
        recording = load_subject_csv(config.data_dir / filename, subject_id)
        recordings.append(recording)
        stages.extend(extract_stages(recording, config, channel_mode))
    return recordings, stages
