"""动态状态序列的被试—视频级指标。"""

from __future__ import annotations

import numpy as np


def _run_lengths(states: np.ndarray) -> list[tuple[int, int]]:
    """返回连续状态段的 (状态, 窗口数)。"""
    if states.size == 0:
        return []
    changes = np.flatnonzero(states[1:] != states[:-1]) + 1
    boundaries = np.concatenate(([0], changes, [len(states)]))
    return [
        (int(states[start]), int(end - start))
        for start, end in zip(boundaries[:-1], boundaries[1:])
    ]


def summarize_state_sequence(states: np.ndarray, n_states: int) -> dict[str, object]:
    """计算占比、切换率、熵、驻留代理及转移计数。"""
    values = np.asarray(states, dtype=np.int64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("states 必须是一维非空数组")
    if values.min() < 0 or values.max() >= n_states:
        raise ValueError("states 含超出 n_states 的标签")

    counts = np.bincount(values, minlength=n_states)
    occupancy = counts / values.size
    switch_count = int(np.sum(values[1:] != values[:-1]))
    switch_rate = switch_count / max(values.size - 1, 1)
    nonzero = occupancy[occupancy > 0]
    entropy = float(-np.sum(nonzero * np.log(nonzero)))
    normalized_entropy = entropy / np.log(n_states) if n_states > 1 else 0.0

    runs = _run_lengths(values)
    dwell_windows = np.zeros(n_states, dtype=np.float64)
    for state in range(n_states):
        lengths = [length for run_state, length in runs if run_state == state]
        dwell_windows[state] = float(np.mean(lengths)) if lengths else 0.0

    transitions = np.zeros((n_states, n_states), dtype=np.int64)
    for current, following in zip(values[:-1], values[1:]):
        transitions[current, following] += 1

    return {
        "occupancy": occupancy,
        "switch_count": switch_count,
        "switch_rate": float(switch_rate),
        "entropy": float(normalized_entropy),
        "dwell_windows": dwell_windows,
        "transition_counts": transitions,
    }
