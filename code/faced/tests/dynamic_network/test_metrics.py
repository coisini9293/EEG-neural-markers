"""状态指标与统计校正单元测试。"""

import numpy as np
import pytest

from dynamic_network.metrics import summarize_state_sequence
from dynamic_network.statistics import holm_adjust


@pytest.mark.unit
def test_state_metrics_are_trial_local() -> None:
    """状态占比、切换与驻留代理应按输入序列独立计算。"""
    summary = summarize_state_sequence(np.asarray([0, 0, 1, 1, 0]), 2)
    np.testing.assert_allclose(summary["occupancy"], [0.6, 0.4])
    assert summary["switch_count"] == 2
    assert summary["switch_rate"] == 0.5
    np.testing.assert_allclose(summary["dwell_windows"], [1.5, 2.0])
    assert int(np.asarray(summary["transition_counts"]).sum()) == 4


@pytest.mark.unit
def test_holm_adjustment_preserves_input_order() -> None:
    """Holm 校正结果应与输入检验一一对应。"""
    adjusted = holm_adjust([0.03, 0.001, 0.02])
    np.testing.assert_allclose(adjusted, [0.04, 0.003, 0.04])
