"""共波动网络提取单元测试。"""

import numpy as np
import pytest

from dynamic_network.connectivity import (
    ConnectivityConfig,
    extract_window_features,
    window_starts,
)


@pytest.mark.unit
def test_windows_never_cross_video_boundaries() -> None:
    """每个窗口必须完整位于单个 30 秒视频内。"""
    starts = window_starts(30, 15, 1)
    assert starts.tolist() == list(range(16))
    assert int(starts[-1] + 15) == 30


@pytest.mark.unit
def test_feature_shape_uses_upper_triangle_per_band() -> None:
    """输出维数应等于频带数乘以上三角边数。"""
    rng = np.random.default_rng(7)
    cube = rng.normal(size=(2, 6, 30, 5))
    config = ConnectivityConfig(
        window_seconds=15,
        n_channels=6,
        band_indices=(1, 2, 3),
    )
    features, metadata = extract_window_features(cube, config)
    assert features.shape == (32, 45)
    assert len(metadata) == 32
    assert np.isfinite(features).all()
