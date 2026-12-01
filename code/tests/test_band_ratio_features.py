"""全量频带比值特征的单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from analysis.band_ratio_features import (
    FEATURE_NAMES,
    features_from_powers,
    powers_from_welch,
)


@pytest.mark.unit
def test_feature_count_and_inverse_ratios() -> None:
    powers = {
        "delta": 1.0,
        "theta": 2.0,
        "alpha": 4.0,
        "beta": 8.0,
        "gamma": 16.0,
    }
    features = features_from_powers(powers)
    assert len(FEATURE_NAMES) == 30
    assert set(features) == set(FEATURE_NAMES)
    assert features["beta_over_alpha"] == pytest.approx(2.0)
    assert features["alpha_over_beta"] == pytest.approx(0.5)
    assert features["log_alpha"] == pytest.approx(np.log10(4.0))


@pytest.mark.unit
def test_welch_powers_positive() -> None:
    rng = np.random.default_rng(0)
    data = rng.normal(size=(250 * 30, 8))
    powers = powers_from_welch(data, fs=250.0)
    assert set(powers) == {"delta", "theta", "alpha", "beta", "gamma"}
    assert all(value > 0 for value in powers.values())
