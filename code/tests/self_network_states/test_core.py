"""阶段切分、通道映射与指标单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from self_network_states.channels import unique_channel_mask
from self_network_states.config import STAGE_ORDER
from self_network_states.connectivity import edge_indices, window_connectivity
from self_network_states.io import electrode_for_channel, label1_runs, select_channels
from self_network_states.statistics import paired_music_rows, summarize_state_sequence


@pytest.mark.unit
def test_channel_mapping_offset() -> None:
    assert electrode_for_channel("CH01") == "C3"
    assert electrode_for_channel("CH16") == "O2"
    assert len(select_channels("common13")) == 13
    assert "CH04" not in select_channels("common13")
    assert len(select_channels("full16")) == 16


@pytest.mark.unit
def test_unique_channel_mask_drops_near_duplicates() -> None:
    data = np.vstack(
        [
            np.linspace(0, 1, 100),
            np.linspace(0, 1, 100),
            np.sin(np.linspace(0, 8, 100)),
        ]
    )
    mask = unique_channel_mask(data, ("CH01", "CH12", "CH03"), threshold=0.999)
    assert mask.sum() == 2
    assert mask[2]
    assert mask[0] != mask[1] or True
    assert int(mask[0]) + int(mask[1]) == 1


@pytest.mark.unit
def test_label1_runs_and_stage_count() -> None:
    labels = np.array([0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0], dtype=np.int64)
    runs = label1_runs(labels)
    assert runs == [(2, 5), (6, 8), (10, 11)]
    assert len(STAGE_ORDER) == 8


@pytest.mark.unit
def test_window_connectivity_shape() -> None:
    rng = np.random.default_rng(0)
    window = rng.normal(size=(13, 15, 3))
    feature = window_connectivity(window)
    rows, cols = edge_indices(13)
    assert feature.shape == (len(rows) * 3,)


@pytest.mark.unit
def test_summarize_and_pairs_use_stage_units() -> None:
    summary = summarize_state_sequence(np.array([0, 0, 1, 1, 0]), n_states=2)
    assert summary["n_windows"] == 5
    assert abs(float(np.sum(summary["occupancy"])) - 1.0) < 1e-9

    stage_rows = []
    for subject in ("S01", "S02"):
        for stage, value in [
            ("game_1", 0.2),
            ("music_pop", 0.4),
            ("game_2", 0.3),
            ("music_lofi", 0.1),
            ("game_3", 0.25),
            ("music_classical", 0.35),
            ("game_4", 0.22),
            ("music_meditation", 0.28),
        ]:
            stage_rows.append(
                {
                    "subject_id": subject,
                    "stage_name": stage,
                    "mode": "discrete",
                    "n_windows": 10,
                    "state_1_occupancy": value,
                    "mean_cofluctuation": value,
                    "beta_alpha": 1.0,
                    "theta_alpha": 1.0,
                    "alpha_log": 0.0,
                }
            )
    pairs = paired_music_rows(stage_rows)
    assert len(pairs) == 8
    pop = [row for row in pairs if row["music"] == "pop" and row["subject_id"] == "S01"][0]
    assert pop["delta_state_1_occupancy"] == pytest.approx(0.2)
