"""不可变分析配置。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


STAGE_ORDER: tuple[str, ...] = (
    "game_1",
    "music_pop",
    "game_2",
    "music_lofi",
    "game_3",
    "music_classical",
    "game_4",
    "music_meditation",
)

STAGE_CN: dict[str, str] = {
    "game_1": "游戏诱发1",
    "music_pop": "Pop音乐",
    "game_2": "游戏诱发2",
    "music_lofi": "Lofi音乐",
    "game_3": "游戏诱发3",
    "music_classical": "古典钢琴",
    "game_4": "游戏诱发4",
    "music_meditation": "冥想音乐",
}

MUSIC_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("pop", "game_1", "music_pop"),
    ("lofi", "game_2", "music_lofi"),
    ("classical", "game_3", "music_classical"),
    ("meditation", "game_4", "music_meditation"),
)

MUSIC_CN: dict[str, str] = {
    "pop": "Pop",
    "lofi": "Lofi",
    "classical": "古典钢琴",
    "meditation": "冥想",
}

# CSV CH01 = 图中 CH0
CHANNEL_MONTAGES: tuple[tuple[str, str], ...] = (
    ("CH01", "C3"),
    ("CH02", "C4"),
    ("CH03", "Cz"),
    ("CH04", "FC3"),
    ("CH05", "FC4"),
    ("CH06", "CP3"),
    ("CH07", "CP4"),
    ("CH08", "FCz"),
    ("CH09", "CPz"),
    ("CH10", "Fz"),
    ("CH11", "P3"),
    ("CH12", "Pz"),
    ("CH13", "P4"),
    ("CH14", "O1"),
    ("CH15", "Oz"),
    ("CH16", "O2"),
)

# 0720 中 CH01/04/05/06 完全重复；主分析保留 C3，剔除其余三者
DUPLICATE_DROP_CHANNELS: tuple[str, ...] = ("CH04", "CH05", "CH06")

# 阶段内近重复通道裁剪时的保留优先级（越靠前越优先保留）
CHANNEL_KEEP_PRIORITY: tuple[str, ...] = (
    "CH03",  # Cz
    "CH02",  # C4
    "CH09",  # CPz
    "CH15",  # Oz
    "CH08",  # FCz
    "CH10",  # Fz
    "CH07",  # CP4
    "CH16",  # O2
    "CH13",  # P4
    "CH11",  # P3
    "CH14",  # O1
    "CH12",  # Pz
    "CH01",  # C3（最常卷入塌缩）
    "CH04",
    "CH05",
    "CH06",
)

SUBJECT_FILES: tuple[tuple[str, str], ...] = (
    ("S01", "eeg_filtered_20260720_155723.csv"),
    ("S02", "eeg_filtered_20260723_151742.csv"),
    ("S03", "eeg_filtered_20260725_100920.csv"),
    ("S04", "eeg_filtered_20260725_142309.csv"),
)


@dataclass(frozen=True)
class AnalysisConfig:
    """主分析与敏感性分析共用参数。"""

    sample_rate: int = 250
    edge_trim_seconds: float = 5.0
    de_window_seconds: int = 1
    network_window_seconds: int = 15
    network_stride_seconds: int = 5
    band_names: tuple[str, ...] = ("theta", "alpha", "beta")
    band_limits_hz: tuple[tuple[float, float], ...] = (
        (4.0, 8.0),
        (8.0, 13.0),
        (13.0, 30.0),
    )
    filter_band_hz: tuple[float, float] = (1.0, 40.0)
    notch_hz: float = 50.0
    n_states: int = 2
    seed: int = 7
    stability_seeds: tuple[int, ...] = (7, 11, 19, 23, 29)
    min_centroid_correlation: float = 0.70
    min_occupancy_stability: float = 0.80
    min_stage_seconds_after_trim: float = 30.0
    min_unique_channels: int = 8
    channel_corr_threshold: float = 0.999
    channel_retention_fraction: float = 0.5
    rail_adc: float = 8_388_607.0
    data_dir: Path = field(default_factory=lambda: Path("data/stage1"))
    output_root: Path = field(
        default_factory=lambda: Path("results/self_network_states")
    )

    @property
    def samples_per_second(self) -> int:
        return self.sample_rate

    @property
    def edge_trim_samples(self) -> int:
        return int(round(self.edge_trim_seconds * self.sample_rate))
