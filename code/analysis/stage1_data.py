"""自采实验1（阶段一）数据清单：仅两份 Useful Results。

S01: eeg_filtered_20260723_151742.csv
S02: eeg_filtered_20260725_100920.csv
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

PROJECT_ROOT: Final = Path(__file__).resolve().parents[2]
USEFUL_DIR: Final = PROJECT_ROOT / "data" / "stage1"

STAGE1_FILES: Final = (
    ("S01", USEFUL_DIR / "eeg_filtered_20260723_151742.csv"),
    ("S02", USEFUL_DIR / "eeg_filtered_20260725_100920.csv"),
)
STAGE1_SUBJECTS: Final = tuple(sid for sid, _ in STAGE1_FILES)
STAGE1_MUSIC: Final = ("pop", "lofi", "classical", "meditation")
STAGE1_MUSIC_CN: Final = {
    "pop": "Pop",
    "lofi": "Lofi",
    "classical": "古典钢琴",
    "meditation": "冥想",
}
STAGE1_CHANNELS: Final = (
    "CH03",
    "CH02",
    "CH09",
    "CH15",
    "CH08",
    "CH10",
    "CH07",
    "CH16",
)
FS: Final = 250
WINDOW_SAMPLES: Final = FS * 30
