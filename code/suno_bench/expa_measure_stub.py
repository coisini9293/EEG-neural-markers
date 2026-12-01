"""Load a mono 48 kHz array with the same rule as the frozen pipeline (mean of channels, resample if needed)."""
from __future__ import annotations

from pathlib import Path

from _paths import ensure_paths

ensure_paths()

from expa_measure import load_mono  # noqa: E402


def load_audio(path: Path):
    a = load_mono(path)
    return a["mono"], a["sr"]
