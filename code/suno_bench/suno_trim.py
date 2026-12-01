"""Trimming of Suno songs to 60.0 +/- 0.5 s (spec V2.1, clause 3).

Rule (PROPOSAL, to be frozen after the probe batch):
- shorter than 59.5 s -> duration failure; never looped or padded;
- 59.5 .. 60.5 s      -> kept as returned;
- longer than 60.5 s  -> cut on the bar grid: start at the first detected beat, length = a
  whole number of bars (4 beats) at the measured tempo, chosen as close to 60.0 s as possible
  (60 s is exactly 15 bars at 60 BPM and 20 bars at 80 BPM). If no whole-bar length falls
  within 60.0 +/- 0.5 s the cut is exactly 60.0 s and is flagged ``ends_on_grid=False``.
  No fade, no loop, no splice.

Exception (user decision 2026-12-01, ``allow_loop=True``): a song shorter than 59.5 s may be looped from
its first beat over whole bars up to exactly 60.0 s (``status="looped"``, repeat count recorded). The
default stays the spec rule above; the exception is switched on per job, never silently.

Every cut records start, end, bar length, bar count, whether a 4-bar phrase is cut in the
middle, and the repetition count (always 0).
"""
from __future__ import annotations

from typing import Any

import numpy as np

TARGET_SEC = 60.0
TOL_SEC = 0.5
BEATS_PER_BAR = 4
BARS_PER_PHRASE = 4


MIN_LOOP_BARS = 4  # a loop unit shorter than this is not a musical unit


def loop_window(duration_sec: float, beat_times: np.ndarray, grid_bpm: float) -> dict[str, Any]:
    """User decision 2026-12-01: song length may be fixed by looping, not only by trimming.

    The unit runs from the first beat over a whole number of bars (so the tempo does not change at the
    seam); the unit is repeated and the result is cropped to exactly 60.0 s. No fade, no crossfade.
    The repeat count is recorded so a listener can see how much of the 60 s is repeated material.
    """
    beats = np.asarray(beat_times, dtype=np.float64)
    first_beat = float(beats[0]) if beats.size else 0.0
    bar = BEATS_PER_BAR * 60.0 / float(grid_bpm)
    n_bars = int((duration_sec - first_beat) // bar)
    if n_bars < MIN_LOOP_BARS:
        return {"status": "insufficient_after_first_beat", "source_duration_sec": duration_sec, "start_sec": 0.0, "end_sec": duration_sec}
    unit = n_bars * bar
    return {
        "status": "looped",
        "source_duration_sec": duration_sec,
        "start_sec": first_beat,
        "end_sec": first_beat + unit,
        "unit_sec": unit,
        "length_sec": TARGET_SEC,
        "grid_bpm": float(grid_bpm),
        "bar_len_sec": bar,
        "n_bars": n_bars,
        "ends_on_grid": False,
        "phrase_truncated": bool(n_bars % BARS_PER_PHRASE != 0),
        "repeat_count": int(np.ceil(TARGET_SEC / unit)) - 1,
    }


def trim_window(duration_sec: float, beat_times: np.ndarray, grid_bpm: float, allow_loop: bool = False) -> dict[str, Any]:
    """Decide the cut window. Pure function (no audio) so it can be tested exactly.

    ``status`` is one of: too_short, kept, trimmed, looped, insufficient_after_first_beat.
    ``allow_loop`` switches the short-song branch from "fail" (spec clause 17) to "loop" (user decision).
    """
    lo, hi = TARGET_SEC - TOL_SEC, TARGET_SEC + TOL_SEC
    if duration_sec < lo and allow_loop:
        return loop_window(duration_sec, beat_times, grid_bpm)
    if duration_sec < lo:
        return {
            "status": "too_short",
            "source_duration_sec": duration_sec,
            "start_sec": 0.0,
            "end_sec": duration_sec,
        }
    if duration_sec <= hi:
        return {
            "status": "kept",
            "source_duration_sec": duration_sec,
            "start_sec": 0.0,
            "end_sec": duration_sec,
            "repeat_count": 0,
            "phrase_truncated": False,
            "ends_on_grid": None,
        }

    beats = np.asarray(beat_times, dtype=np.float64)
    first_beat = float(beats[0]) if beats.size else 0.0
    bar = BEATS_PER_BAR * 60.0 / float(grid_bpm)
    n_bars = max(1, int(round(TARGET_SEC / bar)))
    length = n_bars * bar
    on_grid = abs(length - TARGET_SEC) <= TOL_SEC
    if not on_grid:
        length = TARGET_SEC

    start = first_beat
    start_is_first_beat = beats.size > 0
    if start + length > duration_sec + 1e-9:
        start = 0.0  # not enough material after the first beat; start at the file head and say so
        start_is_first_beat = False
        if start + length > duration_sec + 1e-9:
            return {
                "status": "insufficient_after_first_beat",
                "source_duration_sec": duration_sec,
                "start_sec": 0.0,
                "end_sec": duration_sec,
            }
    return {
        "status": "trimmed",
        "source_duration_sec": duration_sec,
        "start_sec": start,
        "end_sec": start + length,
        "length_sec": length,
        "start_is_first_beat": bool(start_is_first_beat),
        "grid_bpm": float(grid_bpm),
        "bar_len_sec": bar,
        "n_bars": n_bars if on_grid else None,
        "ends_on_grid": bool(on_grid),
        # a 4-bar phrase is cut mid-way unless the cut is a whole number of phrases
        "phrase_truncated": bool((not on_grid) or (n_bars % BARS_PER_PHRASE != 0)),
        "repeat_count": 0,
    }


def cut(y: np.ndarray, sr: int, window: dict[str, Any]) -> np.ndarray:
    """Cut the samples named by a ``trimmed`` or ``kept`` window."""
    if window["status"] == "kept":
        return y
    if window["status"] == "looped":
        i0 = int(round(window["start_sec"] * sr))
        i1 = i0 + int(round(window["unit_sec"] * sr))
        unit = y[i0:i1]
        n_out = int(round(window["length_sec"] * sr))
        reps = int(np.ceil(n_out / len(unit)))
        return np.tile(unit, reps)[:n_out]
    if window["status"] != "trimmed":
        raise ValueError(f"cannot cut with status {window['status']!r}")
    i0 = int(round(window["start_sec"] * sr))
    i1 = i0 + int(round(window["length_sec"] * sr))
    return y[i0:i1]
