"""Time-only D1/D2 volume envelopes and a single overall LUFS gain (no compressor)."""

from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np

from expa_constants import (
    ENVELOPE_PERIOD_SEC,
    ENVELOPE_PHASE_RAD,
    P90_P10_GAIN_CHANGE_LIMIT_DB,
)
from expa_measure import (
    apply_constant_gain_db,
    frame_rms_db,
    integrated_lufs,
    measure_array,
    p90_p10,
    peak_dbfs,
    write_wav_mono,
)


def sine_envelope_db(n: int, sr: int, depth_db: float, period_sec: float = ENVELOPE_PERIOD_SEC, phase: float = ENVELOPE_PHASE_RAD) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / float(sr)
    return depth_db * np.sin(2.0 * np.pi * t / period_sec + phase)


def apply_envelope(y: np.ndarray, sr: int, depth_db: float, period_sec: float = ENVELOPE_PERIOD_SEC, phase: float = ENVELOPE_PHASE_RAD) -> tuple[np.ndarray, np.ndarray]:
    env_db = sine_envelope_db(y.size, sr, depth_db, period_sec, phase)
    gained = y * (10.0 ** (env_db / 20.0))
    return gained, env_db


def loudness_align(y: np.ndarray, sr: int, target_lufs: float, p90_change_limit: float = P90_P10_GAIN_CHANGE_LIMIT_DB) -> dict[str, Any]:
    """One overall gain to a target integrated LUFS. No compressor/limiter.

    If the required gain would clip above 0 dBFS, or if P90-P10 changes by more
    than the frozen limit, the attempt is void (lufs_out_of_band).
    """
    # Gain-change check uses ALL frames (no silence floor). A constant gain must
    # leave all-frame P90-P10 almost unchanged; a floor would make quieter
    # frames drop out after a negative gain and falsely fail the 0.2 dB rule.
    levels_before = p90_p10(frame_rms_db(y, sr), silence_floor_dbfs=float('-inf'))
    lufs_before = integrated_lufs(y, sr)
    peak_before = peak_dbfs(y)
    if not np.isfinite(lufs_before):
        return {
            "ok": False,
            "reason": "lufs_unmeasurable",
            "audio": y,
            "gain_db": 0.0,
            "lufs_before": lufs_before,
            "lufs_after": lufs_before,
            "p90_p10_before": levels_before["p90_p10"],
            "p90_p10_after": levels_before["p90_p10"],
            "p90_p10_change": 0.0,
            "would_clip": False,
        }
    gain_db = float(target_lufs - lufs_before)
    y2 = apply_constant_gain_db(y, gain_db)
    peak_after = peak_dbfs(y2)
    would_clip = bool(np.isfinite(peak_after) and peak_after > 0.0)
    levels_after = p90_p10(frame_rms_db(y2, sr), silence_floor_dbfs=float('-inf'))
    change = abs(levels_after["p90_p10"] - levels_before["p90_p10"])
    lufs_after = integrated_lufs(y2, sr)
    ok = (not would_clip) and (change <= p90_change_limit) and np.isfinite(lufs_after)
    return {
        "ok": ok,
        "reason": None if ok else ("would_clip" if would_clip else "p90_changed_or_lufs_bad"),
        "audio": y2,
        "gain_db": gain_db,
        "lufs_before": lufs_before,
        "lufs_after": lufs_after,
        "peak_before_dbfs": peak_before,
        "peak_after_dbfs": peak_after,
        "p90_p10_before": levels_before["p90_p10"],
        "p90_p10_after": levels_after["p90_p10"],
        "p90_p10_change": change,
        "would_clip": would_clip,
    }


def render_d_and_lufs(
    y_master: np.ndarray,
    sr: int,
    d_label: str,
    depth_db: float,
    target_lufs: Optional[float],
    target_bpm: float,
    out_path,
    period_sec: float = ENVELOPE_PERIOD_SEC,
    phase: float = ENVELOPE_PHASE_RAD,
    p90_change_limit: float = P90_P10_GAIN_CHANGE_LIMIT_DB,
    apply_lufs: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    y_env, env_db = apply_envelope(y_master, sr, depth_db, period_sec, phase)
    lufs_pre_gain = integrated_lufs(y_env, sr)
    meas_pre_gain = measure_array(y_env, sr, target_bpm=target_bpm)
    if apply_lufs and target_lufs is not None:
        aligned = loudness_align(y_env, sr, target_lufs, p90_change_limit)
        y_final = aligned["audio"]
        lufs_info = {k: v for k, v in aligned.items() if k != "audio"}
    else:
        y_final = y_env
        lufs_info = {
            "ok": True,
            "reason": "lufs_not_applied",
            "gain_db": 0.0,
            "lufs_before": lufs_pre_gain,
            "lufs_after": lufs_pre_gain,
            "p90_p10_before": meas_pre_gain["p90_p10"],
            "p90_p10_after": meas_pre_gain["p90_p10"],
            "p90_p10_change": 0.0,
            "would_clip": False,
            "peak_before_dbfs": meas_pre_gain["peak_dbfs"],
            "peak_after_dbfs": meas_pre_gain["peak_dbfs"],
        }
    meas_final = measure_array(y_final, sr, target_bpm=target_bpm)
    if out_path is not None:
        write_wav_mono(out_path, y_final, sr)
    post_wall = time.perf_counter() - t0
    return {
        "d_label": d_label,
        "d_path": "envelope",
        "depth_db": depth_db,
        "period_sec": period_sec,
        "phase_rad": phase,
        "envelope_kind": "time_only_sine",
        "env_db_min": float(np.min(env_db)),
        "env_db_max": float(np.max(env_db)),
        "lufs": lufs_info,
        "meas_pre_gain": {k: v for k, v in meas_pre_gain.items() if k not in {"mono", "_beat_times"}},
        "meas_final": {k: v for k, v in meas_final.items() if k not in {"mono", "_beat_times"}},
        "out_path": str(out_path) if out_path is not None else None,
        "post_wall_time_sec": post_wall,
    }
