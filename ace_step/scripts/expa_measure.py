"""Measurement pipeline for Experiment A (ITU-R BS.1770 LUFS, P90-P10, BPM, drift)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf

from expa_constants import (
    ACTIVE_RMS_DBFS_START,
    HALF_DOUBLE_REL_TOL,
    P90_HOP_SEC,
    P90_WIN_SEC,
    PYIN_FMAX_HZ,
    PYIN_FMIN_HZ,
    SCRIPT_VERSION,
    SILENCE_FLOOR_DBFS,
    TARGET_SR,
)

try:
    import librosa
except ImportError as exc:  # pragma: no cover
    raise SystemExit("librosa is required in the measure interpreter") from exc

try:
    import pyloudnorm as pyln
except ImportError as exc:  # pragma: no cover
    raise SystemExit("pyloudnorm is required in the measure interpreter") from exc

try:
    import soxr
    HAS_SOXR = True
except Exception:
    HAS_SOXR = False
    soxr = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def script_hash() -> str:
    return sha256_file(Path(__file__).resolve())


def db_from_amp(x: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(x), floor))


def peak_dbfs(y: np.ndarray) -> float:
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak <= 0:
        return float("-inf")
    return 20.0 * np.log10(peak)


def resample_if_needed(y: np.ndarray, sr: int, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int, str]:
    if sr == target_sr:
        return y.astype(np.float64, copy=False), sr, "none_sr_matched"
    if HAS_SOXR:
        y2 = soxr.resample(y, sr, target_sr, quality="HQ")
        return np.asarray(y2, dtype=np.float64), target_sr, "soxr_hq"
    y2 = librosa.resample(y, orig_sr=sr, target_sr=target_sr, res_type="polyphase")
    return np.asarray(y2, dtype=np.float64), target_sr, "librosa_polyphase"


def load_mono(path: Path, target_sr: int = TARGET_SR) -> dict[str, Any]:
    y, sr = sf.read(str(path), always_2d=True, dtype="float64")
    n_channels = int(y.shape[1])
    mono = np.mean(y, axis=1)
    duration = float(mono.shape[0] / sr)
    mono, sr2, algo = resample_if_needed(mono, int(sr), target_sr)
    duration2 = float(mono.shape[0] / sr2)
    return {
        "mono": mono,
        "sr": sr2,
        "duration_sec": duration2,
        "source_duration_sec": duration,
        "source_sr": int(sr),
        "n_channels_source": n_channels,
        "resample_algo": algo,
    }


def write_wav_mono(path: Path, y: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(y, -1.0, 1.0)
    sf.write(str(path), clipped.astype(np.float32), sr, subtype="PCM_16")


def frame_rms_db(y: np.ndarray, sr: int, win_sec: float = P90_WIN_SEC, hop_sec: float = P90_HOP_SEC) -> np.ndarray:
    win = max(1, int(round(win_sec * sr)))
    hop = max(1, int(round(hop_sec * sr)))
    if y.size < win:
        rms = np.sqrt(np.mean(y * y)) if y.size else 0.0
        return db_from_amp(np.array([rms], dtype=np.float64))
    n_frames = 1 + (y.size - win) // hop
    frames = np.lib.stride_tricks.as_strided(
        y,
        shape=(n_frames, win),
        strides=(y.strides[0] * hop, y.strides[0]),
        writeable=False,
    )
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    return db_from_amp(rms)


def p90_p10(level_db: np.ndarray, silence_floor_dbfs: float = SILENCE_FLOOR_DBFS) -> dict[str, float]:
    if level_db.size == 0:
        return {"p90": float("nan"), "p10": float("nan"), "p90_p10": float("nan"), "n_frames": 0, "n_used": 0}
    used = level_db[level_db >= silence_floor_dbfs]
    if used.size < 2:
        used = level_db
    p90 = float(np.percentile(used, 90))
    p10 = float(np.percentile(used, 10))
    return {
        "p90": p90,
        "p10": p10,
        "p90_p10": p90 - p10,
        "n_frames": int(level_db.size),
        "n_used": int(used.size),
    }


def integrated_lufs(y: np.ndarray, sr: int) -> float:
    if y.size == 0 or float(np.max(np.abs(y))) <= 1e-12:
        return float("-inf")
    meter = pyln.Meter(sr)  # ITU-R BS.1770
    try:
        val = float(meter.integrated_loudness(y))
    except Exception:
        return float("nan")
    return val


def apply_constant_gain_db(y: np.ndarray, gain_db: float) -> np.ndarray:
    return y * (10.0 ** (gain_db / 20.0))


def estimate_bpm(y: np.ndarray, sr: int) -> dict[str, Any]:
    hop = 512
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop, units="time")
    tempo = float(np.atleast_1d(tempo)[0])
    beats = np.asarray(beats, dtype=np.float64)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempos = librosa.feature.rhythm.tempo(onset_envelope=onset_env, sr=sr, hop_length=hop, aggregate=None)
    tempos = np.asarray(tempos, dtype=np.float64)
    tempo_agg = float(librosa.feature.rhythm.tempo(onset_envelope=onset_env, sr=sr, hop_length=hop)[0])
    intervals = np.diff(beats) if beats.size >= 3 else np.array([], dtype=np.float64)
    if intervals.size:
        cv = float(np.std(intervals, ddof=1) / np.mean(intervals)) if intervals.size > 1 else 0.0
        median_ioi = float(np.median(intervals))
        bpm_from_beats = 60.0 / median_ioi if median_ioi > 0 else float("nan")
    else:
        cv = float("nan")
        bpm_from_beats = float("nan")
    return {
        "bpm_beat_track": tempo,
        "bpm_onset_agg": tempo_agg,
        "bpm_from_beat_intervals": bpm_from_beats,
        "bpm": tempo,
        "n_beats": int(beats.size),
        "beat_times": beats,
        "beat_interval_cv": cv,
    }


def classify_half_double(measured_bpm: float, target_bpm: float, rel_tol: float = HALF_DOUBLE_REL_TOL) -> str:
    if not np.isfinite(measured_bpm) or measured_bpm <= 0:
        return "unmeasurable"
    candidates = [
        ("on_target", 1.0),
        ("half", 0.5),
        ("double", 2.0),
        ("third", 1.0 / 3.0),
        ("triple", 3.0),
    ]
    best_label, best_err = "other", 1e9
    for label, factor in candidates:
        err = abs(measured_bpm - target_bpm * factor) / (target_bpm * factor)
        if err < best_err:
            best_err, best_label = err, label
    if best_err <= rel_tol:
        return best_label
    return "other"


def onset_features(y: np.ndarray, sr: int, beat_times: np.ndarray, bpm: float) -> dict[str, Any]:
    onset_times = librosa.onset.onset_detect(y=y, sr=sr, units="time")
    onset_times = np.asarray(onset_times, dtype=np.float64)
    n = int(onset_times.size)
    duration = y.size / sr if sr else 0.0
    onsets_per_sec = n / duration if duration > 0 else float("nan")
    beat_dur = 60.0 / bpm if bpm and np.isfinite(bpm) and bpm > 0 else float("nan")
    onsets_per_beat = (onsets_per_sec * beat_dur) if np.isfinite(beat_dur) else float("nan")

    # Main rhythm-regularity candidate A: median |onset - nearest beat| in ms
    if n == 0 or beat_times.size == 0:
        median_dev_ms = "missing"
        syncopation = "missing"
    else:
        diffs = []
        offbeat = 0
        half = beat_dur / 2.0 if np.isfinite(beat_dur) else float("nan")
        for t in onset_times:
            d = float(np.min(np.abs(beat_times - t)))
            diffs.append(d)
            if np.isfinite(half) and half > 0:
                # distance to nearest half-beat (off-beat eighth) vs downbeat
                # syncopation-ish: closer to mid-beat than to beat
                mid_grid = beat_times[:-1] + np.diff(beat_times) / 2.0 if beat_times.size >= 2 else np.array([])
                if mid_grid.size:
                    d_mid = float(np.min(np.abs(mid_grid - t)))
                    if d_mid + 1e-9 < d:
                        offbeat += 1
        median_dev_ms = float(np.median(diffs) * 1000.0)
        syncopation = float(offbeat / n)

    # Percussive onset ratio via HPSS
    try:
        y_harm, y_perc = librosa.effects.hpss(y)
        perc_onsets = librosa.onset.onset_detect(y=y_perc, sr=sr, units="time")
        n_perc = int(np.asarray(perc_onsets).size)
        perc_ratio = (n_perc / n) if n > 0 else "missing"
    except Exception:
        perc_ratio = "missing"

    return {
        "n_onsets": n,
        "onsets_per_sec": onsets_per_sec,
        "onsets_per_beat": onsets_per_beat,
        "onset_to_beat_median_ms": median_dev_ms,
        "syncopation_score": syncopation,
        "percussion_ratio": perc_ratio,
    }


def spectral_and_pitch(y: np.ndarray, sr: int, active_dbfs: float = ACTIVE_RMS_DBFS_START) -> dict[str, Any]:
    hop = 512
    win = 2048
    rms = librosa.feature.rms(y=y, frame_length=win, hop_length=hop)[0]
    rms_db = db_from_amp(rms)
    active = rms_db >= active_dbfs
    cent = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=win, hop_length=hop)[0]
    if np.any(active):
        vals = cent[active]
        centroid = {
            "median": float(np.median(vals)),
            "p25": float(np.percentile(vals, 25)),
            "p75": float(np.percentile(vals, 75)),
            "n_active_frames": int(np.sum(active)),
        }
    else:
        centroid = {"median": float("nan"), "p25": float("nan"), "p75": float("nan"), "n_active_frames": 0}

    # pyin pitch; write missing on failure, never 0 as a fill
    try:
        f0, voiced_flag, _ = librosa.pyin(
            y,
            fmin=PYIN_FMIN_HZ,
            fmax=PYIN_FMAX_HZ,
            sr=sr,
            hop_length=hop,
        )
        f0 = np.asarray(f0, dtype=np.float64)
        if f0.size == active.size:
            pick = active & np.isfinite(f0)
        else:
            pick = np.isfinite(f0)
        if np.any(pick):
            register_hz = float(np.median(f0[pick]))
        else:
            register_hz = "missing"
    except Exception:
        register_hz = "missing"

    return {"centroid": centroid, "register_hz": register_hz, "active_dbfs": active_dbfs}


# Krumhansl-Kessler key profiles
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
_PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def estimate_key(y: np.ndarray, sr: int) -> dict[str, Any]:
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)
    if np.linalg.norm(chroma_mean) == 0:
        return {"key_estimate": "missing", "key_match": False, "key_score": float("nan")}
    chroma_mean = chroma_mean / np.linalg.norm(chroma_mean)
    best_name, best_score = "missing", -1e9
    for i in range(12):
        maj = np.roll(_MAJOR, i)
        mi = np.roll(_MINOR, i)
        maj = maj / np.linalg.norm(maj)
        mi = mi / np.linalg.norm(mi)
        s_maj = float(np.dot(chroma_mean, maj))
        s_mi = float(np.dot(chroma_mean, mi))
        name_maj = f"{_PITCH_NAMES[i]} major"
        name_mi = f"{_PITCH_NAMES[i]} minor"
        if s_maj > best_score:
            best_score, best_name = s_maj, name_maj
        if s_mi > best_score:
            best_score, best_name = s_mi, name_mi
    requested = "A minor"
    return {
        "key_estimate": best_name,
        "key_match": best_name.lower() == requested.lower(),
        "key_score": best_score,
    }


def envelope_slope_db_per_s(level_db: np.ndarray, hop_sec: float) -> dict[str, float]:
    if level_db.size < 2:
        return {"mean_abs_slope_db_s": float("nan"), "p90_abs_slope_db_s": float("nan")}
    d = np.diff(level_db) / hop_sec
    return {
        "mean_abs_slope_db_s": float(np.mean(np.abs(d))),
        "p90_abs_slope_db_s": float(np.percentile(np.abs(d), 90)),
    }


def measure_array(y: np.ndarray, sr: int, target_bpm: Optional[float] = None, active_dbfs: float = ACTIVE_RMS_DBFS_START) -> dict[str, Any]:
    duration = float(y.size / sr) if sr else 0.0
    levels = frame_rms_db(y, sr)
    dyn = p90_p10(levels)
    slope = envelope_slope_db_per_s(levels, P90_HOP_SEC)
    lufs = integrated_lufs(y, sr)
    bpm_info = estimate_bpm(y, sr)
    bpm = float(bpm_info["bpm"])
    half_double = classify_half_double(bpm, target_bpm) if target_bpm else "n/a"
    onset = onset_features(y, sr, bpm_info["beat_times"], bpm)
    tone = spectral_and_pitch(y, sr, active_dbfs=active_dbfs)
    key = estimate_key(y, sr)
    # do not keep long beat arrays in the saved record
    beat_times = bpm_info.pop("beat_times")
    rec = {
        "duration_sec": duration,
        "sample_rate": int(sr),
        "peak_dbfs": peak_dbfs(y),
        "lufs_integrated": lufs,
        "p90": dyn["p90"],
        "p10": dyn["p10"],
        "p90_p10": dyn["p90_p10"],
        "p90_n_frames": dyn["n_frames"],
        "p90_n_used": dyn["n_used"],
        "envelope_slope": slope,
        "bpm": bpm,
        "bpm_detail": {k: bpm_info[k] for k in bpm_info},
        "half_or_double_screen": half_double,
        "beat_interval_cv": bpm_info["beat_interval_cv"],
        "n_beats": bpm_info["n_beats"],
        "onsets_per_sec": onset["onsets_per_sec"],
        "onsets_per_beat": onset["onsets_per_beat"],
        "n_onsets": onset["n_onsets"],
        "onset_to_beat_median_ms": onset["onset_to_beat_median_ms"],
        "syncopation_score": onset["syncopation_score"],
        "percussion_ratio": onset["percussion_ratio"],
        "centroid_median": tone["centroid"]["median"],
        "centroid_p25": tone["centroid"]["p25"],
        "centroid_p75": tone["centroid"]["p75"],
        "centroid_n_active_frames": tone["centroid"]["n_active_frames"],
        "register_hz": tone["register_hz"],
        "active_dbfs": tone["active_dbfs"],
        "key_estimate": key["key_estimate"],
        "key_match": key["key_match"],
        "script_version": SCRIPT_VERSION,
        "script_sha256": script_hash(),
        "p90_win_sec": P90_WIN_SEC,
        "p90_hop_sec": P90_HOP_SEC,
        "loudness_standard": "ITU-R BS.1770 (pyloudnorm Meter)",
    }
    rec["_beat_times"] = beat_times.tolist()
    return rec


def measure_file(path: Path, target_bpm: Optional[float] = None, active_dbfs: float = ACTIVE_RMS_DBFS_START) -> dict[str, Any]:
    loaded = load_mono(path)
    rec = measure_array(loaded["mono"], loaded["sr"], target_bpm=target_bpm, active_dbfs=active_dbfs)
    rec["source_path"] = str(path)
    rec["source_sha256"] = sha256_file(path)
    rec["source_sr"] = loaded["source_sr"]
    rec["source_duration_sec"] = loaded["source_duration_sec"]
    rec["n_channels_source"] = loaded["n_channels_source"]
    rec["resample_algo"] = loaded["resample_algo"]
    rec["mono"] = loaded["mono"]
    rec["sr"] = loaded["sr"]
    return rec


def drop_audio(rec: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in rec.items() if k not in {"mono", "sr", "_beat_times"}}
    return json.loads(json.dumps(out, ensure_ascii=False, default=str))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("wav")
    parser.add_argument("--target-bpm", type=float, default=None)
    args = parser.parse_args()
    rec = measure_file(Path(args.wav), target_bpm=args.target_bpm)
    print(json.dumps(drop_audio(rec), ensure_ascii=False, indent=2))
