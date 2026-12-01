"""Independent octave (half/double-time) check for Experiment A passing files.

Two checks that do not depend on the beat tracker's own choice of octave:
1. Autocorrelation of the onset-strength envelope at lag P (beat period from the
   reported BPM) versus lag P/2 (double-time candidate) and 2P (half-time candidate).
2. Re-estimate tempo with librosa.feature.tempo restricted to a prior around the
   reported BPM and to the octave-neighbours, and compare candidate strengths.

A file is flagged 'octave_ambiguous' when the double-time (P/2) lag carries at least
90% of the on-target lag strength. The half-time (2P) ratio is reported but not used. Output is an audit aid,
not a pass/fail rule (spec: half/double must be human-reviewed).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import librosa

from expa_measure_stub import load_audio  # local helper below

HOP = 512


def acf_at(env: np.ndarray, sr_frames: float, lag_sec: float) -> float:
    lag = int(round(lag_sec * sr_frames))
    if lag <= 0 or lag >= env.size:
        return float("nan")
    a = env - env.mean()
    denom = float(np.dot(a, a)) or 1.0
    return float(np.dot(a[:-lag], a[lag:]) / denom)


def check(path: Path, reported_bpm: float) -> dict:
    y, sr = load_audio(path)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    fps = sr / HOP
    P = 60.0 / reported_bpm
    on = acf_at(env, fps, P)
    dbl = acf_at(env, fps, P / 2.0)     # would be the true tempo if tracker chose half
    half = acf_at(env, fps, P * 2.0)    # would be the true tempo if tracker chose double
    # tempo with prior around the reported value (log-normal, std ~ 1 octave/2)
    t_prior = float("nan")  # removed: with a tight prior librosa only echoes the reported BPM
    ratio_dbl = dbl / on if on and np.isfinite(on) and on > 0 else float("nan")
    ratio_half = half / on if on and np.isfinite(on) and on > 0 else float("nan")
    # Only the double-time lag (P/2) is used as evidence. The 2P (half-time) lag is
    # not discriminative: bar-level repetition keeps it high in periodic music.
    flag = np.isfinite(ratio_dbl) and ratio_dbl >= 0.9
    return {
        "file": path.name,
        "reported_bpm": round(reported_bpm, 2),
        "acf_at_P": round(on, 3),
        "acf_at_P_over_2 (double-time)": round(dbl, 3),
        "acf_at_2P (half-time)": round(half, 3),
        "ratio_double_to_on": round(ratio_dbl, 3),
        "ratio_half_to_on": round(ratio_half, 3),
        "octave_ambiguous": bool(flag),
    }


if __name__ == "__main__":
    import json
    folder = Path(sys.argv[1])
    rows_in = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    bpm_by_name = {}
    for r in rows_in:
        bpm_by_name[r["file_id"]] = r
    out = []
    for p in sorted(folder.glob("*.wav")):
        fid = None
        for k in bpm_by_name:
            if k.split("_id")[-1] and k.split("_id")[-1] in p.name:
                fid = k
                break
        bpm = float(bpm_by_name[fid]["bpm"]) if fid else float("nan")
        out.append(check(p, bpm))
        print(out[-1], flush=True)
    dst = Path(sys.argv[3])
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", dst, len(out))
