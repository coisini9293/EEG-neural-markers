"""Fast inventory scan of local Suno audio (duration, LUFS, P90-P10, BPM, peak).

Uses the frozen Experiment-A measurement helpers from the ACE-Step bench so
both backends are measured by the same code. Full pyin/key/HPSS features are
computed later only for candidates (speed).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ACE_SCRIPTS = Path(sys.argv[1]) if len(sys.argv) > 1 else None
sys.path.insert(0, str(ACE_SCRIPTS))

from expa_measure import load_mono, frame_rms_db, p90_p10, integrated_lufs, peak_dbfs, estimate_bpm  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
inv = json.loads(Path("/tmp/suno_inventory_md5.json").read_text())

rows = []
t0 = time.time()
for md5, paths in inv.items():
    p = Path(PROJECT / paths[0])
    rec = {"md5": md5, "paths": paths, "primary": paths[0]}
    try:
        a = load_mono(p)
        y, sr = a["mono"], a["sr"]
        lv = p90_p10(frame_rms_db(y, sr), silence_floor_dbfs=float("-inf"))
        bi = estimate_bpm(y, sr)
        bi.pop("beat_times", None)
        rec.update({
            "duration_sec": a["duration_sec"],
            "source_sr": a["source_sr"],
            "n_channels": a["n_channels_source"],
            "lufs": integrated_lufs(y, sr),
            "peak_dbfs": peak_dbfs(y),
            "p90_p10": lv["p90_p10"],
            "bpm": bi["bpm"],
            "bpm_from_intervals": bi["bpm_from_beat_intervals"],
            "beat_cv": bi["beat_interval_cv"],
        })
    except Exception as exc:  # record, never silently drop
        rec["error"] = f"{type(exc).__name__}: {exc}"
    rows.append(rec)
    if len(rows) % 25 == 0:
        print(len(rows), round(time.time() - t0, 1), flush=True)

out = PROJECT / "suno" / "logs" / "inventory_scan.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print("done", len(rows), round(time.time() - t0, 1), "s")
