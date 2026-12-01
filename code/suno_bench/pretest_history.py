"""Pre-test feasibility on historical exp2 Suno tracks (allowed source per spec clause 6).

Uses the ACE-Step bench's frozen measurement/envelope helpers so the Suno and
ACE-Step arms share one pipeline. Output is a DRAFT pre-test report only; it
does not freeze anything for the formal Suno bench.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from _paths import ensure_paths

ensure_paths()

import numpy as np  # noqa: E402
import run_expa as R  # noqa: E402  (reuses frozen helpers)
from expa_measure import load_mono, estimate_bpm, classify_half_double, frame_rms_db, p90_p10, integrated_lufs  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
NORM = PROJECT / "data/exp2_v2_music/normalized"
MANIFEST = PROJECT / "data/exp2_v2_music/manifest_54.csv"
OUT = PROJECT / "suno/logs"

cells = {}
with MANIFEST.open(encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        cells[Path(row["file"]).stem] = row["cell"]

masters = []
for cell, label in cells.items():
    p = NORM / f"{cell}.mp3"
    if not p.exists():
        continue
    t_label = "T1" if cell.startswith("T1") else "T2"
    # Lightweight pass (BPM, P90-P10, LUFS, duration). pyin/key/HPSS are skipped here for speed;
    # the full frozen measurement is run later on accepted candidates only.
    a = load_mono(p)
    y, sr = a["mono"], a["sr"]
    bi = estimate_bpm(y, sr)
    rec = {
        "duration_sec": a["duration_sec"],
        "bpm": float(bi["bpm"]),
        "half_or_double_screen": classify_half_double(float(bi["bpm"]), R.T_TARGETS[t_label]),
        "p90_p10": p90_p10(frame_rms_db(y, sr))["p90_p10"],
        "lufs_integrated": integrated_lufs(y, sr),
    }
    dur_ok = abs(rec["duration_sec"] - 60.0) <= 0.5
    m = {
        "master_id": f"hist_{cell}",
        "cell_exp2": cell,
        "t_label": t_label,
        "success": True,
        "duration_ok": dur_ok,
        "duration_sec": rec["duration_sec"],
        "bpm_measured": rec["bpm"],
        "half_or_double_screen": rec["half_or_double_screen"],
        "p90_p10_pre_d": rec["p90_p10"],
        "lufs_pre_d": rec["lufs_integrated"],
        "pre_d_path": str(p),
    }
    masters.append(m)
    print(cell, t_label, round(rec["duration_sec"], 2), "bpm", round(rec["bpm"], 1), rec["half_or_double_screen"], "P90-P10", round(rec["p90_p10"], 2), flush=True)

# Same usability rule as the ACE pre-test (run_expa.write_freeze_from_masters)
def usable_for_t(m, t_label):
    if not m["success"] or not m["duration_ok"] or m["t_label"] != t_label:
        return False
    sc = m["half_or_double_screen"]
    if sc in {"half", "double", "third", "triple", "unmeasurable"}:
        return False
    bpm = m["bpm_measured"]
    if bpm is None or not np.isfinite(bpm):
        return False
    if sc == "on_target":
        return True
    tgt = R.T_TARGETS[t_label]
    other = 80 if t_label == "T1" else 60
    return abs(bpm - tgt) <= 12 and abs(bpm - tgt) < abs(bpm - other)

t1 = [m["bpm_measured"] for m in masters if usable_for_t(m, "T1")]
t2 = [m["bpm_measured"] for m in masters if usable_for_t(m, "T2")]
t_boxes = R.choose_nonoverlap_boxes(t1, t2, pad=0.0)
usable = [m for m in masters if usable_for_t(m, m["t_label"])]

depth_grid = [(1.5, 8.0), (1.0, 6.0), (1.5, 10.0), (2.0, 10.0), (1.0, 10.0), (0.8, 12.0), (2.0, 12.0), (1.5, 14.0)]
trials = []
chosen = None
for d1, d2 in depth_grid:
    tr = R.trial_envelopes(usable, d1, d2)
    g1, g2 = tr["groups"]["D1"], tr["groups"]["D2"]
    boxes = R.choose_nonoverlap_boxes(g1, g2, pad=0.0) if len(g1) >= 2 and len(g2) >= 2 else None
    trials.append({"d1_depth": d1, "d2_depth": d2, "n_D1": len(g1), "n_D2": len(g2),
                   "D1_range": [min(g1), max(g1)] if g1 else None,
                   "D2_range": [min(g2), max(g2)] if g2 else None,
                   "separated": boxes is not None})
    if boxes is not None and chosen is None:
        chosen = (d1, d2, boxes)

summary = {
    "note": "DRAFT pre-test on historical exp2 normalized tracks; not a frozen config",
    "n_tracks": len(masters),
    "n_duration_60pm05": sum(m["duration_ok"] for m in masters),
    "half_double_flags": {k: sum(1 for m in masters if m["half_or_double_screen"] == k) for k in
                          ["on_target", "half", "double", "third", "triple", "other", "unmeasurable"]},
    "T1_usable_bpm": t1,
    "T2_usable_bpm": t2,
    "T_boxes": t_boxes,
    "T_separable": t_boxes is not None,
    "envelope_trials": trials,
    "chosen_envelope": None if chosen is None else {"d1": chosen[0], "d2": chosen[1], "boxes": chosen[2]},
}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "pretest_history_draft.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print(json.dumps({k: v for k, v in summary.items() if k not in {"envelope_trials"}}, ensure_ascii=False, indent=2, default=str))
print("trials:")
for t in trials:
    print(t)
