"""Pool of every Suno song generated so far (history + probe batch): de-duplicate, describe, pre-screen.

Why: the probe batch alone is too small (2 of 16 passed). The user decided to use all generated songs
(spec clause 38 allows historical finished tracks as pre-test material) and to control only dynamics
by post-processing; tempo and duration can only be met by choosing songs (clauses 56-58).

Inputs   suno/logs/inventory_scan.json   (450 local files, scanned by scan_local.py)
         suno/logs/probe_records.json    (16 probe songs, full frozen measurement)
Outputs  suno/logs/pool_unique.json      (one record per distinct song, with request label and pre-screen verdict)
         suno/logs/pool_summary.json     (controllability statistics for the report)

De-duplication: the history folder keeps loudness-normalised copies of the same song (a linear gain does
not change duration or P90-P10), so a song is identified by (duration, P90-P10) rounded and the least
processed copy is kept.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from _paths import ROOT, SUNO_OUT, ensure_paths

ensure_paths()
from suno_freeze import D_BOXES, T_BOXES, in_box  # noqa: E402

LOGS = SUNO_OUT / "logs"
LABEL_RE = re.compile(r"(?:^|/)(T([12])R(\d)B(\d)D(\d))(?:[_.])")
PRESCREEN_SLACK_BPM = 3.0  # inventory BPM was measured on the whole song, the window is re-measured later
MIN_DURATION = 59.5
MIN_LOOP_SOURCE_SEC = 30.0  # shortest song we are willing to loop (at least ~4 bars at 60 BPM, plus slack)


def copy_rank(path: str) -> int:
    """Lower = less processed. Raw downloads first, loudness-normalised copies last, V6 probes excluded later."""
    if "pool_normalized" in path:
        return 5
    if "/normalized/" in path:
        return 4
    if "archives/eeg_lab" in path or "code/eeg_lab" in path:
        return 3
    if "v6_probe" in path:
        return 2
    return 0


def parse_label(paths: list[str]) -> Optional[dict[str, Any]]:
    for p in paths:
        m = LABEL_RE.search(p)
        if m:
            return {"label": m.group(1), "t_requested": f"T{m.group(2)}", "r": int(m.group(3)), "b": int(m.group(4)), "d_level": int(m.group(5))}
    return None


def model_of(path: str) -> str:
    return "V6_series" if "v6_probe" in path else "V5_5_or_unrecorded"


def tempo_class(bpm: float, requested: Optional[str]) -> str:
    """Compare measured BPM with the requested T. Boxes are the frozen formal boxes."""
    if requested is None:
        return "unknown_request"
    t = 60.0 if requested == "T1" else 80.0
    if in_box(bpm, T_BOXES[requested]):
        return "in_box"
    other = "T2" if requested == "T1" else "T1"
    if in_box(bpm, T_BOXES[other]):
        return "other_T_box"
    for mult, tag in ((2.0, "double"), (0.5, "half"), (3.0, "triple"), (1.0 / 3.0, "third")):
        if abs(bpm - t * mult) / (t * mult) < 0.08:
            return tag
    return "other"


def d_class(p90_p10: float) -> str:
    if in_box(p90_p10, D_BOXES["D1"]) and not in_box(p90_p10, D_BOXES["D2"]):
        return "D1_box"
    if in_box(p90_p10, D_BOXES["D2"]) and not in_box(p90_p10, D_BOXES["D1"]):
        return "D2_box"
    if p90_p10 < D_BOXES["D1"][0]:
        return "below_D1"
    if p90_p10 > D_BOXES["D2"][1]:
        return "above_D2"
    return "on_boundary"


def prescreen(rec: dict[str, Any]) -> dict[str, Any]:
    """Cheap verdict from the inventory scan; the full frozen pipeline re-measures the 60 s window."""
    b, dur = rec["bpm"], rec["duration_sec"]
    t_guess = None
    if b is not None:
        t_guess = next((t for t in ("T1", "T2") if T_BOXES[t][0] - PRESCREEN_SLACK_BPM <= b <= T_BOXES[t][1] + PRESCREEN_SLACK_BPM), None)
    if t_guess is None and rec.get("t_hint") and b is None:
        t_guess = rec["t_hint"]  # speed not measured yet (probe song that was too short to measure): let the pipeline decide
    # User decision 2026-12-01: short songs may be looped to 60 s, so length no longer rejects a song
    # unless it is too short to hold a musical loop unit.
    ok = bool(t_guess and dur >= MIN_LOOP_SOURCE_SEC and rec["model"] == "V5_5_or_unrecorded")
    reason = None
    if not ok:
        reason = ("model_not_V5_5" if rec["model"] != "V5_5_or_unrecorded" else "too_short_to_loop" if dur < MIN_LOOP_SOURCE_SEC and t_guess else "bpm_out_of_band_or_double")
    return {"t_guess": t_guess, "candidate": ok, "reject_reason": reason, "needs_loop": bool(ok and dur < MIN_DURATION)}


def build_unique(inventory: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[float, float], list[dict[str, Any]]] = {}
    for r in inventory:
        key = (round(float(r["duration_sec"]), 1), round(float(r["p90_p10"]), 1))
        groups.setdefault(key, []).append(r)
    out = []
    for key, items in groups.items():
        all_paths = [p for r in items for p in r["paths"]]
        best_path = min(all_paths, key=lambda p: (copy_rank(p), p))
        src = next(r for r in items if best_path in r["paths"])
        rec = {
            "song_key": f"{key[0]}_{key[1]}",
            "md5": src["md5"],
            "source_path": best_path,
            "n_copies": len(all_paths),
            "duration_sec": src["duration_sec"],
            "bpm_scan": src["bpm"],
            "p90_p10_scan": src["p90_p10"],
            "origin": "history",
            "model": model_of(best_path),
            "label": parse_label(all_paths),
        }
        rec["prescreen"] = prescreen({"bpm": rec["bpm_scan"], "duration_sec": rec["duration_sec"], "model": rec["model"]})
        out.append(rec)
    return sorted(out, key=lambda r: r["md5"])


def probe_songs() -> list[dict[str, Any]]:
    rec = json.loads((LOGS / "probe_records.json").read_text(encoding="utf-8"))
    out = []
    for m in rec["masters"]:
        pre = m.get("pre_d_measure") or {}
        bpm = pre.get("bpm")
        item = {
            "song_key": m["master_id"],
            "md5": m["source_sha256"],
            "source_path": str(Path(m["source_mp3"]).relative_to(ROOT)) if m["source_mp3"].startswith(str(ROOT)) else m["source_mp3"],
            "n_copies": 1,
            "duration_sec": m["source_duration_sec"],
            "bpm_scan": bpm,
            "p90_p10_scan": pre.get("p90_p10"),
            "origin": "probe",
            "model": "V5_5",
            "label": {"label": m["cell"], "t_requested": m["t_label"], "d_intent": m["intended_d_label"]},
            "credits_attempt_share": m.get("credits_attempt_share"),
        }
        # the one probe song shorter than 59.5 s was never measured: let the pipeline measure its looped window
        item["prescreen"] = prescreen({"bpm": bpm, "duration_sec": item["duration_sec"], "model": "V5_5_or_unrecorded", "t_hint": m["t_label"]})
        out.append(item)
    return out


def summarize(songs: list[dict[str, Any]]) -> dict[str, Any]:
    def dur_class(d: float) -> str:
        return "within_60_pm_0.5" if abs(d - 60.0) <= 0.5 else "short_lt_59.5" if d < 59.5 else "long_gt_60.5"

    res: dict[str, Any] = {"n_songs": len(songs)}
    for origin in ("history", "probe", "all"):
        sub = [s for s in songs if origin == "all" or s["origin"] == origin]
        dur = Counter(dur_class(s["duration_sec"]) for s in sub)
        with_bpm = [s for s in sub if s.get("bpm_scan")]
        labelled = [s for s in with_bpm if s["label"] and s["label"].get("t_requested")]
        tempo: dict[str, Any] = {}
        for req in ("T1", "T2"):
            grp = [s for s in labelled if s["label"]["t_requested"] == req]
            c = Counter(tempo_class(float(s["bpm_scan"]), req) for s in grp)
            tempo[req] = {"n": len(grp), **dict(c)}
        dcls = Counter(d_class(float(s["p90_p10_scan"])) for s in sub if s.get("p90_p10_scan"))
        res[origin] = {
            "n": len(sub),
            "duration": dict(dur),
            "tempo_by_request": tempo,
            "tempo_unlabelled_n": len(with_bpm) - len(labelled),
            "raw_p90_p10_class": dict(dcls),
            "candidates_for_formal": sum(1 for s in sub if s["prescreen"]["candidate"]),
        }
    res["candidates_by_t"] = dict(Counter(s["prescreen"]["t_guess"] for s in songs if s["prescreen"]["candidate"]))
    res["reject_reasons"] = dict(Counter(s["prescreen"]["reject_reason"] for s in songs if s["prescreen"]["reject_reason"]))
    return res


def main() -> None:
    inventory = json.loads((LOGS / "inventory_scan.json").read_text(encoding="utf-8"))
    history = build_unique(inventory)
    # the probe songs are in the local inventory only if they were scanned; the probe records are authoritative
    probe = probe_songs()
    probe_md5 = {p["md5"] for p in probe}
    history = [h for h in history if h["md5"] not in probe_md5]
    songs = history + probe
    summary = summarize(songs)
    summary["n_inventory_files"] = len(inventory)
    summary["n_unique_history"] = len(history)
    (LOGS / "pool_unique.json").write_text(json.dumps(songs, ensure_ascii=False, indent=2), encoding="utf-8")
    (LOGS / "pool_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
