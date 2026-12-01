"""Choose the ready-to-use music from the processed pool, build the pair sets, write the delivery folder.

Reads   suno/logs/hist_records.json   (suno_prepare_run.py --merge)
Writes  suno/ready/<cell>/*.wav                 6 playback files per cell (copies)
        suno/ready/pairs_same_source/*.wav      forced homologous D1/D2 envelope pairs
        suno/ready/ready_manifest.csv / .json   one row per file with the traceable fields (spec clause 107)
        suno/logs/ready_summary.json            counts, pairs, drift statistics

Selection rule (fixed before looking at outcomes, so it cannot be tuned to taste):
  * only technically passing cell files (duration, T, D, LUFS) are eligible;
  * per cell, masters are taken in ascending master order (the order of their md5 hash) until 6 files;
  * a master gives one file to its D1 cell and one to its D2 cell, never two to the same cell (clause 77).
Human columns: the user stated on 2026-12-01 that vocals and instrumentation are fine for the music in use;
that statement is recorded as "user_stated_ok", it is not a per-file listening log.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics as st
from pathlib import Path
from typing import Any, Optional

from _paths import ROOT, SUNO_OUT, ensure_paths

ensure_paths()
from suno_summary import DRIFT_KEYS, drift_bands  # noqa: E402

CELLS = ("T1D1", "T1D2", "T2D1", "T2D2")
PER_CELL = 6
NEAR_ENVELOPE_DB = 2.0  # frozen with the ACE-Step arm
HUMAN_OK = "user_stated_ok"
LOGS = SUNO_OUT / "logs"
READY = SUNO_OUT / "ready"


# ---------------------------------------------------------------------------
# pure selection / pairing logic (unit tested)
# ---------------------------------------------------------------------------
def master_order_key(play: dict[str, Any]) -> tuple[str, str]:
    """Order by the seed token (h + md5 prefix of the song), i.e. by hash, never by outcome."""
    return (str(play.get("seed_token", "h~")), play["file_id"])


def select_cells(cell_plays: list[dict[str, Any]], per_cell: int = PER_CELL) -> dict[str, list[dict[str, Any]]]:
    chosen: dict[str, list[dict[str, Any]]] = {c: [] for c in CELLS}
    for cond in CELLS:
        ok = [p for p in cell_plays if p["condition"] == cond and p.get("tech_pass")]
        seen: set[str] = set()
        for p in sorted(ok, key=master_order_key):
            if p["master_id"] in seen:  # one file per master per cell
                continue
            seen.add(p["master_id"])
            chosen[cond].append(p)
            if len(chosen[cond]) == per_cell:
                break
    return chosen


def same_source_pairs(pair_rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Masters whose forced D1 and D2 envelope files both pass the technical judgement."""
    by_master: dict[str, dict[str, dict[str, Any]]] = {}
    for p in pair_rows:
        by_master.setdefault(p["master_id"], {})[p["d_label"]] = p
    out: dict[str, list[dict[str, Any]]] = {"T1": [], "T2": []}
    for mid, d in sorted(by_master.items()):
        if "D1" in d and "D2" in d and d["D1"]["tech_pass"] and d["D2"]["tech_pass"]:
            out[d["D1"]["t_label"]].append({"master_id": mid, "D1": d["D1"], "D2": d["D2"]})
    return out


def near_envelope_pairs(files: list[dict[str, Any]], limit_db: float = NEAR_ENVELOPE_DB) -> dict[str, list[dict[str, Any]]]:
    """T1 vs T2 files of the same D tier whose final P90-P10 differ by no more than limit_db (greedy, each file once)."""
    out: dict[str, list[dict[str, Any]]] = {"D1": [], "D2": []}
    for d in ("D1", "D2"):
        t1 = [f for f in files if f["d_label"] == d and f["t_label"] == "T1"]
        t2 = [f for f in files if f["d_label"] == d and f["t_label"] == "T2"]
        cand = sorted(
            ((abs(a["p90_p10_final"] - b["p90_p10_final"]), a, b) for a in t1 for b in t2),
            key=lambda x: x[0],
        )
        used: set[str] = set()
        for diff, a, b in cand:
            if diff > limit_db:
                break
            if a["file_id"] in used or b["file_id"] in used:
                continue
            used.update((a["file_id"], b["file_id"]))
            out[d].append({"T1": a["file_id"], "T2": b["file_id"], "abs_diff_db": diff})
    return out


def ready_row(p: dict[str, Any], group: str) -> dict[str, Any]:
    return {
        "group": group,
        "file_id": p["file_id"],
        "filename": p["play_filename"],
        "condition": p["condition"],
        "master_id": p["master_id"],
        "origin": p.get("origin", "history"),
        "source": p.get("source_path_rel", ""),
        "d_path": p["d_path"],
        "duration_sec": p["final_measure"]["duration_sec"],
        "bpm_pre_d": p["bpm_pre_d"],
        "bpm_final": p["bpm_final"],
        "p90_p10_pre_d": p["p90_p10_pre_d"],
        "p90_p10_final": p["p90_p10_final"],
        "lufs_pre_d": p["lufs_pre_d"],
        "lufs_final": p["lufs_final"],
        "gain_db": p["gain_db"],
        "tech_pass": p["tech_pass"],
        "vocal_human": HUMAN_OK,
        "instrumentation_human": HUMAN_OK,
        "comprehensive_pass": bool(p["tech_pass"]),
        "splice_or_loop_used": p.get("splice_or_loop_used", False),
        "loop_repeat_count": p.get("loop_repeat_count"),
        "drift_flag": "not_applied",
        "play_path": p["play_path"],
    }


def drift_for(files: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cond in CELLS:
        rows = [f for f in files if f["condition"] == cond]
        out[cond] = {"n": len(rows), "metrics": {}}
        for key in DRIFT_KEYS:
            vals = [f["final_measure"].get(key) for f in rows]
            vals = [float(v) for v in vals if v is not None and v == v]
            out[cond]["metrics"][key] = drift_bands(vals)
    return out


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", default=["pool"], help="one or more stages, e.g. pool probe2")
    args = ap.parse_args()
    rec: dict[str, Any] = {"masters": [], "plays": [], "pairs": []}
    for stage in args.stage:
        part = json.loads((LOGS / f"{stage}_records.json").read_text(encoding="utf-8"))
        for key in rec:
            rec[key].extend(part[key])
    src_of = {m["master_id"]: m for m in rec["masters"]}
    cell_plays = [p for p in rec["plays"] if p.get("role") == "cell"]
    for p in [*cell_plays, *rec["pairs"]]:
        m = src_of[p["master_id"]]
        p["source_path_rel"] = m.get("source_path_rel", "")
        p["origin"] = m.get("origin", "history")

    chosen = select_cells(cell_plays)
    if READY.exists():
        shutil.rmtree(READY)
    rows: list[dict[str, Any]] = []
    ready_files: list[dict[str, Any]] = []
    for cond, plays in chosen.items():
        (READY / cond).mkdir(parents=True, exist_ok=True)
        for p in plays:
            shutil.copy2(p["play_path"], READY / cond / p["play_filename"])
            rows.append(ready_row(p, cond))
            ready_files.append(p)

    same = same_source_pairs(rec["pairs"])
    (READY / "pairs_same_source").mkdir(parents=True, exist_ok=True)
    for t, items in same.items():
        for it in items:
            for d in ("D1", "D2"):
                f = it[d]
                shutil.copy2(f["play_path"], READY / "pairs_same_source" / f["play_filename"])
                rows.append(ready_row(f, f"pair_same_source_{t}"))
    near = near_envelope_pairs(ready_files)

    with (READY / "ready_manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = {
        "per_cell": {c: len(v) for c, v in chosen.items()},
        "per_cell_d_path": {c: {k: sum(1 for p in v if p["d_path"] == k) for k in ("prompt_only", "envelope")} for c, v in chosen.items()},
        "same_source_pairs": {t: len(v) for t, v in same.items()},
        "same_source_masters": {t: [x["master_id"] for x in v] for t, v in same.items()},
        "near_envelope_pairs": {d: len(v) for d, v in near.items()},
        "near_envelope_list": near,
        "near_envelope_limit_db": NEAR_ENVELOPE_DB,
        "drift": drift_for(ready_files),
        "human_columns": f"{HUMAN_OK}: user statement on 2026-12-01, not a per-file listening log",
        "n_masters_processed": len(rec["masters"]),
        "n_masters_t_qualified": sum(1 for m in rec["masters"] if m.get("t_qualified")),
    }
    (READY / "ready_manifest.json").write_text(json.dumps({"files": rows, **{k: v for k, v in summary.items() if k != "drift"}}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (LOGS / "ready_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in {"drift", "near_envelope_list", "same_source_masters"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
