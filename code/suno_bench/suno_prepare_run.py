"""Run the frozen post-processing flow on every pre-screened song of the pool (history + probe).

Each pre-screened song becomes one master. A master that passes the T gate yields BOTH a D1 and a D2
playback file (clause 77) plus the forced homologous envelope pair (clause 62).

Usage (shards run in parallel, each writes its own records file):
    python suno_prepare_run.py --shard 0 --of 4
    python suno_prepare_run.py --merge
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from _paths import ROOT, SUNO_OUT, ensure_paths

ensure_paths()
import suno_postprocess as pp  # noqa: E402

STAGE = "pool"  # "hist" was the first pass (strict length rule); superseded by this pass (short songs may loop)
LOGS = SUNO_OUT / "logs"
ORIGIN_NOTE = (
    "history/probe song of unknown or non-template prompt: counted as pre-test material "
    "(spec clause 38); motive family and original prompt are not part of the frozen template"
)


def candidates() -> list[dict[str, Any]]:
    songs = json.loads((LOGS / "pool_unique.json").read_text(encoding="utf-8"))
    cands = [s for s in songs if s["prescreen"]["candidate"]]
    return sorted(cands, key=lambda s: s["md5"])


def job_for(index: int, song: dict[str, Any]) -> dict[str, Any]:
    t_label = song["prescreen"]["t_guess"]
    label = (song.get("label") or {}).get("label")
    stable = int(song["md5"][:5], 16)  # stable id: does not shift when the candidate list grows
    return {
        "cell": f"{t_label}D1",  # D1 first; both_d adds the D2 file
        "both_d": True,
        "allow_loop": True,  # user decision 2026-12-01: short songs may be looped to 60 s
        "origin": song["origin"],
        "task_index_in_cell": stable,
        "attempt_index": index,
        "motive": "n/a (not the frozen template)",
        "motive_index": 0,
        "seed_token": f"h{song['md5'][:6]}",
        "prompt": f"{ORIGIN_NOTE}; request label: {label}",
        "model": song["model"],
        "dynamics_intent": "both",
    }


def run_shard(shard: int, of: int) -> None:
    items = [(i, s) for i, s in enumerate(candidates(), start=1) if (i - 1) % of == shard]
    masters, plays, pairs = [], [], []
    for i, song in items:
        src = Path(song["source_path"])
        src = src if src.is_absolute() else ROOT / src
        job = job_for(i, song)
        meta = {"task_id": song["md5"], "n_returned": None, "credits_spent": song.get("credits_attempt_share")}
        t0 = time.perf_counter()
        res = pp.process_candidate(src, job, 1, meta, STAGE)
        m = res["master"]
        m["song_key"] = song["song_key"]
        m["source_path_rel"] = song["source_path"]
        print(f"[{shard}] #{i} {src.name} bpm={m.get('pre_d_measure', {}).get('bpm')} t_ok={m.get('raw_t_hit')} "
              f"fail={m.get('fail_reason')} plays={[(p['d_label'], p['d_path'], p['tech_pass']) for p in res['plays']]} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
        masters.append(m)
        plays.extend(res["plays"])
        pairs.extend(res["pairs"])
    pp.dump(LOGS / f"{STAGE}_records_shard{shard}.json", {"stage": STAGE, "masters": masters, "plays": plays, "pairs": pairs})


def merge() -> None:
    masters, plays, pairs = [], [], []
    for f in sorted(LOGS.glob(f"{STAGE}_records_shard*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        masters += d["masters"]
        plays += d["plays"]
        pairs += d["pairs"]
    pp.dump(LOGS / f"{STAGE}_records.json", {
        "stage": STAGE, "script_version": pp.SCRIPT_VERSION, "frozen_reused_from_ace_step": pp.FROZEN,
        "masters": masters, "plays": plays, "pairs": pairs,
    })
    print(f"merged masters={len(masters)} plays={len(plays)} pairs={len(pairs)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    merge() if args.merge else run_shard(args.shard, args.of)


if __name__ == "__main__":
    main()
