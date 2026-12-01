"""Human listening sheet for the Suno arm (vocals / instrumentation), spec clause 14.

For every candidate song it cuts three 5 s clips (start, middle, end) from the 60 s window
(or from the decoded full song if it was too short) and writes a checklist CSV to fill in by hand.

Reads   suno/logs/<stage>_records.json
Writes  suno/listen/<stage>/clips/<master_id>_{start,mid,end}.wav
        suno/listen/<stage>/listen_sheet.csv   (vocal_human / instrumentation_human left empty)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import soundfile as sf

from _paths import SUNO_OUT

CLIP_SEC = 5.0
INSTRUMENT_LIST = "piano / pad (frozen list: soft piano and warm pads)"
COLUMNS = [
    "master_id", "cell", "tech_status", "source_wav", "start_clip", "mid_clip", "end_clip",
    "vocal_human(none/humming/lyrics/other)", "instrumentation_human(in_list/out_of_list)",
    "extra_instruments", "splice_or_loop(y/n)", "note",
]


def clip_spans(total_sec: float, clip_sec: float = CLIP_SEC) -> dict[str, tuple[float, float]]:
    """Start / middle / end spans, clamped for songs shorter than three clips."""
    clip = min(clip_sec, total_sec)
    mid0 = max(0.0, (total_sec - clip) / 2.0)
    return {"start": (0.0, clip), "mid": (mid0, mid0 + clip), "end": (max(0.0, total_sec - clip), total_sec)}


def write_clips(wav: Path, master_id: str, out_dir: Path) -> dict[str, str]:
    y, sr = sf.read(str(wav), always_2d=False)
    total = len(y) / sr
    out: dict[str, str] = {}
    for name, (a, b) in clip_spans(total).items():
        p = out_dir / f"{master_id}_{name}.wav"
        sf.write(str(p), y[int(a * sr): int(b * sr)], sr)
        out[name] = str(p)
    return out


def status_of(master: dict[str, Any], plays: dict[str, dict[str, Any]]) -> str:
    play = plays.get(master["master_id"])
    if play is not None:
        return "pass" if play["tech_pass"] else f"fail:{play['fail_reason']}"
    return f"fail:{master.get('fail_reason')}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="probe")
    args = ap.parse_args()
    rec = json.loads((SUNO_OUT / "logs" / f"{args.stage}_records.json").read_text(encoding="utf-8"))
    plays = {p["master_id"]: p for p in rec["plays"] if p.get("role") == "cell"}
    out_dir = SUNO_OUT / "listen" / args.stage
    clip_dir = out_dir / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for m in sorted(rec["masters"], key=lambda x: x["master_id"]):
        src = Path(m.get("pre_d_path") or m["decoded_path"])
        clips = write_clips(src, m["master_id"], clip_dir)
        rows.append([
            m["master_id"], m["cell"], status_of(m, plays), str(src), clips["start"], clips["mid"], clips["end"],
            "", "", "", "", "",
        ])
    sheet = out_dir / "listen_sheet.csv"
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    print(f"wrote {sheet} ({len(rows)} songs); instrument list = {INSTRUMENT_LIST}")


if __name__ == "__main__":
    main()
