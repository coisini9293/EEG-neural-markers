"""Generate additional T2 masters until one more homologous D1+D2 tech_pass pair exists."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# allow importing sibling modules
sys.path.insert(0, str(Path(__file__).resolve().parent))

from expa_constants import ATTEMPT_LIMIT_PER_CELL, MOTIVE_LIBRARY  # noqa: E402
from run_expa import (  # noqa: E402
    apply_official_t_flag,
    drop_nparr,
    dump,
    load_freeze,
    load_json,
    make_master,
    render_cell_files,
    root,
    summarize_formal,
    wait_generator,
)


def count_homo_t2() -> int:
    r = root()
    by: dict[str, dict[str, bool]] = {}
    for p in (r / "logs").glob("Mformal_T2_*_D*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        seed = int(d.get("seed") or 0)
        if seed < 3100:
            continue
        mid = d["master_id"]
        by.setdefault(mid, {})[d["d_label"]] = bool(d.get("tech_pass"))
    return sum(1 for m in by.values() if m.get("D1") and m.get("D2"))


def main() -> None:
    target = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    freeze = load_freeze()
    wait_generator()
    r = root()
    state_path = r / "logs" / "formal_state.json"
    state = load_json(state_path)
    seed0 = 3001
    print(f"[add_homo] current T2 homologous={count_homo_t2()} target={target}", flush=True)
    while count_homo_t2() < target:
        if state["attempts"]["T2"] >= ATTEMPT_LIMIT_PER_CELL:
            raise SystemExit("T2 attempt cap reached without enough homologous pairs")
        seed = seed0 + state["slot"]
        motive = MOTIVE_LIBRARY[state["slot"] % len(MOTIVE_LIBRARY)]
        state["slot"] += 1
        state["attempts"]["T2"] += 1
        attempt_index = state["attempts"]["T2"]
        print(
            f"[add_homo] T2 attempt {attempt_index}/{ATTEMPT_LIMIT_PER_CELL} seed={seed} motive={motive}",
            flush=True,
        )
        rec = make_master("T2", seed, motive, attempt_index, stage="formal")
        rec = apply_official_t_flag(rec, freeze)
        dump(r / "logs" / f"{rec['master_id']}_master.json", drop_nparr(rec))
        if not rec.get("t_qualified"):
            state["failed"].append(
                {
                    "master_id": rec.get("master_id"),
                    "t_label": "T2",
                    "fail_reason": rec.get("fail_reason"),
                    "bpm": rec.get("bpm_measured"),
                }
            )
            dump(state_path, drop_nparr(state))
            continue
        plays = render_cell_files(rec, freeze, into_accept=True)
        both = all(p.get("tech_pass") for p in plays)
        if both:
            state["accepted_masters"]["T2"].append(rec["master_id"])
            print(f"[add_homo] GOT homologous master {rec['master_id']}", flush=True)
        else:
            if any(p.get("tech_pass") for p in plays):
                state["accepted_masters"]["T2"].append(rec["master_id"])
            state["failed"].append(
                {
                    "master_id": rec.get("master_id"),
                    "t_label": "T2",
                    "fail_reason": "partial_or_d_or_lufs",
                    "play_fails": {p["d_label"]: p.get("fail_reason") for p in plays},
                }
            )
        state["play_files"].extend(
            [
                drop_nparr({k: p[k] for k in p if k not in {"generation", "pre_d_measure"}})
                for p in plays
            ]
        )
        dump(state_path, drop_nparr(state))
        print(f"[add_homo] now T2 homologous={count_homo_t2()}", flush=True)
        time.sleep(0.2)

    summarize_formal(state, freeze)
    print(f"[add_homo] done homologous_t2={count_homo_t2()}", flush=True)


if __name__ == "__main__":
    main()
