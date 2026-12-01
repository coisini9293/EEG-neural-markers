"""Experiment A - Suno arm: submit tasks and download the returned songs.

Current batch: PROBE (pre-test). 4 cells x 2 tasks = 8 tasks = 16 songs (Suno returns
2 songs per task). Probe songs are NOT counted in the formal 6-per-cell set; they are
used to freeze the Suno-specific items (billing, trimming rule, drift thresholds).

Prompt and condition slots follow the experiment-A technical spec (V2.1):
- the prompt starts with the frozen ACE-Step caption verbatim (see suno_prompt.py);
- only slots allowed by clause 7 change: BPM number, motive (frozen library) and the
  Suno dynamics-intent phrase (small / large undulation).

Model: V5_5 (kept per user decision). Songs are downloaded as MP3 exactly as returned;
trimming / WAV conversion / measurement are separate steps (suno_postprocess.py).

Per-attempt accounting (spec clause 4): the credit balance is read before and after every
submission, and the difference is logged as ``credits_spent``. One submission = one attempt.

Usage
    conda run -n exp2music python code/suno_bench/generate_suno_formal.py --dry-run
    conda run -n exp2music python code/suno_bench/generate_suno_formal.py --run
    ... --run --cells T1D1 T2D1 --limit 2       # partial batch
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from _paths import ROOT, SUNO_OUT, ensure_paths

ensure_paths(student=True)

import generate_music as gm  # noqa: E402  (existing Suno client: request_json, wait_for_tracks, download_track)
from suno_prompt import plan as build_plan  # noqa: E402

STAGE = "probe"
TASKS_PER_CELL = 2
CREDITS_PER_TASK_ESTIMATE = 12  # earlier probe records; the real value is measured per submission
MIN_CREDITS_LEFT = 20  # stop if the remaining balance would drop below this

RAW = SUNO_OUT / "raw"
LOG = SUNO_OUT / "logs" / "suno_formal_tasks.jsonl"
PLACEHOLDER_CALLBACK = "https://example.com/suno-callback"  # polling only; callback not used


def credit_left(api_key: str) -> float:
    res = gm.request_json("GET", f"{gm.API_BASE_URL}/generate/credit", api_key)
    return float(res.get("data", -1))


def append_log(rec: dict[str, Any]) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def already_submitted() -> set[tuple[str, int]]:
    """(cell, task_index_in_cell) pairs of this stage that were already submitted. Guards against double spending."""
    done: set[tuple[str, int]] = set()
    if not LOG.exists():
        return done
    for line in LOG.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("status") == "submitted" and rec.get("stage") == STAGE:
            done.add((rec["cell"], int(rec["task_index_in_cell"])))
    return done


def submit(api_key: str, job: dict[str, Any]) -> str:
    payload = {
        "customMode": True,
        "instrumental": True,
        "model": job["model"],
        "callBackUrl": PLACEHOLDER_CALLBACK,
        "style": job["prompt"],
        "title": job["title"],
        "duration": job["duration_requested"],
    }
    res = gm.request_json("POST", f"{gm.API_BASE_URL}/generate", api_key, payload)
    if res.get("code") != 200:
        raise RuntimeError(f"Suno submit failed: {res.get('msg', res)}")
    return str(res["data"]["taskId"])


def print_plan(jobs: list[dict[str, Any]]) -> None:
    print(f"stage={STAGE}; planned tasks: {len(jobs)} (songs expected: {2 * len(jobs)})")
    for j in jobs:
        print(f"- {j['cell']} #{j['task_index_in_cell']} motive={j['motive']!r}")
    for cell in ("T1D1", "T2D2"):
        sample = [j for j in jobs if j["cell"] == cell]
        if sample:
            print(f"\nSample prompt ({cell} #1):\n{sample[0]['prompt']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print plan and balance; no submission")
    ap.add_argument("--run", action="store_true", help="submit tasks and download songs")
    ap.add_argument("--cells", nargs="*", default=None, help="only these cells, e.g. T1D1 T2D2")
    ap.add_argument("--limit", type=int, default=TASKS_PER_CELL, help="tasks per cell (default 2)")
    ap.add_argument("--resubmit", action="store_true", help="allow submitting (cell, index) pairs already in the log")
    ap.add_argument("--stage", default="probe", help="log/stage label, e.g. probe or probe2")
    ap.add_argument("--prompt-version", default="v1", choices=("v1", "v2"), help="v2 adds steady-pulse and dark/low-register wording")
    args = ap.parse_args()
    global STAGE
    STAGE = args.stage

    jobs = build_plan(args.limit, args.cells, model=gm.MODEL, version=args.prompt_version)
    if not args.resubmit:
        done = already_submitted()
        skipped = [j for j in jobs if (j["cell"], j["task_index_in_cell"]) in done]
        jobs = [j for j in jobs if (j["cell"], j["task_index_in_cell"]) not in done]
        if skipped:
            print(f"skipping {len(skipped)} already-submitted tasks (use --resubmit to override)")
    if not jobs:
        print("nothing to submit")
        return

    config = gm.get_config()  # reads .env; values are NOT printed
    api_key = config.get("SUNO_API_KEY", "")

    if not args.run:
        print_plan(jobs)
        if api_key:
            bal = credit_left(api_key)
            need = CREDITS_PER_TASK_ESTIMATE * len(jobs)
            print(f"\ncredit balance now: {bal}; estimated need: {need}; left after: {bal - need}")
        else:
            print("\nSUNO_API_KEY not found in config")
        return

    if not api_key:
        raise SystemExit("SUNO_API_KEY not found in config")
    start_credit = credit_left(api_key)
    needed = CREDITS_PER_TASK_ESTIMATE * len(jobs)
    print(f"credit before: {start_credit}; estimated need: {needed}", flush=True)
    if start_credit - needed < MIN_CREDITS_LEFT:
        raise SystemExit("not enough credits for the planned batch; stopped before submitting")

    # Submit all tasks first, then poll. Each submission is logged immediately,
    # with the credit balance read before and after it.
    submitted: list[tuple[dict[str, Any], str, float]] = []
    for job in jobs:
        before = credit_left(api_key)
        t_submit = time.time()
        task_id = submit(api_key, job)
        after = credit_left(api_key)
        rec = {
            **job,
            "stage": STAGE,
            "task_id": task_id,
            "submitted_at": datetime.now().isoformat(timespec="seconds"),
            "credit_before": before,
            "credit_after": after,
            "credits_spent": before - after,
            "status": "submitted",
        }
        append_log(rec)
        submitted.append((job, task_id, t_submit))
        print(f"submitted {job['cell']} #{job['task_index_in_cell']} task={task_id} credits_spent={before - after}", flush=True)
        time.sleep(2)

    for job, task_id, t_submit in submitted:
        try:
            tracks = gm.wait_for_tracks(api_key, task_id)
        except Exception as exc:  # noqa: BLE001 - record failure, continue with the rest
            append_log({"stage": STAGE, "task_id": task_id, "cell": job["cell"], "status": "wait_failed", "error": str(exc)})
            print(f"wait failed {task_id}: {exc}", flush=True)
            continue
        wait_sec = time.time() - t_submit
        out_dir = RAW / job["cell"]
        out_dir.mkdir(parents=True, exist_ok=True)
        files = []
        for idx, track in enumerate(tracks, start=1):
            if not gm.track_audio_urls(track):
                continue
            path = out_dir / f"{job['cell']}_t{job['task_index_in_cell']}_{task_id}_{idx}.mp3"
            gm.download_track(track, path)
            files.append({
                "file": str(path.relative_to(ROOT)),
                "candidate_index": idx,
                "suno_track_id": track.get("id"),
                "duration_reported": track.get("duration"),
                "model_name": track.get("model_name") or track.get("modelName"),
            })
        append_log({
            "stage": STAGE,
            "task_id": task_id,
            "cell": job["cell"],
            "task_index_in_cell": job["task_index_in_cell"],
            "status": "downloaded",
            "n_returned": len(files),
            "completion_wait_sec": round(wait_sec, 1),
            "songs": files,
        })
        print(f"downloaded {job['cell']} task={task_id}: {len(files)} songs", flush=True)

    end_credit = credit_left(api_key)
    append_log({
        "stage": STAGE,
        "status": "batch_done",
        "credit_before": start_credit,
        "credit_after": end_credit,
        "credit_spent": start_credit - end_credit,
        "tasks": len(jobs),
    })
    print(f"credit after: {end_credit}; spent: {start_credit - end_credit}", flush=True)


if __name__ == "__main__":
    main()
