"""Experiment A - Suno arm: decode, trim, measure, apply the D path, judge (spec V2.1).

Input : downloaded mp3 files listed in ``suno/logs/suno_formal_tasks.jsonl``.
Output: per-song JSON records and playback wav files under ``suno/{pre_d,accept,reject,paired,
        logs,measures}/<stage>/`` plus ``suno/logs/<stage>_records.json``.

Measurement, envelope and loudness code is IMPORTED from the ACE-Step bench
(``ace_step/scripts``) so both backends are measured by the same functions.

Flow per candidate (clauses 3, 9, 13, 14):
 1. decode to 48 kHz mono; trim to 60.0 +/- 0.5 s (suno_trim); short songs fail, never padded;
 2. measure the 60 s file BEFORE envelope / loudness (pre_d): this is the "raw" file;
 3. speed gate on the frozen T box; half / double time is flagged for human review;
 4. D path: raw P90-P10 already in the intended D box -> ``prompt_only`` (one overall gain only);
    otherwise ``envelope`` (the same frozen sine envelope as ACE-Step, then one overall gain);
 5. final measurement and comprehensive judgement (duration, speed, dynamics, loudness);
    vocal / instrumentation columns stay ``pending`` until the human listening pass;
 6. attribution pairs: for every speed-qualified master, D1 and D2 are both forced with the
    envelope (``paired/``). Cell counts use only the file that follows the prompt intent.

Usage
    conda run -n exp2music python code/suno_bench/suno_postprocess.py --stage probe
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from _paths import ROOT, SUNO_OUT, ensure_paths

ensure_paths()

from expa_envelope import loudness_align, render_d_and_lufs  # noqa: E402
from expa_measure import (  # noqa: E402
    estimate_bpm,
    load_mono,
    measure_array,
    script_hash as ace_measure_hash,
    write_wav_mono,
)
from octave_check import check as octave_check  # noqa: E402
from suno_freeze import (  # noqa: E402
    D_BOXES,
    ENVELOPE_DEPTH_DB,
    FROZEN,
    LUFS_TARGET,
    LUFS_TOLERANCE,
    T_BOXES,
    T_TARGETS,
    in_box,
)
from suno_trim import cut, trim_window  # noqa: E402
from expa_constants import DURATION_TOL_SEC, FAIL_REASONS  # noqa: E402

SCRIPT_VERSION = "suno_expa_pipeline_v0.1"
BACKEND = "suno"
LOG_FILE = SUNO_OUT / "logs" / "suno_formal_tasks.jsonl"
BAD_SCREENS = {"half", "double", "third", "triple"}
SUBDIRS = ("raw", "pre_d", "reject", "accept", "paired", "logs", "measures")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def to_jsonable(obj: Any) -> Any:
    """Make numpy scalars / arrays / paths JSON friendly (np.bool_ must stay a bool)."""
    return json.loads(json.dumps(obj, ensure_ascii=False, default=_default))


def _default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def this_script_hash() -> str:
    return sha256_file(Path(__file__).resolve())


def is_finite(x: Any) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def stage_dirs(stage: str, root: Path = SUNO_OUT) -> dict[str, Path]:
    dirs = {name: root / name / stage for name in SUBDIRS}
    dirs["raw_decoded"] = root / "raw" / "decoded" / stage
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


# ---------------------------------------------------------------------------
# pure decision functions (unit tested)
# ---------------------------------------------------------------------------
def d_hit(p90_p10: Any, d_label: str) -> bool:
    """P90-P10 inside this D box and not inside the other box (same rule as the ACE-Step arm)."""
    if not is_finite(p90_p10):
        return False
    other = "D2" if d_label == "D1" else "D1"
    p = float(p90_p10)
    return in_box(p, D_BOXES[d_label]) and not in_box(p, D_BOXES[other])


def t_hit(bpm: Any, screen: Optional[str], t_label: str) -> bool:
    """Measured BPM inside the frozen T box and not flagged half / double / third / triple."""
    if not is_finite(bpm) or screen in BAD_SCREENS or screen == "unmeasurable":
        return False
    return in_box(float(bpm), T_BOXES[t_label])


def decide_d_path(raw_t_ok: bool, raw_p90_p10: Any, d_label: str) -> Optional[str]:
    """Clause 9. None = speed failed, no dynamics post-processing."""
    if not raw_t_ok:
        return None
    return "prompt_only" if d_hit(raw_p90_p10, d_label) else "envelope"


def evaluate_play(meas_final: dict[str, Any], lufs_info: dict[str, Any], t_label: str, d_label: str) -> dict[str, Any]:
    """Clause 14: comprehensive technical judgement of one playback file (human columns excluded)."""
    dur = float(meas_final["duration_sec"])
    duration_ok = abs(dur - 60.0) <= DURATION_TOL_SEC
    screen = meas_final.get("half_or_double_screen")
    tempo_ok = t_hit(meas_final.get("bpm"), screen, t_label)
    dyn_ok = d_hit(meas_final.get("p90_p10"), d_label)
    lufs_val = meas_final.get("lufs_integrated")
    lufs_ok = bool(
        lufs_info.get("ok")
        and is_finite(lufs_val)
        and in_box(float(lufs_val), [LUFS_TARGET - LUFS_TOLERANCE, LUFS_TARGET + LUFS_TOLERANCE])
    )
    fail: Optional[str] = None
    if not duration_ok:
        fail = "duration_out_of_range"
    elif screen in BAD_SCREENS:
        fail = "half_or_double_time"
    elif not tempo_ok:
        fail = "bpm_out_of_band"
    elif not dyn_ok:
        fail = "d_out_of_band"
    elif not lufs_ok:
        fail = "lufs_out_of_band"
    assert fail is None or fail in FAIL_REASONS
    return {
        "duration_ok": duration_ok,
        "final_tempo_hit": tempo_ok,
        "final_d_hit": dyn_ok,
        "lufs_ok": lufs_ok,
        "fail_reason": fail,
        "tech_pass": fail is None,
    }


def play_filename(t_label: str, d_label: str, d_path: str, seed_token: str, file_id: str) -> str:
    """Clause 16: {backend}_T{1|2}_D{1|2}_{prompt|envelope}_seed{...}_id{...}.wav"""
    token = "prompt" if d_path == "prompt_only" else "envelope"
    return f"{BACKEND}_{t_label}_{d_label}_{token}_seed{seed_token}_id{file_id}.wav"


def seed_token(task_index: int, motive_index: int) -> str:
    """Suno has no seed parameter: task order within the cell plus the motive slot stands in for it."""
    return f"t{task_index}m{motive_index}"


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------
def render_prompt_only(y: np.ndarray, sr: int, target_bpm: float, out_path: Path) -> dict[str, Any]:
    """d_path=prompt_only: ONE overall gain to the LUFS target, no envelope, no compressor."""
    t0 = time.perf_counter()
    aligned = loudness_align(y, sr, LUFS_TARGET, FROZEN["p90_p10_gain_change_limit_db"])
    y_final = aligned["audio"]
    meas_final = measure_array(y_final, sr, target_bpm=target_bpm)
    write_wav_mono(out_path, y_final, sr)
    return {
        "d_path": "prompt_only",
        "lufs": {k: v for k, v in aligned.items() if k != "audio"},
        "meas_final": {k: v for k, v in meas_final.items() if k not in {"mono", "_beat_times"}},
        "out_path": str(out_path),
        "post_wall_time_sec": time.perf_counter() - t0,
    }


def render_envelope(y: np.ndarray, sr: int, d_label: str, target_bpm: float, out_path: Path) -> dict[str, Any]:
    rendered = render_d_and_lufs(y, sr, d_label, ENVELOPE_DEPTH_DB[d_label], LUFS_TARGET, target_bpm, out_path)
    rendered["lufs"] = {k: v for k, v in rendered["lufs"].items() if k != "audio"}
    return rendered


# ---------------------------------------------------------------------------
# one candidate
# ---------------------------------------------------------------------------
def build_play_row(
    *,
    file_id: str,
    master: dict[str, Any],
    t_label: str,
    d_label: str,
    d_path: str,
    rendered: dict[str, Any],
    judged: dict[str, Any],
    role: str,
    play_path: Path,
) -> dict[str, Any]:
    """Clause 13 record for one playback file."""
    mf = rendered["meas_final"]
    lufs = rendered["lufs"]
    pre = master["pre_d_measure"]
    return {
        "file_id": file_id,
        "backend": BACKEND,
        "stage": master["stage"],
        "role": role,  # "cell" = follows the prompt intent (counts in the cell); "pair" = forced attribution copy
        "condition": f"{t_label}{d_label}",
        "t_label": t_label,
        "d_label": d_label,
        "master_id": master["master_id"],
        "d_path": d_path,
        "cell_prompted": f"{t_label}{d_label}" if role == "cell" else master["cell"],
        "attempt_index": master["attempt_index"],
        "candidate_index": master["candidate_index"],
        "task_id": master["task_id"],
        "credits_spent_task": master["credits_spent_task"],
        "credits_attempt_share": master["credits_attempt_share"],
        "post_wall_time_sec": rendered["post_wall_time_sec"],
        "seed_token": master["seed_token"],
        "seed_note": "Suno has no seed parameter; token = task order in cell + motive slot",
        "motive": master["motive"],
        "prompt": master["prompt"],
        "model": master["model"],
        "trim": master["trim"],
        "splice_or_loop_used": master["trim"].get("status") == "looped",
        "loop_repeat_count": master["trim"].get("repeat_count"),
        "pre_d_path": master["pre_d_path"],
        "pre_d_measure": pre,
        "bpm_pre_d": pre["bpm"],
        "p90_p10_pre_d": pre["p90_p10"],
        "lufs_pre_d": pre["lufs_integrated"],
        "final_measure": mf,
        "bpm_final": mf["bpm"],
        "p90_p10_final": mf["p90_p10"],
        "lufs_final": mf["lufs_integrated"],
        "lufs_align": lufs,
        "gain_db": lufs.get("gain_db"),
        "envelope": {k: rendered.get(k) for k in ("depth_db", "period_sec", "phase_rad", "envelope_kind", "env_db_min", "env_db_max")}
        if d_path == "envelope" else None,
        "raw_tempo_hit": master["raw_t_hit"],
        "raw_d_hit": d_hit(pre["p90_p10"], d_label),
        "half_or_double_screen_final": mf.get("half_or_double_screen"),
        "needs_human_tempo_review": master["needs_human_tempo_review"],
        **judged,
        "vocal_human": "pending",
        "instrumentation_human": "pending",
        "drift_flag": None,
        "drift_note": "pending: Suno drift thresholds are frozen after the probe batch",
        "play_path": str(play_path),
        "play_filename": play_path.name,
        "play_sha256": sha256_file(play_path) if play_path.exists() else None,
        "script_version": SCRIPT_VERSION,
        "script_sha256": this_script_hash(),
        "measure_script_sha256": ace_measure_hash(),
    }


def process_candidate(
    mp3_path: Path,
    job: dict[str, Any],
    candidate_index: int,
    task_meta: dict[str, Any],
    stage: str,
    out_root: Path = SUNO_OUT,
) -> dict[str, Any]:
    """Run the whole flow for one downloaded song. Returns master record, cell play rows and pair rows."""
    dirs = stage_dirs(stage, out_root)
    cell = job["cell"]
    t_label, intent_d = cell[:2], cell[2:]
    target_bpm = T_TARGETS[t_label]
    task_id = task_meta["task_id"]
    task_index = int(job["task_index_in_cell"])
    master_id = f"S{stage}_{cell}_t{task_index}_c{candidate_index}_{task_id[:8]}"
    n_ret = max(1, int(task_meta.get("n_returned") or 1))
    credits_task = task_meta.get("credits_spent")

    master: dict[str, Any] = {
        "master_id": master_id,
        "backend": BACKEND,
        "stage": stage,
        "cell": cell,
        "t_label": t_label,
        "intended_d_label": intent_d,
        "target_bpm": target_bpm,
        "attempt_index": job["attempt_index"],
        "candidate_index": candidate_index,
        "task_id": task_id,
        "credits_spent_task": credits_task,
        "credits_attempt_share": (credits_task / n_ret) if is_finite(credits_task) else None,
        "motive": job["motive"],
        "motive_index": job["motive_index"],
        "seed_token": job.get("seed_token") or seed_token(task_index, job["motive_index"]),
        "origin": job.get("origin", "probe"),
        "prompt": job["prompt"],
        "model": job["model"],
        "dynamics_intent": job["dynamics_intent"],
        "source_mp3": str(mp3_path),
        "source_sha256": sha256_file(mp3_path),
        "script_version": SCRIPT_VERSION,
        "script_sha256": this_script_hash(),
        "measure_script_sha256": ace_measure_hash(),
    }

    # 1. decode, trim
    t0 = time.perf_counter()
    loaded = load_mono(mp3_path)
    y_full, sr = loaded["mono"], loaded["sr"]
    dec_path = dirs["raw_decoded"] / f"{master_id}.wav"
    write_wav_mono(dec_path, y_full, sr)
    master.update({
        "decoded_path": str(dec_path),
        "source_duration_sec": loaded["source_duration_sec"],
        "source_sr": loaded["source_sr"],
        "n_channels_source": loaded["n_channels_source"],
        "resample_algo": loaded["resample_algo"],
    })
    full_bpm = estimate_bpm(y_full, sr)
    grid_bpm = float(full_bpm["bpm"])
    if not is_finite(grid_bpm) or grid_bpm <= 0:
        grid_bpm = float(target_bpm)
    window = trim_window(loaded["duration_sec"], full_bpm["beat_times"], grid_bpm, allow_loop=bool(job.get("allow_loop")))
    master["trim"] = window
    master["trim_wall_time_sec"] = time.perf_counter() - t0

    if window["status"] in {"too_short", "insufficient_after_first_beat"}:
        master.update({
            "duration_ok": False,
            "raw_t_hit": False,
            "t_qualified": False,
            "fail_reason": "duration_out_of_range",
            "needs_human_tempo_review": False,
            "plays": [],
        })
        dump(dirs["logs"] / f"{master_id}_master.json", master)
        return {"master": master, "plays": [], "pairs": []}

    y60 = cut(y_full, sr, window)

    # 2. raw (pre_d) measurement
    pre_path = dirs["pre_d"] / f"{master_id}.wav"
    write_wav_mono(pre_path, y60, sr)
    pre = measure_array(y60, sr, target_bpm=target_bpm)
    pre.pop("_beat_times", None)
    octave = octave_check(pre_path, float(pre["bpm"])) if is_finite(pre["bpm"]) and pre["bpm"] > 0 else {}
    screen = pre["half_or_double_screen"]
    raw_t_ok = t_hit(pre["bpm"], screen, t_label)
    master.update({
        "pre_d_path": str(pre_path),
        "pre_d_sha256": sha256_file(pre_path),
        "pre_d_measure": pre,
        "octave_check": octave,
        "duration_ok": abs(pre["duration_sec"] - 60.0) <= DURATION_TOL_SEC,
        "raw_t_hit": raw_t_ok,
        "raw_d_hit_intended": d_hit(pre["p90_p10"], intent_d),
        "needs_human_tempo_review": bool(screen in BAD_SCREENS or octave.get("octave_ambiguous")),
    })
    dump(dirs["measures"] / f"{master_id}_pre_d.json", pre)

    if not raw_t_ok:
        master.update({
            "t_qualified": False,
            "fail_reason": "half_or_double_time" if screen in BAD_SCREENS else "bpm_out_of_band",
            "plays": [],
        })
        dump(dirs["logs"] / f"{master_id}_master.json", master)
        return {"master": master, "plays": [], "pairs": []}

    master["t_qualified"] = True
    master["fail_reason"] = None

    # 3-4. D path, playback file that follows the prompt intent
    # both_d: the master feeds its D1 file to the D1 cell and its D2 file to the D2 cell (spec clause 77).
    # Each D follows clause 60 on its own: prompt_only if the raw P90-P10 already sits in that box, else envelope.
    other_d = "D2" if intent_d == "D1" else "D1"
    intents = [intent_d] + ([other_d] if job.get("both_d") else [])
    d_paths = {lab: decide_d_path(raw_t_ok, pre["p90_p10"], lab) for lab in intents}
    d_path = d_paths[intent_d]
    master["d_path"] = d_path
    master["d_path_by_d"] = d_paths
    plays: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    renders: dict[str, tuple[dict[str, Any], dict[str, Any], str, Path]] = {}

    def finish(d_label: str, path_kind: str, role: str, tmp: Path, rendered: dict[str, Any]) -> dict[str, Any]:
        judged = evaluate_play(rendered["meas_final"], rendered["lufs"], t_label, d_label)
        # a forced pair copy never shares an id with the cell file (they can differ in d_path)
        fid = f"{master_id}_{d_label}" if role == "cell" else f"{master_id}_{d_label}_env"
        name = play_filename(t_label, d_label, path_kind, master["seed_token"], fid)
        if role == "cell":
            dest_dir = dirs["accept"] if judged["tech_pass"] else dirs["reject"]
        else:
            dest_dir = dirs["paired"]
        dest = dest_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tmp, dest)
        row = build_play_row(
            file_id=fid, master=master, t_label=t_label, d_label=d_label, d_path=path_kind,
            rendered=rendered, judged=judged, role=role, play_path=dest,
        )
        dump(dirs["logs"] / f"{fid}__{role}.json", row)
        dump(dirs["measures"] / f"{fid}__{role}.json", rendered["meas_final"])
        return row

    tmp_dir = dirs["measures"]
    for lab in intents:
        path_kind = d_paths[lab]
        if path_kind == "prompt_only":
            tmp = tmp_dir / f"{master_id}_{lab}_prompt_tmp.wav"
            rendered = render_prompt_only(y60, sr, target_bpm, tmp)
        else:
            tmp = tmp_dir / f"{master_id}_{lab}_env_tmp.wav"
            rendered = render_envelope(y60, sr, lab, target_bpm, tmp)
        cell_row = finish(lab, path_kind, "cell", tmp, rendered)
        plays.append(cell_row)
        if path_kind == "envelope":
            renders[lab] = (rendered, cell_row, path_kind, tmp)
        else:
            tmp.unlink(missing_ok=True)

    # 6. forced D1 / D2 envelope copies for attribution pairs (always the envelope path)
    for lab in ("D1", "D2"):
        if lab in renders:
            rend, row, _, tmp_reuse = renders[lab]
            # reuse the identical render for the pair copy
            judged = evaluate_play(rend["meas_final"], rend["lufs"], t_label, lab)
            name = play_filename(t_label, lab, "envelope", master["seed_token"], row["file_id"])
            dest = dirs["paired"] / name
            shutil.copy2(tmp_reuse, dest)
            pair_row = build_play_row(
                file_id=row["file_id"], master=master, t_label=t_label, d_label=lab, d_path="envelope",
                rendered=rend, judged=judged, role="pair", play_path=dest,
            )
            dump(dirs["logs"] / f"{row['file_id']}__pair.json", pair_row)
            pairs.append(pair_row)
            continue
        tmp_p = tmp_dir / f"{master_id}_{lab}_pair_tmp.wav"
        rend = render_envelope(y60, sr, lab, target_bpm, tmp_p)
        pairs.append(finish(lab, "envelope", "pair", tmp_p, rend))
        tmp_p.unlink(missing_ok=True)
    for _, (_, _, _, tmp_reuse) in renders.items():
        tmp_reuse.unlink(missing_ok=True)

    master["plays"] = [p["file_id"] for p in plays]
    master["pair_files"] = [p["file_id"] for p in pairs]
    master["homologous_pair_ok"] = bool(len(pairs) == 2 and all(p["tech_pass"] for p in pairs))
    dump(dirs["logs"] / f"{master_id}_master.json", master)
    return {"master": master, "plays": plays, "pairs": pairs}


# ---------------------------------------------------------------------------
# batch driver
# ---------------------------------------------------------------------------
def read_task_log(stage: str, log_file: Path = LOG_FILE) -> list[dict[str, Any]]:
    """Join submitted and downloaded log lines by task id for the given stage."""
    submitted: dict[str, dict[str, Any]] = {}
    downloaded: dict[str, dict[str, Any]] = {}
    for line in log_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("stage") != stage:
            continue
        if rec.get("status") == "submitted":
            submitted[rec["task_id"]] = rec
        elif rec.get("status") == "downloaded":
            downloaded[rec["task_id"]] = rec
    tasks = []
    for tid, dl in downloaded.items():
        sub = submitted.get(tid)
        if sub is None:
            continue
        tasks.append({"job": sub, "task_meta": {**sub, "n_returned": dl.get("n_returned"), "songs": dl["songs"], "completion_wait_sec": dl.get("completion_wait_sec")}})
    return tasks


def run(stage: str, force: bool, cells: Optional[list[str]], both_d: bool = False, allow_loop: bool = False) -> None:
    dirs = stage_dirs(stage)
    tasks = read_task_log(stage)
    if not tasks:
        raise SystemExit(f"no downloaded tasks for stage {stage!r} in {LOG_FILE}")
    masters, plays, pairs = [], [], []
    for item in sorted(tasks, key=lambda t: (t["job"]["cell"], t["job"]["task_index_in_cell"])):
        job, meta = item["job"], item["task_meta"]
        if cells and job["cell"] not in cells:
            continue
        job = {**job, "both_d": both_d or bool(job.get("both_d")), "allow_loop": allow_loop or bool(job.get("allow_loop"))}
        for song in meta["songs"]:
            idx = int(song["candidate_index"])
            mid = f"S{stage}_{job['cell']}_t{job['task_index_in_cell']}_c{idx}_{meta['task_id'][:8]}"
            mfile = dirs["logs"] / f"{mid}_master.json"
            if mfile.exists() and not force:
                print(f"skip (done) {mid}", flush=True)
                res = {"master": json.loads(mfile.read_text(encoding="utf-8")), "plays": [], "pairs": []}
                for fid in res["master"].get("plays", []):
                    res["plays"].append(json.loads((dirs["logs"] / f"{fid}__cell.json").read_text(encoding="utf-8")))
                for fid in res["master"].get("pair_files", []):
                    res["pairs"].append(json.loads((dirs["logs"] / f"{fid}__pair.json").read_text(encoding="utf-8")))
            else:
                print(f"processing {mid}", flush=True)
                t0 = time.perf_counter()
                res = process_candidate(ROOT / song["file"], job, idx, meta, stage)
                m = res["master"]
                print(
                    f"  -> bpm={m.get('pre_d_measure', {}).get('bpm')} t_ok={m.get('raw_t_hit')} "
                    f"d_path={m.get('d_path')} fail={m.get('fail_reason')} "
                    f"cell_pass={[p['tech_pass'] for p in res['plays']]} ({time.perf_counter() - t0:.0f}s)",
                    flush=True,
                )
            masters.append(res["master"])
            plays.extend(res["plays"])
            pairs.extend(res["pairs"])
    dump(SUNO_OUT / "logs" / f"{stage}_records.json", {
        "stage": stage,
        "script_version": SCRIPT_VERSION,
        "frozen_reused_from_ace_step": FROZEN,
        "masters": masters,
        "plays": plays,
        "pairs": pairs,
    })
    print(f"wrote {SUNO_OUT / 'logs' / (stage + '_records.json')}: masters={len(masters)} plays={len(plays)} pairs={len(pairs)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="probe")
    ap.add_argument("--force", action="store_true", help="redo candidates that already have a master record")
    ap.add_argument("--cells", nargs="*", default=None)
    ap.add_argument("--both-d", action="store_true", help="make a D1 and a D2 file from each master")
    ap.add_argument("--allow-loop", action="store_true", help="loop whole bars when the song is shorter than 60 s")
    args = ap.parse_args()
    run(args.stage, args.force, args.cells, args.both_d, args.allow_loop)


if __name__ == "__main__":
    main()
