"""Orchestrate Experiment A ACE-Step arm: pre-test freeze, then formal bench."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Optional
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np

from expa_constants import (
    ACE_STEP_OUT,
    ACTIVE_RMS_DBFS_START,
    ATTEMPT_LIMIT_PER_CELL,
    BACKEND,
    CALL,
    CAPTION_TEMPLATE,
    COST_NOTE,
    D1_DEPTH_DB_START,
    D2_DEPTH_DB_START,
    DURATION_TOL_SEC,
    ENVELOPE_PERIOD_SEC,
    ENVELOPE_PHASE_RAD,
    GPU_NAME,
    INSTRUMENT_SHORTLIST,
    INSTRUMENTATION,
    MACHINE,
    MOTIVE_FAMILY,
    MOTIVE_LIBRARY,
    NEAR_ENVELOPE_LIMIT_DB,
    P90_HOP_SEC,
    P90_P10_GAIN_CHANGE_LIMIT_DB,
    P90_WIN_SEC,
    SCRIPT_VERSION,
    TARGET_SR,
    VARIANT,
)
from expa_envelope import render_d_and_lufs
from expa_measure import (
    drop_audio,
    measure_file,
    script_hash,
    sha256_file,
    write_wav_mono,
)

GEN_URL = "http://127.0.0.1:8002"
T_TARGETS = {"T1": 60, "T2": 80}


def root() -> Path:
    p = Path(ACE_STEP_OUT)
    for sub in ("raw", "pre_d", "reject", "accept", "paired", "logs", "measures"):
        (p / sub).mkdir(parents=True, exist_ok=True)
    return p


def dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def caption_for(motive: str) -> str:
    text = CAPTION_TEMPLATE.format(instrumentation=INSTRUMENTATION, motive=motive)
    if len(text) > 512:
        raise ValueError("caption exceeds 512")
    return text


def wait_generator(timeout: float = 600.0) -> dict:
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        try:
            with urlopen(Request(GEN_URL + "/health", method="GET"), timeout=5) as resp:
                last = json.loads(resp.read().decode("utf-8"))
            if last.get("ready"):
                return last
        except Exception as exc:
            last = {"ready": False, "error": str(exc)}
        time.sleep(2)
    raise TimeoutError(f"generator not ready: {last}")


def call_generate(payload: dict, timeout: float = 600.0) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(GEN_URL + "/generate", data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def short_id() -> str:
    return uuid.uuid4().hex[:10]


def percentile_interval(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def boxes_overlap(a_lo: float, a_hi: float, b_lo: float, b_hi: float) -> bool:
    return not (a_hi < b_lo or b_hi < a_lo)


def choose_nonoverlap_boxes(group_a: list[float], group_b: list[float], pad: float = 0.0) -> Optional[dict]:
    """Draw two closed intervals that cover each group's min-max (plus pad) and do not overlap.

    If padded min-max intervals overlap, return None (must change control, not widen past overlap).
    """
    if len(group_a) < 2 or len(group_b) < 2:
        return None
    a_lo, a_hi = float(min(group_a) - pad), float(max(group_a) + pad)
    b_lo, b_hi = float(min(group_b) - pad), float(max(group_b) + pad)
    if boxes_overlap(a_lo, a_hi, b_lo, b_hi):
        return None
    # Mid-point split of the gap, still covering each group's range.
    if a_hi < b_lo:
        mid = 0.5 * (a_hi + b_lo)
        return {"A": [a_lo, mid], "B": [mid, b_hi], "gap": b_lo - a_hi}
    mid = 0.5 * (b_hi + a_lo)
    return {"A": [mid, a_hi], "B": [b_lo, mid], "gap": a_lo - b_hi}


def in_box(x: float, box: list[float]) -> bool:
    return box[0] - 1e-12 <= x <= box[1] + 1e-12


def make_master(t_label: str, seed: int, motive: str, attempt_index: int, stage: str) -> dict[str, Any]:
    """Generate one 60s master, save raw + pre_d, measure raw speed/dynamics."""
    r = root()
    mid = f"M{stage}_{t_label}_s{seed}_{short_id()}"
    raw_dir = r / "raw" / stage
    raw_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": seed,
        "bpm": T_TARGETS[t_label],
        "duration": 60,
        "instrumentation": INSTRUMENTATION,
        "motive": motive,
        "caption": caption_for(motive),
        "keyscale": "A minor",
        "timesignature": "4",
        "inference_steps": CALL["inference_steps"],
        "guidance_scale": CALL["guidance_scale_requested"],
        "shift": CALL["shift"],
        "out_dir": str(raw_dir / mid),
    }
    record: dict[str, Any] = {
        "master_id": mid,
        "stage": stage,
        "t_label": t_label,
        "target_bpm": T_TARGETS[t_label],
        "seed": seed,
        "motive": motive,
        "motive_family": MOTIVE_FAMILY,
        "caption": payload["caption"],
        "attempt_index": attempt_index,
        "candidate_index": 1,
        "backend": BACKEND,
        "variant": VARIANT,
        "gpu": GPU_NAME,
        "machine": MACHINE,
        "cost_note": COST_NOTE,
        "script_version": SCRIPT_VERSION,
        "script_sha256": script_hash(),
        "ace_step_params": payload,
    }
    t0 = time.perf_counter()
    try:
        gen = call_generate(payload)
    except Exception as exc:
        record.update({
            "success": False,
            "fail_reason": "generation_error",
            "error": str(exc),
            "gen_wall_time_sec": time.perf_counter() - t0,
        })
        dump(r / "logs" / f"{mid}_gen_fail.json", record)
        return record
    record["generation"] = gen
    record["gen_wall_time_sec"] = gen.get("gen_wall_time_sec")
    if not gen.get("success") or not gen.get("wav_path"):
        record.update({"success": False, "fail_reason": "generation_error", "error": gen.get("error")})
        dump(r / "logs" / f"{mid}_gen_fail.json", record)
        return record

    src = Path(gen["wav_path"])
    raw_path = r / "raw" / f"{mid}.wav"
    shutil.copy2(src, raw_path)
    record["raw_path"] = str(raw_path)
    record["raw_sha256"] = sha256_file(raw_path)

    meas = measure_file(raw_path, target_bpm=T_TARGETS[t_label])
    pre_d_path = r / "pre_d" / f"{mid}.wav"
    write_wav_mono(pre_d_path, meas["mono"], meas["sr"])
    record["pre_d_path"] = str(pre_d_path)
    record["pre_d_sha256"] = sha256_file(pre_d_path)
    rec_m = drop_audio(meas)
    record["pre_d_measure"] = rec_m
    dur = rec_m["duration_sec"]
    duration_ok = abs(dur - 60.0) <= DURATION_TOL_SEC
    screen = rec_m["half_or_double_screen"]
    record["duration_ok"] = duration_ok
    record["half_or_double_screen"] = screen
    record["bpm_measured"] = rec_m["bpm"]
    record["p90_p10_pre_d"] = rec_m["p90_p10"]
    record["lufs_pre_d"] = rec_m["lufs_integrated"]
    record["metas_unrewritten"] = gen.get("metas_unrewritten")
    record["caption_unrewritten"] = gen.get("caption_unrewritten")
    if not duration_ok:
        record["fail_reason"] = "duration_out_of_range"
        record["t_qualified"] = False
    elif screen in {"half", "double", "third", "triple"}:
        record["fail_reason"] = "half_or_double_time"
        record["t_qualified"] = False
        record["needs_human_tempo_review"] = True
    elif screen == "unmeasurable":
        record["fail_reason"] = "bpm_out_of_band"
        record["t_qualified"] = False
    else:
        record["t_qualified"] = True  # official box applied later if freeze exists
        record["fail_reason"] = None
    record["success"] = True
    dump(r / "logs" / f"{mid}_master.json", drop_nparr(record))
    dump(r / "measures" / f"{mid}_pre_d.json", rec_m)
    return record


def drop_nparr(obj: Any) -> Any:
    return json.loads(json.dumps(obj, ensure_ascii=False, default=str))


def trial_envelopes(masters: list[dict], d1_depth: float, d2_depth: float) -> dict[str, Any]:
    """Apply candidate envelopes (no LUFS yet) and report P90-P10 only (no pyin/HPSS)."""
    from expa_envelope import apply_envelope
    from expa_measure import frame_rms_db, integrated_lufs, load_mono, p90_p10, peak_dbfs
    groups = {"D1": [], "D2": []}
    rows = []
    for m in masters:
        if not m.get("success"):
            continue
        if m.get("half_or_double_screen") in {"half", "double", "third", "triple", "unmeasurable"}:
            continue
        if not m.get("duration_ok"):
            continue
        audio = load_mono(Path(m["pre_d_path"]))
        y, sr = audio["mono"], audio["sr"]
        for lab, depth in (("D1", d1_depth), ("D2", d2_depth)):
            y_env, _env_db = apply_envelope(y, sr, depth)
            dyn = p90_p10(frame_rms_db(y_env, sr))
            p = dyn["p90_p10"]
            groups[lab].append(p)
            rows.append({
                "master_id": m["master_id"],
                "t_label": m["t_label"],
                "d_label": lab,
                "p90_p10": p,
                "lufs": integrated_lufs(y_env, sr),
                "peak_dbfs": peak_dbfs(y_env),
            })
    return {"groups": groups, "rows": rows, "d1_depth": d1_depth, "d2_depth": d2_depth}


def pick_lufs_target(rows: list[dict]) -> Optional[float]:
    """Choose a LUFS target that every pre-test envelope render can reach without clipping."""
    # For a file with LUFS L and peak P dBFS, max gain is (0 - P) , so lowest reachable? 
    # target must be >= L + (small_headroom - wait):
    # gain = target - L; peak_after = P + gain = P + target - L; need peak_after <= -1 dB headroom
    # target <= L - P - 1
    caps = []
    lufs_list = []
    for row in rows:
        lufs = row.get("lufs")
        peak = row.get("peak_dbfs")
        if lufs is None or peak is None or not np.isfinite(lufs) or not np.isfinite(peak):
            continue
        caps.append(lufs - peak - 1.0)
        lufs_list.append(lufs)
    if not caps:
        return None
    # Use the most restrictive cap, but not quieter than necessary. Prefer a round value.
    hard_cap = float(min(caps))
    # Natural median, if under the cap; else the cap.
    median = float(np.median(lufs_list))
    target = min(median, hard_cap)
    # snap down to 0.5 LUFS
    target = math.floor(target * 2.0) / 2.0
    if target > hard_cap:
        target = hard_cap
    return target


def run_pretest(n_per_tempo: int = 5, seed0: int = 2001) -> Path:
    r = root()
    wait_generator()
    log = {
        "stage": "pretest",
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cost_note": COST_NOTE,
        "gpu": GPU_NAME,
        "machine": MACHINE,
        "variant": VARIANT,
        "n_per_tempo": n_per_tempo,
        "masters": [],
    }
    attempt = 0
    masters: list[dict] = []
    # Generate until we have n_per_tempo duration-ok, not half/double masters per tempo,
    # or a generous probe budget (2x).
    budget = n_per_tempo * 2 + 2
    counts = {"T1": 0, "T2": 0}
    slot = 0
    while min(counts.values()) < n_per_tempo and slot < budget * 2:
        for t_label in ("T1", "T2"):
            if counts[t_label] >= n_per_tempo:
                continue
            seed = seed0 + slot
            motive = MOTIVE_LIBRARY[slot % len(MOTIVE_LIBRARY)]
            attempt += 1
            slot += 1
            print(f"[pretest] {t_label} seed={seed} motive={motive!r} attempt={attempt}", flush=True)
            rec = make_master(t_label, seed, motive, attempt, stage="pretest")
            masters.append(rec)
            log["masters"].append(drop_nparr({k: rec[k] for k in rec if k != "generation"}) | {"generation_ok": rec.get("success"), "metas_unrewritten": rec.get("metas_unrewritten")})
            dump(r / "logs" / "pretest_progress.json", log)
            if rec.get("duration_ok") and rec.get("half_or_double_screen") == "on_target":
                counts[t_label] += 1
            elif rec.get("duration_ok") and rec.get("half_or_double_screen") == "other":
                # still usable for drawing T boxes if later we include 'other' only when near target? keep as candidate
                counts[t_label] += 0
        # if we keep missing on_target, also accept 'other' after first pass to draw boxes? No: clause says exclude half/double then estimate tolerance from remaining. 'other' can be included in the group of that requested T, and the box is min-max. If 'other' is 70, boxes may overlap. We'll include only reasonably near-target (on_target screen uses 8%).
        if slot >= budget * 2:
            break

    return write_freeze_from_masters(masters, n_per_tempo)


def analyze_existing_pretest() -> Path:
    """Recompute T/D boxes and freeze from already generated pretest masters."""
    r = root()
    prog = load_json(r / "logs" / "pretest_progress.json")
    masters = []
    for item in prog.get("masters", []):
        mid = item.get("master_id")
        path = r / "logs" / f"{mid}_master.json"
        if path.exists():
            masters.append(load_json(path))
        else:
            masters.append(item)
    return write_freeze_from_masters(masters, n_per_tempo=prog.get("n_per_tempo", 5))


def write_freeze_from_masters(masters: list[dict], n_per_tempo: int = 5) -> Path:
    r = root()
    log = {"stage": "pretest-analyze", "n_per_tempo": n_per_tempo, "n_masters": len(masters)}
    # If not enough on_target, include 'other' that is closer to its target than to the other target.
    def usable_for_t(m: dict, t_label: str) -> bool:
        if not m.get("success") or not m.get("duration_ok"):
            return False
        if m.get("t_label") != t_label:
            return False
        sc = m.get("half_or_double_screen")
        if sc in {"half", "double", "third", "triple", "unmeasurable"}:
            return False
        bpm = m.get("bpm_measured")
        if bpm is None or not np.isfinite(bpm):
            return False
        if sc == "on_target":
            return True
        # other: only if closer to this target than the other, and within 12 BPM
        tgt = T_TARGETS[t_label]
        other = 80 if t_label == "T1" else 60
        return abs(bpm - tgt) <= 12 and abs(bpm - tgt) < abs(bpm - other)

    t1_bpms = [m["bpm_measured"] for m in masters if usable_for_t(m, "T1")]
    t2_bpms = [m["bpm_measured"] for m in masters if usable_for_t(m, "T2")]
    print("T1 usable BPMs:", t1_bpms, flush=True)
    print("T2 usable BPMs:", t2_bpms, flush=True)
    t_boxes = choose_nonoverlap_boxes(t1_bpms, t2_bpms, pad=0.0)
    t_stop = t_boxes is None
    t_stats = {"T1": percentile_interval(t1_bpms) if t1_bpms else None, "T2": percentile_interval(t2_bpms) if t2_bpms else None}

    # Envelope search on duration-ok, not half/double masters (even if later outside official T box we still use requested-T usable set)
    usable_masters = [m for m in masters if usable_for_t(m, m["t_label"])]
    depth_grid = [
        (1.0, 6.0),
        (1.5, 8.0),
        (1.5, 10.0),
        (2.0, 10.0),
        (1.0, 10.0),
        (0.8, 12.0),
        (2.0, 12.0),
        (1.5, 14.0),
    ]
    # always include starts first
    if (D1_DEPTH_DB_START, D2_DEPTH_DB_START) not in depth_grid:
        depth_grid.insert(0, (D1_DEPTH_DB_START, D2_DEPTH_DB_START))

    envelope_trials = []
    chosen = None
    for d1, d2 in depth_grid:
        trial = trial_envelopes(usable_masters, d1, d2)
        g1, g2 = trial["groups"]["D1"], trial["groups"]["D2"]
        boxes = choose_nonoverlap_boxes(g1, g2, pad=0.0) if (len(g1) >= 2 and len(g2) >= 2) else None
        trial["d_boxes"] = boxes
        trial["d1_stats"] = percentile_interval(g1) if g1 else None
        trial["d2_stats"] = percentile_interval(g2) if g2 else None
        trial["separated"] = boxes is not None
        envelope_trials.append(drop_nparr({k: trial[k] for k in trial}))
        print(f"[pretest] envelope D1={d1} D2={d2} n={len(g1)}/{len(g2)} separated={boxes is not None}", flush=True)
        if boxes is not None:
            chosen = trial
            break

    d_stop = chosen is None
    lufs_target = pick_lufs_target(chosen["rows"]) if chosen else None

    freeze = {
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "machine": MACHINE,
        "gpu": GPU_NAME,
        "cost_note": COST_NOTE,
        "autodl_hourly_cny": None,
        "backend": BACKEND,
        "variant": VARIANT,
        "code_root": r"E:\python_project\ACE-Step-1.5",
        "checkpoints_dir": r"E:\models\ace-step\checkpoints",
        "call": CALL,
        "instrumentation": INSTRUMENTATION,
        "instrument_shortlist": INSTRUMENT_SHORTLIST,
        "motive_family": MOTIVE_FAMILY,
        "motive_library": MOTIVE_LIBRARY,
        "keyscale": "A minor",
        "timesignature": "4",
        "caption_template": CAPTION_TEMPLATE,
        "p90_win_sec": P90_WIN_SEC,
        "p90_hop_sec": P90_HOP_SEC,
        "p90_p10_gain_change_limit_db": P90_P10_GAIN_CHANGE_LIMIT_DB,
        "near_envelope_limit_db": NEAR_ENVELOPE_LIMIT_DB,
        "attempt_limit_per_cell": ATTEMPT_LIMIT_PER_CELL,
        "duration_tol_sec": DURATION_TOL_SEC,
        "target_sr": TARGET_SR,
        "mono_reduce": "mean_of_channels",
        "silence_floor_dbfs_for_p90": -70.0,
        "active_rms_dbfs": ACTIVE_RMS_DBFS_START,
        "pitch_tracker": "librosa.pyin fmin=C2 fmax=C7 hop=512",
        "onset_detector": "librosa.onset.onset_detect",
        "percussion_detector": "librosa.effects.hpss then onset_detect on percussive residual; ratio = n_perc_onsets / n_all_onsets",
        "rhythm_regularity_main": "onset_to_beat_median_ms",
        "rhythm_regularity_secondary": "syncopation_score",
        "beat_interval_cv_role": "tempo_stability_only",
        "key_estimator": "chroma_cqt + Krumhansl-Kessler correlation",
        "loudness_standard": "ITU-R BS.1770 via pyloudnorm.Meter",
        "script_version": SCRIPT_VERSION,
        "script_sha256": script_hash(),
        "pretest_n_per_tempo_requested": n_per_tempo,
        "pretest_t1_bpms": t1_bpms,
        "pretest_t2_bpms": t2_bpms,
        "pretest_t_stats": t_stats,
        "t_stop": t_stop,
        "d_stop": d_stop,
        "formal_allowed": (not t_stop) and (not d_stop) and (lufs_target is not None),
        "envelope": {
            "kind": "time_only_sine",
            "period_sec": ENVELOPE_PERIOD_SEC,
            "phase_rad": ENVELOPE_PHASE_RAD,
            "d1_depth_db": None if d_stop else chosen["d1_depth"],
            "d2_depth_db": None if d_stop else chosen["d2_depth"],
            "trials": envelope_trials,
        },
        "lufs_target": lufs_target,
        "lufs_tolerance": 0.5,
        "t_boxes": None if t_stop else {"T1": t_boxes["A"], "T2": t_boxes["B"], "gap_bpm": t_boxes["gap"]},
        "d_boxes": None if d_stop else {"D1": chosen["d_boxes"]["A"], "D2": chosen["d_boxes"]["B"], "gap_db": chosen["d_boxes"]["gap"]},
        "drift_rule": "mean_pm_2sd because pretest samples per cell may be < 8; computed after formal freeze on pretest usable renders once LUFS applied if formal_allowed",
    }
    dump(r / "logs" / "pretest_rawlog.json", drop_nparr(log))
    dump(r / "logs" / "freeze.json", drop_nparr(freeze))
    # human-readable freeze note
    md = []
    md.append("# Experiment A ACE-Step pre-test freeze")
    md.append("")
    md.append(f"- Frozen at: {freeze['frozen_at']} (Asia/Shanghai / box-local)")
    md.append(f"- Machine: {MACHINE}, GPU: {GPU_NAME}")
    md.append(f"- Variant: {VARIANT}")
    md.append(f"- {COST_NOTE}")
    md.append(f"- Formal allowed: {freeze['formal_allowed']}")
    md.append(f"- T stop (overlap or not separable): {t_stop}")
    md.append(f"- D stop (overlap or not separable): {d_stop}")
    md.append(f"- T1 BPMs: {t1_bpms}")
    md.append(f"- T2 BPMs: {t2_bpms}")
    md.append(f"- T boxes: {freeze['t_boxes']}")
    md.append(f"- D boxes: {freeze['d_boxes']}")
    md.append(f"- Envelope depths D1/D2: {freeze['envelope']['d1_depth_db']}/{freeze['envelope']['d2_depth_db']}")
    md.append(f"- LUFS target: {lufs_target}")
    (r / "logs" / "freeze.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"formal_allowed": freeze["formal_allowed"], "t_stop": t_stop, "d_stop": d_stop, "t_boxes": freeze["t_boxes"], "d_boxes": freeze["d_boxes"], "lufs_target": lufs_target}, ensure_ascii=False, indent=2), flush=True)
    return r / "logs" / "freeze.json"


def load_freeze() -> dict:
    path = root() / "logs" / "freeze.json"
    if not path.exists():
        raise SystemExit("freeze.json not found; run pretest first")
    return load_json(path)


def apply_official_t_flag(master: dict, freeze: dict) -> dict:
    if not freeze.get("t_boxes"):
        master["final_t_hit"] = False
        return master
    box = freeze["t_boxes"][master["t_label"]]
    bpm = master.get("bpm_measured")
    screen = master.get("half_or_double_screen")
    if screen in {"half", "double", "third", "triple"}:
        master["final_t_hit"] = False
        master["fail_reason"] = master.get("fail_reason") or "half_or_double_time"
        master["t_qualified"] = False
        return master
    hit = bool(bpm is not None and np.isfinite(bpm) and in_box(float(bpm), box) and master.get("duration_ok"))
    master["final_t_hit"] = hit
    master["t_qualified"] = hit
    if master.get("duration_ok") and not hit and not master.get("fail_reason"):
        master["fail_reason"] = "bpm_out_of_band"
    return master


def render_cell_files(master: dict, freeze: dict, into_accept: bool) -> list[dict]:
    """From a T-qualified master, render D1 and D2 playback files."""
    r = root()
    from expa_measure import load_mono
    audio = load_mono(Path(master["pre_d_path"]))
    y, sr = audio["mono"], audio["sr"]
    outs = []
    for d_label, depth_key in (("D1", "d1_depth_db"), ("D2", "d2_depth_db")):
        depth = freeze["envelope"][depth_key]
        target_lufs = freeze["lufs_target"]
        file_id = f"{master['master_id']}_{d_label}"
        tmp_path = r / "measures" / f"{file_id}_play.wav"
        rendered = render_d_and_lufs(
            y, sr, d_label, depth, target_lufs, master["target_bpm"], tmp_path, apply_lufs=True,
        )
        meas = rendered["meas_final"]
        lufs_ok_align = bool(rendered["lufs"]["ok"])
        d_box = freeze["d_boxes"][d_label]
        other = "D2" if d_label == "D1" else "D1"
        p = meas["p90_p10"]
        d_hit = bool(np.isfinite(p) and in_box(float(p), d_box) and not in_box(float(p), freeze["d_boxes"][other]))
        lufs_box = [freeze["lufs_target"] - freeze["lufs_tolerance"], freeze["lufs_target"] + freeze["lufs_tolerance"]]
        lufs_hit = bool(lufs_ok_align and np.isfinite(meas["lufs_integrated"]) and in_box(float(meas["lufs_integrated"]), lufs_box))
        duration_ok = abs(meas["duration_sec"] - 60.0) <= DURATION_TOL_SEC
        # speed after envelope should match pre_d (no time stretch). Still record and check official T box.
        t_box = freeze["t_boxes"][master["t_label"]]
        t_hit = bool(
            np.isfinite(meas["bpm"])
            and in_box(float(meas["bpm"]), t_box)
            and meas.get("half_or_double_screen") not in {"half", "double", "third", "triple"}
        )
        fail = None
        if not duration_ok:
            fail = "duration_out_of_range"
        elif meas.get("half_or_double_screen") in {"half", "double", "third", "triple"}:
            fail = "half_or_double_time"
        elif not t_hit:
            fail = "bpm_out_of_band"
        elif not d_hit:
            fail = "d_out_of_band"
        elif not lufs_hit:
            fail = "lufs_out_of_band"
        # vocal / instrumentation left for later human/assist fields; default pending
        row = {
            "file_id": file_id,
            "backend": BACKEND,
            "t_label": master["t_label"],
            "d_label": d_label,
            "condition": f"{master['t_label']}{d_label}",
            "master_id": master["master_id"],
            "d_path": "envelope",
            "seed": master["seed"],
            "motive": master["motive"],
            "caption": master["caption"],
            "attempt_index": master["attempt_index"],
            "candidate_index": 1,
            "gen_wall_time_sec": master.get("gen_wall_time_sec"),
            "post_wall_time_sec": rendered["post_wall_time_sec"],
            "pre_d_path": master["pre_d_path"],
            "pre_d_measure": master.get("pre_d_measure"),
            "final_measure": drop_audio(meas) if "mono" in meas else meas,
            "lufs_align": rendered["lufs"],
            "envelope": {k: rendered[k] for k in ("depth_db", "period_sec", "phase_rad", "envelope_kind", "env_db_min", "env_db_max")},
            "duration_ok": duration_ok,
            "final_tempo_hit": t_hit,
            "final_d_hit": d_hit,
            "lufs_ok": lufs_hit,
            "raw_tempo_hit": master.get("final_t_hit"),
            "raw_d_hit": False,  # ACE-Step dynamics are post-processed; raw D hit expected low
            "pre_d_p90_p10": master.get("p90_p10_pre_d"),
            "vocal_human": "pending",
            "instrumentation_human": "pending",
            "fail_reason": fail,
            "script_version": SCRIPT_VERSION,
            "script_sha256": script_hash(),
            "ace_step_params": master.get("ace_step_params"),
            "generation": master.get("generation"),
        }
        # comprehensive pass currently excludes pending human fields
        tech_pass = duration_ok and t_hit and d_hit and lufs_hit and fail is None
        row["tech_pass"] = tech_pass
        name = f"{BACKEND}_{master['t_label']}_{d_label}_envelope_seed{master['seed']}_id{file_id}.wav"
        dest_dir = r / ("accept" if (into_accept and tech_pass) else "reject")
        dest = dest_dir / name
        if tmp_path.exists():
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tmp_path, dest)
            row["play_path"] = str(dest)
            row["play_sha256"] = sha256_file(dest)
        row["play_filename"] = name
        dump(r / "logs" / f"{file_id}.json", drop_nparr(row))
        dump(r / "measures" / f"{file_id}.json", drop_nparr(row["final_measure"]))
        outs.append(row)
    return outs


def run_formal(seed0: int = 3001) -> None:
    freeze = load_freeze()
    r = root()
    if not freeze.get("formal_allowed"):
        raise SystemExit("formal not allowed: T or D boxes were not separable, or LUFS target missing")
    wait_generator()
    state_path = r / "logs" / "formal_state.json"
    if state_path.exists():
        state = load_json(state_path)
    else:
        state = {
            "stage": "formal",
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cost_note": COST_NOTE,
            "attempts": {"T1": 0, "T2": 0},
            "accepted_masters": {"T1": [], "T2": []},
            "failed": [],
            "play_files": [],
            "slot": 0,
        }
    # Need 6 T-qualified masters per tempo that produce tech_pass D1 and D2 (or at least fill cells).
    # A master can fill both D cells. Prefer both-pass masters.
    def cell_counts():
        counts = {c: 0 for c in ("T1D1", "T1D2", "T2D1", "T2D2")}
        for pfile in state.get("play_files", []):
            if pfile.get("tech_pass"):
                counts[pfile["condition"]] += 1
        return counts

    while True:
        cc = cell_counts()
        need = {
            "T1": max(0, 6 - cc["T1D1"], 6 - cc["T1D2"]),
            "T2": max(0, 6 - cc["T2D1"], 6 - cc["T2D2"]),
        }
        if need["T1"] <= 0 and need["T2"] <= 0:
            break
        progressed = False
        for t_label in ("T1", "T2"):
            if need[t_label] <= 0:
                continue
            if state["attempts"][t_label] >= ATTEMPT_LIMIT_PER_CELL:
                print(f"[formal] {t_label} attempt cap reached", flush=True)
                continue
            seed = seed0 + state["slot"]
            motive = MOTIVE_LIBRARY[state["slot"] % len(MOTIVE_LIBRARY)]
            state["slot"] += 1
            state["attempts"][t_label] += 1
            attempt_index = state["attempts"][t_label]
            print(f"[formal] {t_label} attempt {attempt_index}/{ATTEMPT_LIMIT_PER_CELL} seed={seed}", flush=True)
            rec = make_master(t_label, seed, motive, attempt_index, stage="formal")
            rec = apply_official_t_flag(rec, freeze)
            dump(r / "logs" / f"{rec['master_id']}_master.json", drop_nparr(rec))
            if not rec.get("t_qualified"):
                state["failed"].append({"master_id": rec.get("master_id"), "t_label": t_label, "fail_reason": rec.get("fail_reason"), "bpm": rec.get("bpm_measured")})
                dump(state_path, drop_nparr(state))
                progressed = True
                continue
            plays = render_cell_files(rec, freeze, into_accept=True)
            rec["plays"] = [p["file_id"] for p in plays]
            both = all(p.get("tech_pass") for p in plays)
            if both:
                state["accepted_masters"][t_label].append(rec["master_id"])
            else:
                # if only one D passed, it still counts toward that cell, but we need 6 files per cell.
                # Count a cell as filled only when that play tech_pass. Keep master if any pass.
                any_pass = [p for p in plays if p.get("tech_pass")]
                if any_pass:
                    state["accepted_masters"][t_label].append(rec["master_id"])  # may overcount if only one D; handle in summary
                state["failed"].append({
                    "master_id": rec.get("master_id"),
                    "t_label": t_label,
                    "fail_reason": "partial_or_d_or_lufs",
                    "play_fails": {p["d_label"]: p.get("fail_reason") for p in plays},
                })
            state["play_files"].extend([drop_nparr({k: p[k] for k in p if k not in {"generation", "pre_d_measure"}} ) for p in plays])
            dump(state_path, drop_nparr(state))
            progressed = True
        if not progressed:
            break
        # stop if both tempos have hit attempt cap or quotas
        # Stop only when each T x D cell has 6 tech_pass files, or the attempt cap is hit.
        # Do not use len(accepted_masters): a master with only one D passing was also appended.
        cc_now = cell_counts()
        caps_hit = all(
            (cc_now[f"{t}D1"] >= 6 and cc_now[f"{t}D2"] >= 6)
            or state["attempts"][t] >= ATTEMPT_LIMIT_PER_CELL
            for t in ("T1", "T2")
        )
        if caps_hit:
            break

    summarize_formal(state, freeze)


def summarize_formal(state: dict, freeze: dict) -> None:
    r = root()
    # recount accept files from disk / state
    by_cell = {c: [] for c in ("T1D1", "T1D2", "T2D1", "T2D2")}
    for p in state.get("play_files", []):
        if p.get("tech_pass"):
            by_cell[p["condition"]].append(p)
    # homologous pairs: same master, both D tech_pass, no drift later
    pairs_force = {"T1": [], "T2": []}
    masters = {}
    for p in state.get("play_files", []):
        masters.setdefault(p["master_id"], {})[p["d_label"]] = p
    for mid, ds in masters.items():
        if "D1" in ds and "D2" in ds and ds["D1"].get("tech_pass") and ds["D2"].get("tech_pass"):
            t = ds["D1"]["t_label"]
            pairs_force[t].append(mid)

    # near-envelope speed pairs
    near = {"D1": [], "D2": []}
    limit = freeze.get("near_envelope_limit_db", 2.0)
    for d in ("D1", "D2"):
        t1s = [p for p in by_cell[f"T1{d}"]]
        t2s = [p for p in by_cell[f"T2{d}"]]
        used1, used2 = set(), set()
        for a in t1s:
            for b in t2s:
                if a["file_id"] in used1 or b["file_id"] in used2:
                    continue
                pa = a.get("final_measure", {}).get("p90_p10")
                pb = b.get("final_measure", {}).get("p90_p10")
                if pa is None or pb is None:
                    continue
                if abs(float(pa) - float(pb)) <= limit and a.get("motive") in MOTIVE_LIBRARY and b.get("motive") in MOTIVE_LIBRARY:
                    near[d].append((a["file_id"], b["file_id"], abs(float(pa) - float(pb))))
                    used1.add(a["file_id"])
                    used2.add(b["file_id"])
                    break

    summary = {
        "cost_note": COST_NOTE,
        "gpu": GPU_NAME,
        "machine": MACHINE,
        "variant": VARIANT,
        "attempts": state.get("attempts"),
        "tech_pass_counts": {k: len(v) for k, v in by_cell.items()},
        "homologous_d_pairs": {k: len(v) for k, v in pairs_force.items()},
        "homologous_d_master_ids": pairs_force,
        "near_envelope_pairs": {k: len(v) for k, v in near.items()},
        "near_envelope_list": near,
        "failed": state.get("failed"),
        "formal_complete_tech": all(len(v) >= 6 for v in by_cell.values()),
        "human_listening_pending": True,
        "autodl_hourly_cny": None,
    }
    dump(r / "logs" / "formal_summary.json", drop_nparr(summary))
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["pretest", "pretest-analyze", "formal", "summary", "health"])
    parser.add_argument("--n-per-tempo", type=int, default=5)
    parser.add_argument("--seed0-pre", type=int, default=2001)
    parser.add_argument("--seed0-formal", type=int, default=3001)
    args = parser.parse_args()
    if args.cmd == "health":
        print(wait_generator(timeout=5))
        return
    if args.cmd == "pretest":
        run_pretest(n_per_tempo=args.n_per_tempo, seed0=args.seed0_pre)
        return
    if args.cmd == "pretest-analyze":
        analyze_existing_pretest()
        return
    if args.cmd == "formal":
        run_formal(seed0=args.seed0_formal)
        return
    if args.cmd == "summary":
        freeze = load_freeze()
        state = load_json(root() / "logs" / "formal_state.json")
        summarize_formal(state, freeze)


if __name__ == "__main__":
    main()
