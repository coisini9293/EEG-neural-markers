#!/usr/bin/env python3
"""拼接 L9 实验中因暂停产生的分段 run，生成可分析的完整会话。

规则（基于 2026-11-23 实测分段）：
- S07: opm15（R1–R3 完整 + R4 做到 stimulus 开头中断）
       + 4rafv（快进 R1–R3 + 重做完整 R4 stimulus/stai_post）
       → 合并为新 run；原分段移入 _fragments
- S08: 单次完整，无需拼接
- S09: szgy3/91zxl 为中断/废段；aclo8 为完整重跑 → 仅归档碎片
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"
REVERSE_ITEMS = {1, 3, 5}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def _score_stai(answers: dict[str, Any]) -> tuple[int, list[dict]]:
    detail: list[dict] = []
    total = 0
    for i in range(1, 7):
        raw = int(answers[str(i)])
        rev = i in REVERSE_ITEMS
        scored = (6 - raw) if rev else raw
        detail.append({"id": i, "raw": raw, "scored": scored, "reverse": rev})
        total += scored
    return total, detail


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _stai_complete_map(stai_rows: list[dict], prefer_total: dict[tuple[int, str], int]) -> dict[tuple[int, str], dict]:
    """取每轮每表 complete=True 且总分匹配 submit 的最后一条。"""
    chosen: dict[tuple[int, str], dict] = {}
    for row in stai_rows:
        if not row.get("complete"):
            continue
        key = (int(row["round_index"]), str(row["form"]))
        expected = prefer_total.get(key)
        total = row.get("scored_total")
        if expected is not None and total != expected:
            continue
        chosen[key] = row
    return chosen


def _stai_payload(row: dict) -> dict:
    answers = row["answers"]
    total, detail = _score_stai(answers)
    # 以记录内 scored_total 为准（与采集端一致）
    if row.get("scored_total") is not None:
        total = int(row["scored_total"])
    return {"total": total, "detail": detail, "complete": True}


def _epochs_from_metrics(metrics: list[dict], round_index: int, phase: str) -> list[dict]:
    rows = [m for m in metrics if m.get("round_index") == round_index and m.get("phase") == phase]
    epochs: list[dict] = []
    if not rows:
        return epochs
    t0 = rows[0].get("t_sec", 0.0)
    for m in rows:
        epochs.append(
            {
                "t_sec": round(float(m.get("t_sec", 0.0)) - float(t0), 2),
                "beta_alpha": m.get("beta_alpha"),
                "alpha_rel": m.get("alpha_rel"),
                "snr_db": m.get("snr_db"),
                "snr_min_db": m.get("snr_min_db"),
                "active_channels": m.get("active_channels"),
                "clipped_channels": m.get("clipped_channels"),
            }
        )
    return epochs


def _phase_times(events: list[dict], round_index: int) -> dict[str, str]:
    out: dict[str, str] = {}
    for e in events:
        if e.get("type") == "phase_enter" and e.get("round_index") == round_index:
            out[str(e.get("phase"))] = e.get("t_wall_iso")
    return out


def splice_s07() -> Path:
    s07 = DATA_ROOT / "S07"
    part_a = s07 / "l9-S07-20261123-111244-opm15"
    part_b = s07 / "l9-S07-20261123-112834-4rafv"
    if not part_a.exists() or not part_b.exists():
        raise FileNotFoundError(f"S07 fragments missing: {part_a.exists()=} {part_b.exists()=}")

    out_id = "l9-S07-20261123-111244-merged"
    out_dir = s07 / out_id
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    meta_a = json.loads((part_a / "meta.json").read_text(encoding="utf-8"))
    meta_b = json.loads((part_b / "meta.json").read_text(encoding="utf-8"))
    sess_b = json.loads((part_b / "session.json").read_text(encoding="utf-8"))

    # --- EEG ---
    eeg_a = pd.read_csv(part_a / "eeg_raw16ch.csv")
    eeg_b = pd.read_csv(part_b / "eeg_raw16ch.csv")
    keep_a = ~((eeg_a["round_index"] == 4) & (eeg_a["phase"] == "stimulus"))
    keep_b = (eeg_b["round_index"] == 4) & (eeg_b["phase"].isin(["stimulus", "stai_post"]))
    eeg = pd.concat([eeg_a.loc[keep_a], eeg_b.loc[keep_b]], ignore_index=True)
    eeg.to_csv(out_dir / "eeg_raw16ch.csv", index=False)

    # --- events ---
    events_a = _load_jsonl(part_a / "events.jsonl")
    events_b = _load_jsonl(part_b / "events.jsonl")
    # A 在 R4 phase_enter stimulus 处中断；保留全部 A（含该 phase_enter），
    # 但后续分析以 EEG 为准，故丢弃 A 中不完整 stimulus 对应的后续（本来也没有）。
    # B：只保留 R4 stimulus 起的真实续录事件。
    splice_note_event = {
        "t_wall_ms": int(eeg_b.loc[keep_b, "t_wall_ms"].iloc[0]),
        "t_wall_iso": "2026-11-23T03:28:46.462Z",
        "type": "splice_join",
        "detail": {
            "from_run": part_a.name,
            "to_run": part_b.name,
            "join_round": 4,
            "join_phase": "stimulus",
            "note": "R4 stimulus 在第一段中断；第二段快进后重录完整 R4 stimulus+stai_post",
        },
    }
    events_b_keep: list[dict] = []
    take = False
    for e in events_b:
        if (
            e.get("type") == "phase_enter"
            and e.get("round_index") == 4
            and e.get("phase") == "stimulus"
        ):
            take = True
        if take:
            events_b_keep.append(e)
    # 去掉 A 末尾的不完整 R4 stimulus phase_enter（避免双 phase_enter）；
    # 改由 splice_note + B 的 phase_enter 承接。
    events_a_trim = [
        e
        for e in events_a
        if not (
            e.get("type") == "phase_enter"
            and e.get("round_index") == 4
            and e.get("phase") == "stimulus"
        )
    ]
    events = events_a_trim + [splice_note_event] + events_b_keep
    _write_jsonl(out_dir / "events.jsonl", events)

    # --- metrics ---
    metrics_a = _load_jsonl(part_a / "metrics.jsonl")
    metrics_b = _load_jsonl(part_b / "metrics.jsonl")
    metrics = [
        m
        for m in metrics_a
        if not (m.get("round_index") == 4 and m.get("phase") == "stimulus")
    ] + [
        m
        for m in metrics_b
        if m.get("round_index") == 4 and m.get("phase") in ("stimulus", "stai_post")
    ]
    _write_jsonl(out_dir / "metrics.jsonl", metrics)

    # --- stai ---
    stai_a = _load_jsonl(part_a / "stai.jsonl")
    stai_b = _load_jsonl(part_b / "stai.jsonl")
    stai = stai_a + [r for r in stai_b if r.get("round_index") == 4 and r.get("form") == "stai_post"]
    _write_jsonl(out_dir / "stai.jsonl", stai)

    submits: dict[tuple[int, str], int] = {}
    for e in events:
        if e.get("type") == "stai_submit":
            submits[(int(e["round_index"]), str(e["form"]))] = int(e["total"])
    stai_map = _stai_complete_map(stai, submits)

    # --- clock / meta ---
    shutil.copy2(part_a / "clock.json", out_dir / "clock.json")
    meta = dict(meta_a)
    meta["run_id"] = out_id
    meta["run_dir"] = str(out_dir)
    meta["saved_at_utc"] = _utc_now()
    meta["spliced_from"] = [part_a.name, part_b.name]
    meta["splice_note"] = (
        "Paused mid R4 stimulus; kept A R1-R3 + R4 pre-stimulus; "
        "appended B R4 stimulus+stai_post; discarded B fast-forward R1-R3."
    )
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # --- session.json ---
    rounds_out: list[dict] = []
    for r in sess_b["rounds"]:
        ri = int(r["round_index"])
        times = _phase_times(events, ri)
        pre = stai_map.get((ri, "stai_pre"))
        post = stai_map.get((ri, "stai_post"))
        if pre is None or post is None:
            raise RuntimeError(f"S07 missing STAI for round {ri}: pre={pre is not None} post={post is not None}")
        rounds_out.append(
            {
                "round_index": ri,
                "slot_id": r["slot_id"],
                "condition_code": r["condition_code"],
                "condition_type": r["condition_type"],
                "track_title": r["track_title"],
                "acoustic": r.get("acoustic"),
                "started_at": times.get("induce") or r.get("started_at"),
                "finished_at": times.get("stai_post") or times.get("washout"),
                "induce_mode": meta.get("induce_mode") or "external_timer",
                "stai_pre": _stai_payload(pre),
                "stai_post": _stai_payload(post),
                "baseline_epochs": _epochs_from_metrics(metrics, ri, "pre_baseline"),
                "stimulus_epochs": _epochs_from_metrics(metrics, ri, "stimulus"),
                "summary": {
                    "source": "spliced",
                    "baseline_n": len(_epochs_from_metrics(metrics, ri, "pre_baseline")),
                    "stimulus_n": len(_epochs_from_metrics(metrics, ri, "stimulus")),
                },
            }
        )

    session = {
        "id": out_id,
        "experiment": sess_b.get("experiment", "l9_orthogonal_vs_silence"),
        "schema_version": sess_b.get("schema_version", "3.0"),
        "aborted": False,
        "started_at": next(
            (e.get("t_wall_iso") for e in events if e.get("type") == "session_start"),
            meta_a.get("saved_at_utc"),
        ),
        "finished_at": next(
            (e.get("t_wall_iso") for e in reversed(events) if e.get("type") == "session_end"),
            None,
        ),
        "local_save_dir": str(out_dir),
        "subject": sess_b.get("subject"),
        "acquisition": {
            **(sess_b.get("acquisition") or {}),
            "raw_samples_recorded": int(len(eeg)),
            "spliced": True,
            "source_runs": [part_a.name, part_b.name],
        },
        "durations_sec": sess_b.get("durations_sec") or meta_b.get("durations_sec"),
        "rounds": rounds_out,
        "splice": {
            "created_at_utc": _utc_now(),
            "parts": [
                {
                    "run_id": part_a.name,
                    "kept": "R1-R3 full; R4 induce/pre_baseline/stai_pre",
                    "dropped": "R4 incomplete stimulus (~7s)",
                },
                {
                    "run_id": part_b.name,
                    "kept": "R4 stimulus + stai_post",
                    "dropped": "fast-forward R1-R3 and R4 pre-stimulus stubs",
                },
            ],
        },
    }
    (out_dir / "session.json").write_text(
        json.dumps(session, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    manifest = {
        "schema": "eeg_lab_manifest_v1",
        "saved_at_utc": _utc_now(),
        "subject_id": "S07",
        "run_id": out_id,
        "run_dir": str(out_dir),
        "files": sorted(p.name for p in out_dir.iterdir() if p.is_file()),
        "counts": {
            "eeg_rows": int(len(eeg)),
            "event_rows": len(events),
            "metric_rows": len(metrics),
            "stai_rows": len(stai),
        },
        "spliced_from": [part_a.name, part_b.name],
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 归档原分段
    frag = s07 / "_fragments"
    frag.mkdir(exist_ok=True)
    for src in (part_a, part_b):
        dst = frag / src.name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.move(str(src), str(dst))

    note = {
        "subject_id": "S07",
        "canonical_run": out_id,
        "action": "spliced",
        "fragments_dir": str(frag),
        "created_at_utc": _utc_now(),
    }
    (out_dir / "SPLICE_NOTE.json").write_text(
        json.dumps(note, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return out_dir


def archive_s09_fragments() -> Path:
    s09 = DATA_ROOT / "S09"
    keep = s09 / "l9-S09-20261123-135648-aclo8"
    frags = [
        s09 / "l9-S09-20261123-134436-szgy3",
        s09 / "l9-S09-20261123-135636-91zxl",
    ]
    if not keep.exists():
        raise FileNotFoundError(f"S09 complete run missing: {keep}")

    frag_dir = s09 / "_fragments"
    frag_dir.mkdir(exist_ok=True)
    moved: list[str] = []
    for src in frags:
        if not src.exists():
            continue
        dst = frag_dir / src.name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.move(str(src), str(dst))
        moved.append(src.name)

    # 标记 canonical
    note = {
        "subject_id": "S09",
        "canonical_run": keep.name,
        "action": "keep_complete_rerun_archive_fragments",
        "reason": (
            "szgy3 aborted mid R2 SIL; 91zxl ~9s junk restart; "
            "aclo8 is a full clean 4-round rerun — no EEG splice needed."
        ),
        "archived": moved,
        "created_at_utc": _utc_now(),
    }
    (keep / "SPLICE_NOTE.json").write_text(
        json.dumps(note, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # 确保 session 非 aborted
    sess = json.loads((keep / "session.json").read_text(encoding="utf-8"))
    if sess.get("aborted") or len(sess.get("rounds") or []) < 4:
        raise RuntimeError("S09 aclo8 unexpectedly incomplete")
    return keep


def verify_s08() -> Path:
    s08 = DATA_ROOT / "S08" / "l9-S08-20261123-132728-p8fc3"
    sess = json.loads((s08 / "session.json").read_text(encoding="utf-8"))
    if sess.get("aborted") or len(sess.get("rounds") or []) < 4:
        raise RuntimeError("S08 incomplete")
    for r in sess["rounds"]:
        if not (r.get("stai_pre") or {}).get("complete"):
            raise RuntimeError(f"S08 R{r['round_index']} missing stai_pre")
        if not (r.get("stai_post") or {}).get("complete"):
            raise RuntimeError(f"S08 R{r['round_index']} missing stai_post")
    note = {
        "subject_id": "S08",
        "canonical_run": s08.name,
        "action": "no_splice_needed",
        "created_at_utc": _utc_now(),
    }
    (s08 / "SPLICE_NOTE.json").write_text(
        json.dumps(note, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return s08


def _validate_run(rd: Path) -> dict:
    sess = json.loads((rd / "session.json").read_text(encoding="utf-8"))
    eeg = pd.read_csv(rd / "eeg_raw16ch.csv", usecols=["round_index", "phase"])
    cov = (
        eeg.groupby(["round_index", "phase"]).size().unstack(fill_value=0)
        if len(eeg)
        else None
    )
    rounds_ok = []
    for r in sess["rounds"]:
        ri = r["round_index"]
        n_base = int(((eeg["round_index"] == ri) & (eeg["phase"] == "pre_baseline")).sum())
        n_stim = int(((eeg["round_index"] == ri) & (eeg["phase"] == "stimulus")).sum())
        rounds_ok.append(
            {
                "round": ri,
                "slot": r["slot_id"],
                "stai": f"{(r.get('stai_pre') or {}).get('total')}->{(r.get('stai_post') or {}).get('total')}",
                "eeg_pre_baseline": n_base,
                "eeg_stimulus": n_stim,
                "stim_ok": n_stim >= 10000,  # ~40s@250Hz lower bound
                "base_ok": n_base >= 5000,
            }
        )
    return {
        "run_id": rd.name,
        "aborted": sess.get("aborted"),
        "n_rounds": len(sess.get("rounds") or []),
        "eeg_rows": int(len(eeg)),
        "rounds": rounds_ok,
        "phase_table": cov.to_dict() if cov is not None else {},
    }


def main() -> None:
    s08 = verify_s08()
    s07 = splice_s07()
    s09 = archive_s09_fragments()

    report = {
        "created_at_utc": _utc_now(),
        "S07": _validate_run(s07),
        "S08": _validate_run(s08),
        "S09": _validate_run(s09),
    }
    out = DATA_ROOT / "splice_report_S07_S08_S09.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
