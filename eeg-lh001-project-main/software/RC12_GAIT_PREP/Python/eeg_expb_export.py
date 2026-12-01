"""实验B · 结果导出：会话 JSON、事件流、轮次/预测/历元/问卷逐题 CSV、有效性说明。

只做写文件，不做任何科学计算；字段与规定 §十三 的汇总口径一致。
所有 CSV 使用 utf-8-sig（Excel 直接打开不乱码）；缺失值写空串，绝不写 0 或补值。
原始脑电 raw_eg23.bin 由采集线程单独写入，本模块不触碰。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

MARKS = ("game_start", "game_end", "stai_pre_submit", "baseline_start", "baseline_end",
         "stimulus_start", "stimulus_end", "stai_post_submit")


def _blank(v: Any) -> Any:
    return "" if v is None else v


def write_json(path: Path, obj: Any) -> None:
    """原子写 JSON（NaN/Inf 直接报错，避免写出非法 JSON）。"""
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: _blank(row.get(k)) for k in fields})
    temp.replace(path)


def round_rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """一轮一行：条件、曲目、各时标设备微秒、问卷、y/z、质量与偏离。"""
    rows = []
    for r in payload["rounds"]:
        eeg = r.get("eeg") or {}
        sil = r.get("silence_ref") or {}
        row = {
            "order": r["order"], "round_id": r["round_id"], "block": r["block"], "kind": r["kind"],
            "cell": r["cell"], "file_id": r["file_id"],
            "attempt": r.get("attempt", 1), "makeup_of": r.get("makeup_of"), "superseded_by": r.get("superseded_by"),
            "stai_pre": (r.get("stai_pre") or {}).get("total"), "stai_post": (r.get("stai_post") or {}).get("total"),
            "y": r.get("y"), "y_star": r.get("y_star"), "z_primary": eeg.get("z"), "z_star": r.get("z_star"),
            "z_valid": eeg.get("z_valid"), "eeg_quality_weight": eeg.get("quality_weight"),
            "silence_ref_y": sil.get("y"), "silence_ref_z": sil.get("z"), "silence_type": sil.get("type"),
            "silence_flags": ";".join(sil.get("flags", [])), "history_scope": r.get("history_scope"),
            "prediction_skipped": r.get("prediction_skipped"), "invalid": r.get("invalid"),
            "invalid_reason": r.get("invalid_reason"), "aborted": r.get("aborted"),
            "deviations": ";".join(r.get("deviations", [])),
        }
        for m in MARKS:
            st = r["timestamps"].get(m) or {}
            row[m + "_device_us"] = st.get("device_us")
            row[m + "_wall_iso"] = st.get("wall_iso")
        for phase in ("pre_baseline", "stimulus"):
            q = (r.get("quality") or {}).get(phase) or {}
            row[phase + "_frames"], row[phase + "_fs_hz"], row[phase + "_max_gap_ms"] = q.get("frames"), q.get("fs_hz"), q.get("max_gap_ms")
            row[phase + "_expected_frames"] = q.get("expected_frames")      # 应收帧数（规定 §十）
        base = (eeg.get("baseline") or {})
        stim = ((eeg.get("primary") or {}).get("stim_agg") or {})
        row["baseline_valid_ratio"], row["stimulus_valid_ratio"] = base.get("valid_ratio"), stim.get("valid_ratio")
        rows.append(row)
    return rows


ROUND_FIELDS = (["order", "round_id", "block", "kind", "cell", "file_id", "attempt", "makeup_of", "superseded_by", "stai_pre", "stai_post", "y", "y_star",
                 "z_primary", "z_star", "z_valid", "eeg_quality_weight", "silence_ref_y", "silence_ref_z", "silence_type",
                 "silence_flags", "history_scope", "prediction_skipped", "invalid", "invalid_reason", "aborted", "deviations"]
                + [f"{m}_{s}" for m in MARKS for s in ("device_us", "wall_iso")]
                + [f"{p}_{k}" for p in ("pre_baseline", "stimulus") for k in ("frames", "expected_frames", "fs_hz", "max_gap_ms")]
                + ["baseline_valid_ratio", "stimulus_valid_ratio"])

PRED_FIELDS = ["order", "round_id", "block", "variant", "input_version", "mean", "lo", "hi", "mass", "raw_mean",
               "n_history_rounds", "n_y_obs", "n_z_obs", "history_round_ids", "model_version", "snapshot_hash",
               "y_star_actual", "signed_error", "abs_error", "in_interval"]


def prediction_rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for r in payload["rounds"]:
        for p in r.get("predictions", []):
            sc = p.get("score") or {}
            rows.append({"order": r["order"], "round_id": r["round_id"], "block": r["block"], **p,
                         "history_round_ids": ";".join(p["history_round_ids"]), **sc})
    return rows


EPOCH_FIELDS = ["round_id", "stage", "t_sec", "begin_us", "end_us", "valid", "reason", "theta_alpha",
                "p_theta", "p_alpha", "p_total", "active_channels", "fs_hz"]


def epoch_rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for r in payload["rounds"]:
        for stage, key in (("baseline", "baseline_epochs"), ("stimulus", "stimulus_epochs")):
            rows.extend({"round_id": r["round_id"], "stage": stage, **e} for e in r.get(key, []))
    return rows


STAI_FIELDS = ["round_id", "when", "position", "item_id", "raw", "scored", "reverse", "total"]


def stai_rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for r in payload["rounds"]:
        for when in ("pre", "post"):
            s = r.get("stai_" + when)
            order = list((s or {}).get("item_order") or [])           # 受试者实际看到的题序（标准题号）
            for d in (s or {}).get("detail", []):
                pos = order.index(d["id"]) + 1 if d["id"] in order else None
                rows.append({"round_id": r["round_id"], "when": when, "position": pos, "item_id": d["id"], "raw": d["raw"],
                             "scored": d["scored"], "reverse": d["reverse"], "total": s["total"]})
    return rows


def result_note(payload: Mapping[str, Any]) -> str:
    """面向人的结果说明：先说这份数据能不能用，再说怎么读。"""
    lines = [
        "实验B · 相同试听历史上的前瞻预测 —— 结果说明",
        "=" * 48,
        f"协议：{payload['protocol_id']}（{payload['spec']}）",
        f"插件版本：{payload['plugin_version']}    冻结版本：{payload['freeze_version']}（{payload['freeze_status']}）",
        f"模式：{payload['mode']}    范围：{payload['scope']}    演练：{payload['rehearsal']}    模拟数据：{payload['simulated_data']}",
        f"本场是否可作为分析数据：{'是' if payload['valid_for_analysis'] else '否'}",
        f"说明：{payload['validity_note']}",
        f"是否中途停止：{payload['aborted']}    错误：{payload['error'] or '无'}",
        "",
        "冻结清单：%d/%d 项已冻结" % (payload["freeze_checklist"]["frozen"], payload["freeze_checklist"]["total"]),
        f"问卷：STAI-S 20 题，题序{'每次随机打乱' if payload.get('stai_shuffled') else '未打乱'}（种子 {payload.get('stai_seed')}，"
        "每次实际呈现顺序见 session.json 的 item_order 与 stai_items.csv 的 position 列）。",
        "补做：rounds.csv 的 makeup_of 指向被补做的原轮；superseded_by 非空表示该轮已被合格补做取代（不进历史与误差汇总）。",
        "",
        "文件：session.json 完整记录；rounds.csv 一轮一行；predictions.csv 每轮4路预测与计分；",
        "epochs.csv 在线 θ/α 历元；stai_items.csv 问卷逐题；events.jsonl 事件流；capture/raw_eg23.bin 原始帧。",
        "",
        "重要口径：",
        "1. 在线 θ/α 只是近似；正式 θ/α 请用 eeg_expb_analysis.py 对 raw_eg23.bin 离线重算。",
        "2. 预测在刺激开始前写入事件流（含快照哈希），听后问卷提交后才揭示；以事件流顺序为证据。",
        "3. 「游戏开始」为操作员人工确认，存在人工标注误差；其余时标来自设备微秒时钟。",
        "4. 超参为草案占位（未经开发集估计）时，预测结果只能用于流程检查。",
    ]
    return "\n".join(lines) + "\n"


def write_outputs(folder: Path | str, payload: Mapping[str, Any], events: Sequence[Mapping[str, Any]]) -> list[str]:
    """把一场的所有派生文件写进会话文件夹，返回文件名列表。"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "session.json", payload)
    with (folder / "events.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for ev in events:
            f.write(json.dumps(ev, ensure_ascii=False, allow_nan=False) + "\n")
    write_csv(folder / "rounds.csv", ROUND_FIELDS, round_rows(payload))
    write_csv(folder / "predictions.csv", PRED_FIELDS, prediction_rows(payload))
    write_csv(folder / "epochs.csv", EPOCH_FIELDS, epoch_rows(payload))
    write_csv(folder / "stai_items.csv", STAI_FIELDS, stai_rows(payload))
    (folder / "README_RESULT.txt").write_text(result_note(payload), encoding="utf-8")
    return ["session.json", "events.jsonl", "rounds.csv", "predictions.csv", "epochs.csv", "stai_items.csv", "README_RESULT.txt"]
