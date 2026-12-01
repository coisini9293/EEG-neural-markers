"""实验C · 结果导出：会话 JSON、事件流、轮次/决策/生成/历元/问卷逐题 CSV、有效性说明。

只做写文件，不做任何科学计算；沿用实验B原子写与 utf-8-sig 编码（缺失值写空串）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import eeg_expb_export as expb_exp

MARKS = expb_exp.MARKS
EPOCH_FIELDS = expb_exp.EPOCH_FIELDS
STAI_FIELDS = expb_exp.STAI_FIELDS
write_json = expb_exp.write_json
write_csv = expb_exp.write_csv
epoch_rows = expb_exp.epoch_rows
stai_rows = expb_exp.stai_rows


ROUND_FIELDS = (
    ["order", "round_id", "stage", "block", "stage_role", "arm", "kind", "imported_from_expb",
     "selected_cell", "cell", "file_id", "same_cell_with", "attempt", "makeup_of", "superseded_by",
     "stai_pre", "stai_post", "y", "y_star", "z_primary", "z_star", "z_valid", "eeg_quality_weight",
     "silence_ref_y", "silence_ref_z", "silence_type", "silence_flags",
     "generation_attempts_count", "generation_failed", "generation_fail_reason",
     "measured_bpm", "measured_p90_p10", "measured_lufs",
     "invalid", "invalid_reason", "aborted", "deviations"]
    + [f"{m}_{s}" for m in MARKS for s in ("device_us", "wall_iso")]
    + [f"{p}_{k}" for p in ("pre_baseline", "stimulus") for k in ("frames", "expected_frames", "fs_hz", "max_gap_ms")]
    + ["baseline_valid_ratio", "stimulus_valid_ratio"]
)

DECISION_FIELDS = [
    "order", "round_id", "stage", "stage_role", "arm", "decision_input_version", "kappa",
    "selected_cell", "selection_reason", "file_id", "n_attempts", "generation_ok", "generation_fail_reason",
    "n_history_rounds", "n_y_obs", "n_z_obs", "history_round_ids",
    "pred_mean", "pred_lo", "pred_hi", "ucb_score", "y_star_actual", "signed_error", "abs_error", "in_interval",
    "ablation_prompt_top_cell", "ablation_prompt_top_mean", "ablation_used_for_decision",
    "quality_flags", "model_version", "params_hash", "snapshot_hash", "candidates_json",
]


def round_rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """一轮一行：阶段/策略/选区/核验/问卷/EEG/时标与质量。"""
    rows: list[dict[str, Any]] = []
    for r in payload["rounds"]:
        eeg = r.get("eeg") or {}
        sil = r.get("silence_ref") or {}
        meas = ((r.get("track") or {}).get("measured") or {})
        row: dict[str, Any] = {
            "order": r["order"], "round_id": r["round_id"], "stage": r.get("stage"), "block": r.get("block"),
            "stage_role": r.get("stage_role"), "arm": r.get("arm"), "kind": r["kind"],
            "imported_from_expb": bool(r.get("imported_from_expb")),
            "selected_cell": r.get("selected_cell"), "cell": r.get("cell"), "file_id": r.get("file_id"),
            "same_cell_with": ";".join(r.get("same_cell_with") or []),
            "attempt": r.get("attempt", 1), "makeup_of": r.get("makeup_of"), "superseded_by": r.get("superseded_by"),
            "stai_pre": (r.get("stai_pre") or {}).get("total"), "stai_post": (r.get("stai_post") or {}).get("total"),
            "y": r.get("y"), "y_star": r.get("y_star"), "z_primary": eeg.get("z"), "z_star": r.get("z_star"),
            "z_valid": eeg.get("z_valid"), "eeg_quality_weight": eeg.get("quality_weight"),
            "silence_ref_y": sil.get("y"), "silence_ref_z": sil.get("z"), "silence_type": sil.get("type"),
            "silence_flags": ";".join(sil.get("flags", [])),
            "generation_attempts_count": r.get("generation_attempts_count"),
            "generation_failed": r.get("generation_failed"),
            "generation_fail_reason": r.get("generation_fail_reason"),
            "measured_bpm": meas.get("bpm"), "measured_p90_p10": meas.get("p90_p10"), "measured_lufs": meas.get("lufs"),
            "invalid": r.get("invalid"), "invalid_reason": r.get("invalid_reason"),
            "aborted": r.get("aborted"), "deviations": ";".join(r.get("deviations", [])),
        }
        ts = r.get("timestamps") or {}
        for m in MARKS:
            st = ts.get(m) or {}
            row[m + "_device_us"] = st.get("device_us")
            row[m + "_wall_iso"] = st.get("wall_iso")
        for phase in ("pre_baseline", "stimulus"):
            q = (r.get("quality") or {}).get(phase) or {}
            row[phase + "_frames"] = q.get("frames")
            row[phase + "_expected_frames"] = q.get("expected_frames")
            row[phase + "_fs_hz"] = q.get("fs_hz")
            row[phase + "_max_gap_ms"] = q.get("max_gap_ms")
        base = eeg.get("baseline") or {}
        stim = (eeg.get("primary") or {}).get("stim_agg") or {}
        row["baseline_valid_ratio"], row["stimulus_valid_ratio"] = base.get("valid_ratio"), stim.get("valid_ratio")
        rows.append(row)
    return rows


def decision_rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """每轮闭环选曲决策一行（含全候选预测、消融记录与快照哈希）。"""
    rows: list[dict[str, Any]] = []
    for r in payload["rounds"]:
        d = r.get("decision")
        if not d:
            continue
        chosen = next((c for c in d.get("candidates", []) if c["cell"] == d["selected_cell"]), {})
        sc = d.get("score") or {}
        ab_list = [c for c in (d.get("ablation_prompt_candidates") or []) if c.get("feasible")]
        ab_top = max(ab_list, key=lambda c: float(c.get("ucb_score") or c.get("mean") or -1e9)) if ab_list else {}
        rows.append({
            "order": r["order"], "round_id": r["round_id"], "stage": d.get("stage"), "stage_role": d.get("stage_role"),
            "arm": d.get("arm"), "decision_input_version": d.get("decision_input_version"), "kappa": d.get("kappa"),
            "selected_cell": d.get("selected_cell"), "selection_reason": d.get("selection_reason"),
            "file_id": r.get("file_id"), "n_attempts": r.get("generation_attempts_count"),
            "generation_ok": not r.get("generation_failed"), "generation_fail_reason": r.get("generation_fail_reason"),
            "n_history_rounds": d.get("n_history_rounds"), "n_y_obs": d.get("n_y_obs"), "n_z_obs": d.get("n_z_obs"),
            "history_round_ids": ";".join(d.get("history_round_ids") or []),
            "pred_mean": chosen.get("mean"), "pred_lo": chosen.get("lo"), "pred_hi": chosen.get("hi"),
            "ucb_score": chosen.get("ucb_score"),
            "y_star_actual": sc.get("y_star_actual"), "signed_error": sc.get("signed_error"),
            "abs_error": sc.get("abs_error"), "in_interval": sc.get("in_interval"),
            "ablation_prompt_top_cell": ab_top.get("cell"), "ablation_prompt_top_mean": ab_top.get("mean"),
            "ablation_used_for_decision": False,
            "quality_flags": ";".join(d.get("quality_flags") or []),
            "model_version": d.get("model_version"), "params_hash": d.get("params_hash"),
            "snapshot_hash": d.get("snapshot_hash"),
            "candidates_json": json.dumps(d.get("candidates", []), ensure_ascii=False, allow_nan=False),
        })
    return rows


def result_note(payload: Mapping[str, Any]) -> str:
    """面向人的结果说明：有效性结论、阶段布局与已知局限。"""
    agree = ((payload.get("summary") or {}).get("v1_v2_agreement") or {})
    lines = [
        "实验C · 新曲收益与闭环迭代 —— 结果说明",
        "=" * 48,
        f"协议：{payload['protocol_id']}（{payload['spec']}）",
        f"插件版本：{payload['plugin_version']}    冻结版本：{payload['freeze_version']}（{payload['freeze_status']}）",
        f"模式：{payload['mode']}    阶段范围：{payload['stage_scope']}    C0来源：{payload['c0_source']}",
        f"演练：{payload['rehearsal']}    模拟数据：{payload['simulated_data']}    中途停止：{payload['aborted']}",
        f"本场是否可作为有效分析数据：{'是' if payload['valid_for_analysis'] else '否'}",
        f"说明：{payload['validity_note']}",
        f"错误：{payload['error'] or '无'}",
        "",
        "冻结清单：%d/%d 项已冻结" % (payload["freeze_checklist"]["frozen"], payload["freeze_checklist"]["total"]),
        f"C1 平衡次序：{payload['c1_order']}（拉丁方行 {payload['c1_latin_index']}）；"
        f"C2 隔离臂次序：{payload['c2_order']}（索引 {payload['c2_order_index']}）",
        f"问卷：STAI-S 20 题，题序{'每次随机打乱' if payload.get('stai_shuffled') else '未打乱'}（种子 {payload.get('stai_seed')}）。",
        f"V2/V1 选区一致率：{agree.get('n_same')}/{agree.get('n_paired_decisions')}（降级标记={agree.get('decision_increment_downgraded')}）",
        "",
        "输出文件：session.json（完整记录）、rounds.csv（轮次总表）、decisions.csv（每步选曲与快照哈希）、",
        "epochs.csv（在线θ/α历元）、stai_items.csv（问卷逐题）、events.jsonl（事件流）、capture/raw_eg23.bin。",
        "",
        "重要口径与已知局限：",
        "1. 在线 θ/α 只是近似；正式 θ/α 请用 eeg_expc_analysis.py 对 raw_eg23.bin 离线重算。",
        "2. 屏幕刷新仅有软件确认（无光电校准），游戏开始为操作员人工标注。",
        "3. 选曲主决策严格采用实测特征路径（measured），提示词路径仅作消融记录（ablation_used_for_decision=False）。",
        "4. 跨听者的 Δ10/Δ21 配对差、bootstrap 置信区间及次要/敏感性分析表后续另写离线分析脚本。",
    ]
    return "\n".join(lines) + "\n"


def write_outputs(folder: Path | str, payload: Mapping[str, Any], events: Sequence[Mapping[str, Any]]) -> list[str]:
    """原子写出实验C 会话文件夹全部派生文件。"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "session.json", payload)
    with (folder / "events.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for ev in events:
            f.write(json.dumps(ev, ensure_ascii=False, allow_nan=False) + "\n")
    write_csv(folder / "rounds.csv", ROUND_FIELDS, round_rows(payload))
    write_csv(folder / "decisions.csv", DECISION_FIELDS, decision_rows(payload))
    write_csv(folder / "epochs.csv", EPOCH_FIELDS, epoch_rows(payload))
    write_csv(folder / "stai_items.csv", STAI_FIELDS, stai_rows(payload))
    (folder / "README_RESULT.txt").write_text(result_note(payload), encoding="utf-8")
    return ["session.json", "events.jsonl", "rounds.csv", "decisions.csv", "epochs.csv", "stai_items.csv", "README_RESULT.txt"]
