"""实验C · V0/V1/V2 闭环选曲策略、隔离防泄漏与单场终点汇总（复用实验B双输出模型）。

依据：《实验C_新曲收益和闭环迭代技术规定.docx》§四、§五、§八、§九、§十、§十一。
要点：
- 直接复用 eeg_expb_model.py 的高斯线性双输出模型（V1 关闭跨输出共享、V2 打开）及 assert_no_future；
- 选曲决策严格只使用实测特征路径（decision_input_version='measured'），提示词路径仅作消融记录；
- 探索阶段使用 预测均值 + κ × 预测标准差（UCB），冻结验收阶段使用 预测均值（κ=0）；
- C1 仅可见 C0 共同校准历史（不读 C1 其他策略轮次）；C2 的 V1 与 V2 探索历史严格双向隔离；
- 跨听者统计汇总（Δ 中位数/IQR/bootstrap 区间）按约定后续另写分析脚本，本模块只产出单场完整记录。
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import eeg_expb_model as model_mod
import eeg_expb_observations as obs
import eeg_expc_protocol as proto


def assert_history_isolation(
    pool_rounds: Sequence[Mapping[str, Any]],
    stage: str,
    arm: str,
    *,
    include_own_c1: bool = False,
) -> None:
    """强制检查 C1 同历史与 C2 臂间隔离约束；任何违规立即抛错（§八、§九、§十四）。"""
    if stage not in ("C1", "C2"):
        raise ValueError(f"闭环选曲仅适用于 C1 或 C2，收到 stage={stage!r}")
    if arm not in proto.STRATEGIES:
        raise ValueError(f"未知策略版本：{arm!r}")
    for r in pool_rounds:
        r_stage = r.get("stage")
        r_arm = r.get("arm")
        if r_stage == "C0":
            continue
        if stage == "C1":
            raise ValueError(f"C1 隔离违规：只允许使用 C0 历史，却包含 {r.get('round_id')} (stage={r_stage})")
        if arm == "V0":
            raise ValueError(f"V0 固定策略不应依赖个人探索历史：{r.get('round_id')}")
        if r_stage == "C2" and r_arm == arm:
            continue
        if include_own_c1 and r_stage == "C1" and r_arm == arm:
            continue
        raise ValueError(
            f"C2 臂间隔离违规：当前为 {arm}，却出现来自 {r_stage}/{r_arm} 的轮次 {r.get('round_id')}"
        )


def select_isolated_rounds(
    all_rounds: Sequence[Mapping[str, Any]],
    current_order: int,
    stage: str,
    arm: str,
    *,
    include_own_c1: bool = False,
) -> list[dict[str, Any]]:
    """从全量轮次中筛出对当前 (stage, arm, current_order) 合法可见的有效音乐历史轮次。"""
    selected: list[dict[str, Any]] = []
    for r in all_rounds:
        if r["order"] >= current_order:
            continue
        if r.get("invalid") or r.get("superseded_by"):
            continue
        if r.get("kind") != "music" or not obs.is_round_predictable(r):
            continue
        r_stage = r.get("stage")
        r_arm = r.get("arm")
        if r_stage == "C0":
            selected.append(dict(r))
        elif stage == "C2" and r_stage == "C2" and r_arm == arm:
            selected.append(dict(r))
        elif stage == "C2" and include_own_c1 and r_stage == "C1" and r_arm == arm:
            selected.append(dict(r))
    assert_history_isolation(selected, stage, arm, include_own_c1=include_own_c1)
    model_mod.assert_no_future(selected, current_order)
    return selected


def build_arm_history(
    all_rounds: Sequence[Mapping[str, Any]],
    current_order: int,
    stage: str,
    arm: str,
    silence_ref: Mapping[str, Any],
    *,
    include_own_c1: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """返回 (用于模型训练的历史特征列表, 对应的原始隔离轮次列表)。"""
    raw_pool = select_isolated_rounds(
        all_rounds, current_order, stage, arm, include_own_c1=include_own_c1,
    )
    hist = obs.build_history(raw_pool, current_order, silence_ref)
    model_mod.assert_no_future(hist, current_order)
    return hist, raw_pool


def estimate_cell_x(
    cell: str,
    visible_rounds: Sequence[Mapping[str, Any]],
    freeze: Mapping[str, Any],
) -> tuple[dict[str, dict[str, float]], str]:
    """用已播放有效曲目的实测分布估计各格可实现特征 x；无历史样本时回退先验中心并打标（§五）。"""
    played = [
        r["track"]["measured"] for r in visible_rounds
        if r.get("cell") == cell and (r.get("track") or {}).get("measured")
    ]
    prior = freeze["cell_prior_centers"][cell]
    if played:
        mean_t = sum(float(m["bpm"]) for m in played) / len(played)
        mean_d = sum(float(m["p90_p10"]) for m in played) / len(played)
        measured_x = {"T": mean_t, "D": mean_d}
        source = f"empirical_played(n={len(played)})"
    else:
        measured_x = {"T": float(prior["measured"]["T"]), "D": float(prior["measured"]["D"])}
        source = "fallback_prior_cell_center"
    return {"measured": measured_x, "prompt": dict(prior["prompt"])}, source


def _is_cell_feasible(cell: str, freeze: Mapping[str, Any]) -> bool:
    feasible = set(freeze.get("feasible_cells") or [])
    unachievable = set(freeze.get("unachievable_cells") or [])
    return cell in feasible and cell not in unachievable


def _eval_candidates(
    freeze: Mapping[str, Any],
    arm: str,
    input_version: str,
    history: Sequence[Mapping[str, Any]],
    visible_rounds: Sequence[Mapping[str, Any]],
    pre_score: float,
    candidate_order: int,
    round_id: str,
    silence_ref: Mapping[str, Any],
    kappa: float,
) -> tuple[list[dict[str, Any]], list[str]]:
    model = freeze["model"]
    flags: list[str] = []
    cands: list[dict[str, Any]] = []
    variant = "V1" if arm == "V0" else arm
    for cell in proto.CELLS:
        feasible = _is_cell_feasible(cell, freeze)
        x_pair, x_src = estimate_cell_x(cell, visible_rounds, freeze)
        if x_src == "fallback_prior_cell_center":
            flags.append(f"prior_x_fallback:{cell}")
        cand_obj = {"round_id": round_id, "order": candidate_order, "x": x_pair, "pre_score": pre_score}
        pred = model_mod.predict_y(model, variant, input_version, history, cand_obj)
        epistemic = math.sqrt(max(0.0, pred["sd"] ** 2 - model["noise_sd"]["y"] ** 2))
        ucb = None
        if feasible and arm != "V0":
            ucb = pred["mean"] + kappa * pred["sd"]
        cands.append({
            "cell": cell,
            "feasible": feasible,
            "x_source": x_src,
            "x": x_pair[input_version],
            "mean": pred["mean"],
            "sd": pred["sd"],
            "epistemic_sd": epistemic,
            "lo": pred["lo"],
            "hi": pred["hi"],
            "mass": pred["mass"],
            "raw_mean": pred["mean"] + silence_ref["y"],
            "ucb_score": ucb,
            "coef_y": pred["coef_y"],
            "coef_z": pred["coef_z"],
            "n_y_obs": pred["n_y_obs"],
            "n_z_obs": pred["n_z_obs"],
        })
    return cands, sorted(set(flags))


def decide_next_cell(
    freeze: Mapping[str, Any],
    *,
    arm: str,
    stage: str,
    stage_role: str,
    all_rounds: Sequence[Mapping[str, Any]],
    silence_ref: Mapping[str, Any],
    pre_score: float,
    candidate_order: int,
    round_id: str,
    include_own_c1: bool = False,
) -> dict[str, Any]:
    """闭环单步决策：按策略版本与阶段角色选出下一轮目标声学区域 a，并生成可审计快照哈希。"""
    model = freeze["model"]
    model_mod.validate_model(model)
    pol = freeze["policy"]
    if pol.get("decision_input_version") != "measured":
        raise ValueError("规定 §十一：主闭环决策必须使用 measured 实测特征路径。")

    if arm == "V0":
        history: list[dict[str, Any]] = []
        visible_rounds: list[dict[str, Any]] = []
        kappa_used = 0.0
    else:
        history, visible_rounds = build_arm_history(
            all_rounds, candidate_order, stage, arm, silence_ref, include_own_c1=include_own_c1,
        )
        kappa_used = float(pol["kappa"]) if stage_role == "explore" else 0.0

    cands, quality_flags = _eval_candidates(
        freeze, arm, "measured", history, visible_rounds, pre_score,
        candidate_order, round_id, silence_ref, kappa_used,
    )
    feasible_cands = [c for c in cands if c["feasible"]]
    if not feasible_cands:
        raise RuntimeError("没有可实现（feasible）的声学区域，无法进行闭环选曲。")

    if arm == "V0":
        selected_cell = pol["v0_default_cell"]
        if not _is_cell_feasible(selected_cell, freeze):
            raise ValueError(f"V0 默认群体区域 {selected_cell!r} 不可实现，拒绝选曲。")
        reason = f"V0固定群体默认区域（{selected_cell}），不随个人历史更新"
    else:
        chosen = max(
            feasible_cands,
            key=lambda c: (round(float(c["ucb_score"]), 12), -proto.CELLS.index(c["cell"])),
        )
        selected_cell = chosen["cell"]
        mode_txt = f"探索最大化 mean + {kappa_used:g}*sd" if kappa_used > 0 else "预算耗尽/冻结最大化预测均值"
        reason = f"{arm}({stage_role}) {mode_txt}，选中 {selected_cell}（score={chosen['ucb_score']:.3f}）"

    ablation_prompt: list[dict[str, Any]] = []
    if pol.get("run_prompt_ablation_log") and arm != "V0":
        ablation_prompt, _ = _eval_candidates(
            freeze, arm, "prompt", history, visible_rounds, pre_score,
            candidate_order, round_id, silence_ref, kappa_used,
        )

    history_ids = [h["round_id"] for h in history]
    n_y = cands[0]["n_y_obs"] if arm != "V0" else 0
    n_z = cands[0]["n_z_obs"] if arm != "V0" else 0
    if arm == "V2" and any(h.get("z_star") is None or h.get("z_weight", 0) <= 0 for h in history):
        quality_flags.append("partial_or_skipped_eeg_in_v2_history")
    if silence_ref.get("flags"):
        quality_flags.extend(f"silence:{f}" for f in silence_ref["flags"])

    params_hash = model_mod.hash_object(model)
    snapshot = {
        "protocol_id": proto.PROTOCOL_ID,
        "model_version": model["version"],
        "params_hash": params_hash,
        "stage": stage,
        "stage_role": stage_role,
        "arm": arm,
        "decision_input_version": "measured",
        "kappa": kappa_used,
        "round_id": round_id,
        "candidate_order": candidate_order,
        "pre_score": pre_score,
        "history_round_ids": history_ids,
        "silence_ref": dict(silence_ref),
        "candidates": [
            {k: c[k] for k in ("cell", "feasible", "x", "mean", "sd", "lo", "hi", "ucb_score", "coef_y", "coef_z")}
            for c in cands
        ],
        "selected_cell": selected_cell,
    }
    return {
        "stage": stage,
        "stage_role": stage_role,
        "arm": arm,
        "decision_input_version": "measured",
        "kappa": kappa_used,
        "selected_cell": selected_cell,
        "selection_reason": reason,
        "candidates": cands,
        "ablation_prompt_candidates": ablation_prompt,
        "ablation_used_for_decision": False,
        "history_round_ids": history_ids,
        "n_history_rounds": len(history_ids),
        "n_y_obs": n_y,
        "n_z_obs": n_z,
        "silence_ref": dict(silence_ref),
        "model_version": model["version"],
        "params_hash": params_hash,
        "snapshot_hash": model_mod.hash_object(snapshot),
        "quality_flags": sorted(set(quality_flags)),
    }


def _valid_eval_round(rounds: Sequence[Mapping[str, Any]], stage: str, arm: str, role: str) -> Mapping[str, Any] | None:
    return next(
        (r for r in rounds if r.get("stage") == stage and r.get("arm") == arm and r.get("stage_role") == role
         and not r.get("invalid") and not r.get("superseded_by")),
        None,
    )


def _diff(a: Mapping[str, Any] | None, b: Mapping[str, Any] | None, field: str) -> float | None:
    if a is None or b is None:
        return None
    va, vb = a.get(field), b.get(field)
    return None if va is None or vb is None else float(va) - float(vb)


def summarize_session_endpoints(freeze: Mapping[str, Any], rounds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """单听者场次终点与选区一致率汇总（跨听者 Δ 与 bootstrap 区间后续另写脚本）。"""
    c1_arms = {arm: _valid_eval_round(rounds, "C1", arm, "c1_frozen_eval") for arm in proto.STRATEGIES}
    c1_summary = {
        "arms": {
            arm: (None if r is None else {
                "round_id": r["round_id"], "cell": r.get("selected_cell"), "file_id": r.get("file_id"),
                "y": r.get("y"), "y_star": r.get("y_star"), "z_primary": (r.get("eeg") or {}).get("z"),
                "z_star": r.get("z_star"), "same_cell_with": r.get("same_cell_with", []),
            })
            for arm, r in c1_arms.items()
        },
        "delta_10_y_star": _diff(c1_arms["V1"], c1_arms["V0"], "y_star"),
        "delta_21_y_star": _diff(c1_arms["V2"], c1_arms["V1"], "y_star"),
        "delta_10_z_star": _diff(c1_arms["V1"], c1_arms["V0"], "z_star"),
        "delta_21_z_star": _diff(c1_arms["V2"], c1_arms["V1"], "z_star"),
        "v1_v2_same_cell": (
            None if c1_arms["V1"] is None or c1_arms["V2"] is None
            else c1_arms["V1"].get("selected_cell") == c1_arms["V2"].get("selected_cell")
        ),
    }

    c2_v1_eval = _valid_eval_round(rounds, "C2", "V1", "c2_frozen_eval")
    c2_v2_eval = _valid_eval_round(rounds, "C2", "V2", "c2_frozen_eval")

    def explore_cells(arm: str) -> list[dict[str, Any]]:
        return [
            {"round_id": r["round_id"], "step": r.get("explore_step"), "cell": r.get("selected_cell"),
             "file_id": r.get("file_id"), "y_star": r.get("y_star"), "z_star": r.get("z_star")}
            for r in rounds
            if r.get("stage") == "C2" and r.get("arm") == arm and r.get("stage_role") == "explore"
            and not r.get("invalid") and not r.get("superseded_by")
        ]

    v1_exp, v2_exp = explore_cells("V1"), explore_cells("V2")
    paired_flags: list[bool] = []
    if c1_summary["v1_v2_same_cell"] is not None:
        paired_flags.append(bool(c1_summary["v1_v2_same_cell"]))
    for s1, s2 in zip(v1_exp, v2_exp):
        paired_flags.append(s1["cell"] == s2["cell"])
    if c2_v1_eval is not None and c2_v2_eval is not None:
        paired_flags.append(c2_v1_eval.get("selected_cell") == c2_v2_eval.get("selected_cell"))

    thr = float(freeze["policy"]["agreement_degrade_threshold"])
    agree_rate = (sum(1 for x in paired_flags if x) / len(paired_flags)) if paired_flags else None
    downgraded = bool(agree_rate is not None and agree_rate >= thr)

    gen_attempts = sum(int(r.get("generation_attempts_count") or 0) for r in rounds)
    gen_pass = sum(1 for r in rounds if r.get("stage") in ("C1", "C2") and r.get("kind") == "music" and r.get("track"))
    fail_counts: dict[str, int] = {}
    for r in rounds:
        for att in r.get("generation_attempts") or ():
            if not att.get("pass") and att.get("fail_reason"):
                k = str(att["fail_reason"])
                fail_counts[k] = fail_counts.get(k, 0) + 1

    return {
        "c1": c1_summary,
        "c2": {
            "v1_explore": v1_exp,
            "v2_explore": v2_exp,
            "v1_eval": (
                None if c2_v1_eval is None else {
                    "round_id": c2_v1_eval["round_id"], "cell": c2_v1_eval.get("selected_cell"),
                    "file_id": c2_v1_eval.get("file_id"), "y_star": c2_v1_eval.get("y_star"),
                    "z_star": c2_v1_eval.get("z_star"),
                }
            ),
            "v2_eval": (
                None if c2_v2_eval is None else {
                    "round_id": c2_v2_eval["round_id"], "cell": c2_v2_eval.get("selected_cell"),
                    "file_id": c2_v2_eval.get("file_id"), "y_star": c2_v2_eval.get("y_star"),
                    "z_star": c2_v2_eval.get("z_star"),
                }
            ),
            "delta_21_y_star": _diff(c2_v2_eval, c2_v1_eval, "y_star"),
            "delta_21_z_star": _diff(c2_v2_eval, c2_v1_eval, "z_star"),
            "v1_v2_eval_same_cell": (
                None if c2_v1_eval is None or c2_v2_eval is None
                else c2_v1_eval.get("selected_cell") == c2_v2_eval.get("selected_cell")
            ),
        },
        "v1_v2_agreement": {
            "n_paired_decisions": len(paired_flags),
            "n_same": sum(1 for x in paired_flags if x),
            "rate": agree_rate,
            "threshold": thr,
            "decision_increment_downgraded": downgraded,
            "note": (
                "V2 与 V1 选区一致率达到预先登记阈值：按规定§四/§十，不能宣称选曲决策增量，最多定位为预测增益。"
                if downgraded else "未触发高一致率降级阈值（最终结论仍须跨听者汇总后判定）。"
            ),
        },
        "generation_cost": {
            "total_attempts": gen_attempts,
            "passed_tracks": gen_pass,
            "failed_attempts_by_reason": fail_counts,
        },
        "cross_listener_stats_note": "跨听者 Δ10/Δ21 配对差、bootstrap 区间及敏感性分析表后续另写离线分析脚本完成。",
    }
