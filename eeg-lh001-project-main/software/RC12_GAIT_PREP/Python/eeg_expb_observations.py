"""实验B · 观测定义与静默校正（规定 §六）——纯函数，无界面、无设备。

    y  = 听前分 − 听后分            （正值 = 焦虑下降）
    y* = y − ŷ静默                  z* = z − ẑ静默
静默估计来自本人「已完成」的等长静默轮（order 小于当前轮），向群体均值收缩。
V1 与 V2 必须共用同一静默参照（§十五），因此静默参照只在这里算一次。
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from eeg_expb_model import INPUT_VERSIONS, VARIANTS


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def round_y(rnd: Mapping[str, Any]) -> float | None:
    """一轮主观改善 y；任一侧问卷缺失则为 None（不补值）。"""
    pre = (rnd.get("stai_pre") or {}).get("total")
    post = (rnd.get("stai_post") or {}).get("total")
    return float(pre - post) if _finite(pre) and _finite(post) else None


def track_to_x(track: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """曲目 → 两套输入 x（实测 / 提示词）。"""
    return {
        "measured": {"T": track["measured"]["bpm"], "D": track["measured"]["p90_p10"]},
        "prompt": {"T": track["prompt"]["target_bpm"], "D": track["prompt"]["target_d_nominal"]},
    }


def is_round_predictable(rnd: Mapping[str, Any]) -> bool:
    """规定 §八：半拍/倍拍人工标记为真的曲目，实测 BPM 不得作为有效 x_T。"""
    return rnd.get("kind") == "music" and bool(rnd.get("track")) and not rnd["track"].get("tempo_half_double_flag")


def _eeg_usable(rnd: Mapping[str, Any]) -> bool:
    eeg = rnd.get("eeg") or {}
    return bool(eeg.get("z_valid")) and _finite(eeg.get("z"))


def silence_reference(rounds: Sequence[Mapping[str, Any]], before_order: int,
                      cfg: Mapping[str, Any]) -> dict[str, Any]:
    """静默参照：est = (Σobs + λ·group) / (n + λ)；只有 1 轮静默时是常数，必须打标记（§六）。"""
    sil = [r for r in rounds if r["kind"] == "silence" and r["order"] < before_order
           and not r.get("invalid") and not r.get("superseded_by")]
    ys = [y for y in (round_y(r) for r in sil) if y is not None]
    zs = [r["eeg"]["z"] for r in sil if _eeg_usable(r)]
    lam = cfg["shrink_lambda"]

    def shrink(vals: Sequence[float], group: float) -> float:
        return (sum(vals) + lam * group) / (len(vals) + lam)

    flags: list[str] = []
    if not ys:
        flags.append("no_silence_history_group_mean_only")
    if len(ys) == 1:
        flags.append("single_silence_constant")
    return {
        "y": shrink(ys, cfg["group_mean"]["y"]), "z": shrink(zs, cfg["group_mean"]["z"]),
        "n_y": len(ys), "n_z": len(zs), "silence_round_ids": [r["round_id"] for r in sil],
        "type": "shrunk_mean" if len(ys) >= 2 else "single_constant" if ys else "group_mean_only",
        "flags": flags,
    }


def build_history(rounds: Sequence[Mapping[str, Any]], candidate_order: int,
                  silence_ref: Mapping[str, Any]) -> list[dict[str, Any]]:
    """预测用历史：只含 order < candidate_order 的音乐轮（静默只通过静默参照起作用）。"""
    hist: list[dict[str, Any]] = []
    for r in rounds:
        if not (r["kind"] == "music" and r["order"] < candidate_order and is_round_predictable(r)):
            continue
        if r.get("invalid") or r.get("superseded_by"):
            continue
        y = round_y(r)
        ok = _eeg_usable(r)
        hist.append({
            "round_id": r["round_id"], "order": r["order"], "x": track_to_x(r["track"]),
            "pre_score": (r.get("stai_pre") or {}).get("total"),
            "y_star": None if y is None else y - silence_ref["y"],
            "z_star": r["eeg"]["z"] - silence_ref["z"] if ok else None,
            "z_weight": r["eeg"].get("quality_weight", 0.0) if ok else 0.0,
        })
    return hist


def summarize_errors(rounds: Sequence[Mapping[str, Any]], block: str | None = None) -> dict[str, Any]:
    """按「变体×输入版本」汇总逐人 MAE 与区间覆盖率，并给出 V2−V1 的 MAE 差。"""
    table: dict[str, dict[str, Any]] = {}
    for variant in VARIANTS:
        for inp in INPUT_VERSIONS:
            errs: list[float] = []
            covered = 0
            for r in rounds:
                if (block and r["block"] != block) or r.get("invalid") or r.get("superseded_by"):
                    continue                          # 失效轮、已被补做取代的轮不进主误差池（规定 §四）
                p = next((x for x in r.get("predictions", []) if x["variant"] == variant and x["input_version"] == inp), None)
                sc = p.get("score") if p else None
                if sc and _finite(sc.get("abs_error")):
                    errs.append(sc["abs_error"])
                    covered += 1 if sc["in_interval"] else 0
            table[f"{variant}_{inp}"] = {
                "n": len(errs), "mae": sum(errs) / len(errs) if errs else None,
                "interval_coverage": covered / len(errs) if errs else None,
            }

    def delta(inp: str) -> float | None:
        a, b = table[f"V1_{inp}"]["mae"], table[f"V2_{inp}"]["mae"]
        return None if a is None or b is None else b - a

    return {"by_model": table, "delta_v2_minus_v1": {"measured": delta("measured"), "prompt": delta("prompt")}}
