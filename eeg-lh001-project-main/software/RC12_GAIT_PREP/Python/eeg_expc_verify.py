"""实验C · 曲目生成/候选核验与受控曲库后端（继承实验A V2.1验收口径）。

要点：
- 仅允许实验A正式选定的单一后端（acestep-v15-xl-turbo），禁止混入未入选后端曲目；
- fail_reason 严格使用实验A §十四 固定词表；
- 日志明确区分：请求目标 a、同源包络后处理档（D1/D2）、实测声学特征 x；
- 离线 27 首合格池模式下，严格排除听者已听过的文件/母版；池耗尽或候选预算用尽时明确返回失败，绝不编造或复用旧曲。
"""
from __future__ import annotations

import hashlib
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import eeg_expc_protocol as proto

ROOT = Path(__file__).resolve().parent


def _in_t_box(bpm: float, cell: str, bv: Mapping[str, Any]) -> bool:
    t_tier = cell[:2]
    lo, hi = bv["t_boxes"][t_tier]
    return lo <= bpm <= hi


def _in_d_box(p90_p10: float, cell: str, bv: Mapping[str, Any]) -> bool:
    d_tier = cell[2:]
    lo, hi = bv["d_boxes"][d_tier]
    if bv.get("d_boundary_exclusive", True) and bv["d_boxes"]["D1"][1] == bv["d_boxes"]["D2"][0]:
        boundary = bv["d_boxes"]["D1"][1]
        if p90_p10 == boundary:
            return False
    return lo <= p90_p10 <= hi


def verify_track_candidate(
    track: Mapping[str, Any],
    target_cell: str,
    freeze: Mapping[str, Any],
    *,
    root_dir: Path = ROOT,
    check_audio_bytes: bool = True,
) -> dict[str, Any]:
    """按实验A冻结容差核验单首候选曲目；未通过时返回固定词表 fail_reason。"""
    bv = freeze["backend_and_verify"]
    measured = track.get("measured") or {}
    hc = track.get("human_check") or {}

    def fail(reason: str, detail: str) -> dict[str, Any]:
        return {"pass": False, "fail_reason": reason, "detail": detail, "measured": deepcopy(measured)}

    backend = track.get("backend") or bv["selected_backend"]
    if backend != bv["selected_backend"]:
        return fail("generation_error", f"后端不匹配：{backend!r} != {bv['selected_backend']!r}")
    if track.get("cell") != target_cell:
        return fail("generation_error", f"条件格不匹配：{track.get('cell')!r} != {target_cell!r}")
    if track.get("spliced_or_looped"):
        return fail("splice_or_loop", "禁止循环或拼接凑时长")
    dur = measured.get("duration_sec")
    if not isinstance(dur, (int, float)) or abs(dur - bv["duration_target_sec"]) > bv["duration_tol_sec"]:
        return fail("duration_out_of_range", f"时长越界：{dur}")
    if track.get("tempo_half_double_flag"):
        return fail("half_or_double_time", "人工标记为半拍/倍拍")
    bpm = measured.get("bpm")
    if not isinstance(bpm, (int, float)) or not _in_t_box(float(bpm), target_cell, bv):
        return fail("bpm_out_of_band", f"实测 BPM={bpm} 不在 {target_cell[:2]} 容差内")
    d_val = measured.get("p90_p10")
    if not isinstance(d_val, (int, float)) or not _in_d_box(float(d_val), target_cell, bv):
        return fail("d_out_of_band", f"实测 P90-P10={d_val} 不在 {target_cell[2:]} 容差内")
    lufs = measured.get("lufs")
    if not isinstance(lufs, (int, float)) or abs(float(lufs) - bv["lufs_target"]) > bv["lufs_tol"]:
        return fail("lufs_out_of_band", f"积分 LUFS={lufs} 超出目标±容差")
    if hc.get("vocal") != "pass":
        return fail("vocal_or_speech", f"人声复核未通过：{hc.get('vocal')!r}")
    if hc.get("instrumentation") != "pass":
        return fail("instrumentation_out_of_list", f"配器复核未通过：{hc.get('instrumentation')!r}")

    if check_audio_bytes:
        rel = track.get("audio_file")
        expected_sha = track.get("sha256")
        if not rel or not expected_sha:
            return fail("generation_error", "缺少音频路径或 sha256")
        p = (root_dir / rel).resolve()
        if not p.is_file():
            return fail("generation_error", f"音频文件不存在：{p}")
        if hashlib.sha256(p.read_bytes()).hexdigest() != expected_sha:
            return fail("generation_error", f"音频 sha256 校验不一致：{p.name}")

    return {"pass": True, "fail_reason": None, "detail": "ok", "measured": deepcopy(measured)}


def requested_a_descriptor(cell: str, freeze: Mapping[str, Any]) -> dict[str, Any]:
    """构造请求目标 a 与后处理档位说明（与实测 x 在日志中严格分离，§六）。"""
    bv = freeze["backend_and_verify"]
    t_tier, d_tier = cell[:2], cell[2:]
    tier_info = bv["d_postprocess_tiers"][d_tier]
    return {
        "cell": cell,
        "target_bpm": 60 if t_tier == "T1" else 80,
        "d_tier": d_tier,
        "postprocess_tier": f"{d_tier}_{tier_info['label']}",
        "envelope_depth": tier_info["envelope_depth"],
        "backend": bv["selected_backend"],
    }


def unseen_candidates(
    cell: str,
    tracks_doc: Mapping[str, Any],
    freeze: Mapping[str, Any],
    *,
    heard_file_ids: Iterable[str] = (),
    heard_master_ids: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """列出某条件下该听者尚未听过的候选曲目（按曲库固定顺序确定性排列）。"""
    used_fids = set(heard_file_ids)
    req_master = bool(freeze["policy"].get("require_unseen_master", True))
    used_masters = set(heard_master_ids) if req_master else set()
    return [
        deepcopy(t) for t in tracks_doc["tracks"]
        if t.get("cell") == cell
        and t.get("file_id") not in used_fids
        and (not req_master or proto.master_id(t["file_id"]) not in used_masters)
    ]


def acquire_track(
    cell: str,
    tracks_doc: Mapping[str, Any],
    freeze: Mapping[str, Any],
    *,
    heard_file_ids: Iterable[str] = (),
    heard_master_ids: Iterable[str] = (),
    root_dir: Path = ROOT,
    check_audio_bytes: bool = True,
) -> dict[str, Any]:
    """在候选预算内为目标格 a 选取并核验一首未听新曲；失败或池空时明确拒绝。"""
    budget = int(freeze["policy"]["candidate_budget_per_round"])
    req_a = requested_a_descriptor(cell, freeze)
    pool = unseen_candidates(
        cell, tracks_doc, freeze,
        heard_file_ids=heard_file_ids, heard_master_ids=heard_master_ids,
    )
    if not pool:
        return {
            "ok": False,
            "track": None,
            "requested_a": req_a,
            "postprocess_tier": req_a["postprocess_tier"],
            "attempts": [],
            "n_attempts": 0,
            "pool_exhausted": True,
            "fail_reason": "track_pool_exhausted",
            "detail": f"{cell} 已无该听者未听过的新曲（禁止复用或编造）",
        }

    attempts: list[dict[str, Any]] = []
    for idx, cand in enumerate(pool[:budget], 1):
        ver = verify_track_candidate(
            cand, cell, freeze, root_dir=root_dir, check_audio_bytes=check_audio_bytes,
        )
        attempts.append({
            "attempt": idx,
            "file_id": cand.get("file_id"),
            "master_id": proto.master_id(cand.get("file_id", "")),
            "source": freeze["backend_and_verify"]["backend_mode"],
            "requested_a": req_a,
            "postprocess_tier": req_a["postprocess_tier"],
            "measured_x": ver["measured"],
            "pass": ver["pass"],
            "fail_reason": ver["fail_reason"],
            "detail": ver["detail"],
        })
        if ver["pass"]:
            return {
                "ok": True,
                "track": cand,
                "requested_a": req_a,
                "postprocess_tier": req_a["postprocess_tier"],
                "attempts": attempts,
                "n_attempts": len(attempts),
                "pool_exhausted": False,
                "fail_reason": None,
                "detail": "ok",
            }

    last_reason = attempts[-1]["fail_reason"] if attempts else "generation_error"
    return {
        "ok": False,
        "track": None,
        "requested_a": req_a,
        "postprocess_tier": req_a["postprocess_tier"],
        "attempts": attempts,
        "n_attempts": len(attempts),
        "pool_exhausted": False,
        "fail_reason": last_reason,
        "detail": f"{cell} 在候选预算 {budget} 次内未获得核验通过曲目",
    }
