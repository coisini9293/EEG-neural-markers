"""实验C（新曲收益和闭环迭代）：协议常量、冻结校验、阶段编排、曲库充足性门控与 STAI-S 复用。

依据：《实验C_新曲收益和闭环迭代技术规定.docx》V1.0。
要点：
- 共用实验B 的 STAI-S 20 题计分与题序随机打乱口径（每场独立种子，题序随结果保存）；
- 诱发 180 s、刺激 60 s 为固定值，冻结校验强制锁定，改动必须升协议版本；
- 11 项冻结清单未全部冻结时仅允许「试运行」，正式模式被拒绝；
- 离线 27 首曲库下若所选阶段所需最坏新曲数超过各格剩余未听曲数，禁止编造曲目，正式模式明确拒绝。
本模块纯标准库、不接触硬件与界面，可在无硬件电脑上完整测试。
"""
from __future__ import annotations

import json
import random
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence

import eeg_expb_protocol as expb_proto
from eeg_expb_protocol import (
    CELLS,
    DURATION_TARGET_SEC,
    DURATION_TOL_SEC,
    LIKERT_LABELS,
    LISTENER_GROUPS,
    MODES,
    SCALE_NAME,
    STAI_ITEMS,
    STAI_LEVELS,
    STAI_SCORE_RANGE,
    SUBJECT_RE,
    master_id,
    participant_text,
    score_stai,
)

VERSION = "0.1.0"                           # 实验C 插件界面/实现版本，与科学协议分开记录
PROTOCOL_ID = "expc_closed_loop_spec_v1.0"
SPEC_DOCUMENT = "docs/实验C_新曲收益和闭环迭代技术规定.docx V1.0"

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "eeg_plugins" / "expc"
FREEZE_PATH = DATA_DIR / "expc_freeze.json"
TRACKS_PATH = DATA_DIR / "expc_tracks.json"

STRATEGIES: tuple[str, ...] = ("V0", "V1", "V2")
STAGE_SCOPES: tuple[str, ...] = ("c0_c1", "full")
C0_SOURCES: tuple[str, ...] = ("onsite", "import_expb")
EXPECTED_C0_KINDS: tuple[str, ...] = expb_proto.EXPECTED_CAL_KINDS
EXPECTED_C0_CELLS: tuple[str, ...] = ("T1D1", "T1D2", "T2D1", "T2D2")
ALLOWED_BACKEND = "acestep-v15-xl-turbo"


def stai_item_order(seed: int | str, round_id: str, kind: str, shuffle: bool = True) -> list[int]:
    """本次问卷呈现给受试者的 STAI-S 标准题号顺序（与实验B同口径、独立域前缀）。"""
    ids = [int(i["id"]) for i in STAI_ITEMS]
    if shuffle:
        random.Random(f"expc-stai|{seed}|{round_id}|{kind}").shuffle(ids)  # nosec B311 - 可复现问卷打乱
    return ids


def load_json(path: Path | str) -> dict[str, Any]:
    """读取 JSON；文件缺失或格式非法直接抛错。"""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_freeze_and_tracks(
    freeze_path: Path | str = FREEZE_PATH,
    tracks_path: Path | str = TRACKS_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """加载并校验实验C冻结配置与曲库。"""
    freeze, tracks = load_json(freeze_path), load_json(tracks_path)
    errors = validate_freeze(freeze, tracks)
    if errors:
        raise ValueError("实验C冻结配置与曲库不一致：" + "；".join(errors))
    return freeze, tracks


def _validate_durations(freeze: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    dur = freeze.get("durations_sec") or {}
    for key, expected in (("induce", 180), ("stimulus", 60)):
        if dur.get(key) != expected:
            errors.append(f"durations_sec.{key} 必须为 {expected} s（规定固定值，改动须升协议版本）")
    return errors


def _validate_backend_and_verify(freeze: Mapping[str, Any]) -> list[str]:
    bv = freeze.get("backend_and_verify") or {}
    errors: list[str] = []
    if bv.get("selected_backend") != ALLOWED_BACKEND:
        errors.append(f"正式后端必须为 {ALLOWED_BACKEND}，当前为 {bv.get('selected_backend')!r}")
    t_boxes = bv.get("t_boxes") or {}
    d_boxes = bv.get("d_boxes") or {}
    for t_key in ("T1", "T2"):
        box = t_boxes.get(t_key)
        if not isinstance(box, Sequence) or len(box) != 2 or box[0] >= box[1]:
            errors.append(f"t_boxes.{t_key} 区间非法")
    if not errors and t_boxes["T1"][1] >= t_boxes["T2"][0]:
        errors.append("t_boxes.T1 与 T2 区间不得重叠")
    for d_key in ("D1", "D2"):
        box = d_boxes.get(d_key)
        if not isinstance(box, Sequence) or len(box) != 2 or box[0] >= box[1]:
            errors.append(f"d_boxes.{d_key} 区间非法")
    if len(d_boxes.get("D1", [])) == 2 and len(d_boxes.get("D2", [])) == 2:
        if d_boxes["D1"][1] > d_boxes["D2"][0]:
            errors.append("d_boxes.D1 与 D2 区间不得重叠")
    lufs_tol = bv.get("lufs_tol")
    if not isinstance(lufs_tol, (int, float)) or isinstance(lufs_tol, bool) or lufs_tol <= 0:
        errors.append("lufs_tol 必须为正数")
    return errors


def _validate_c0(c0: Sequence[Mapping[str, Any]], by_id: Mapping[str, Mapping[str, Any]]) -> list[str]:
    errors: list[str] = []
    kinds = [r.get("kind") for r in c0]
    if kinds != list(EXPECTED_C0_KINDS):
        errors.append(f"C0 序列类型应为 {'/'.join(EXPECTED_C0_KINDS)}，实际 {'/'.join(str(k) for k in kinds)}")
    music = [r for r in c0 if r.get("kind") == "music"]
    cells = [r.get("cell") for r in music]
    if tuple(cells) != EXPECTED_C0_CELLS:
        errors.append(f"C0 音乐格应按顺序覆盖 {EXPECTED_C0_CELLS}，实际 {cells}")
    fids = [r.get("file_id") for r in music]
    if len(set(fids)) != len(fids):
        errors.append("C0 序列内存在重复 file_id")
    for r in music:
        t = by_id.get(r.get("file_id") or "")
        if t is None:
            errors.append(f"{r.get('round_id')}：file_id 不在曲库：{r.get('file_id')}")
            continue
        if t.get("cell") != r.get("cell"):
            errors.append(f"{r.get('round_id')}：曲目格 {t.get('cell')} 与条件 {r.get('cell')} 不一致")
    return errors


def _validate_tracks_catalog(tracks: Sequence[Mapping[str, Any]]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for t in tracks:
        fid = t.get("file_id")
        if not fid or fid in seen:
            errors.append(f"曲库存在空或重复 file_id：{fid!r}")
            continue
        seen.add(fid)
        if t.get("cell") not in CELLS:
            errors.append(f"{fid}：未知条件格 {t.get('cell')!r}")
        dur = (t.get("measured") or {}).get("duration_sec")
        if not isinstance(dur, (int, float)) or abs(dur - DURATION_TARGET_SEC) > DURATION_TOL_SEC:
            errors.append(f"{fid}：时长不在 60.0±0.5 s")
        if not t.get("audio_file") or not t.get("sha256"):
            errors.append(f"{fid}：曲库缺少 audio_file 或 sha256")
        hc = t.get("human_check") or {}
        if hc.get("vocal") != "pass" or hc.get("instrumentation") != "pass":
            errors.append(f"{fid}：人工听感未通过")
    return errors


def _validate_policy_and_stages(freeze: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    feasible = list(freeze.get("feasible_cells") or [])
    unachievable = set(freeze.get("unachievable_cells") or [])
    if not feasible or not set(feasible).issubset(CELLS):
        errors.append("feasible_cells 必须是 2×2 条件格的非空子集")
    if set(feasible) & unachievable:
        errors.append("feasible_cells 与 unachievable_cells 不得有交集")
    pol = freeze.get("policy") or {}
    v0_cell = pol.get("v0_default_cell")
    if v0_cell not in feasible or v0_cell in unachievable:
        errors.append(f"policy.v0_default_cell ({v0_cell!r}) 必须是可实现区域")
    if pol.get("decision_input_version") != "measured":
        errors.append("policy.decision_input_version 必须为 'measured'（§十一禁止用提示词路径替代主决策）")
    kappa = pol.get("kappa")
    if isinstance(kappa, bool) or not isinstance(kappa, (int, float)) or kappa <= 0:
        errors.append("policy.kappa 必须为正数")
    budget = pol.get("candidate_budget_per_round")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        errors.append("policy.candidate_budget_per_round 必须是 >=1 的整数")
    thr = pol.get("agreement_degrade_threshold")
    if isinstance(thr, bool) or not isinstance(thr, (int, float)) or not 0 < thr <= 1.0:
        errors.append("policy.agreement_degrade_threshold 必须在 (0, 1] 之间")
    c1 = freeze.get("c1_config") or {}
    ls = c1.get("latin_square_orders") or []
    if not ls or any(sorted(row) != ["V0", "V1", "V2"] for row in ls):
        errors.append("c1_config.latin_square_orders 每行必须是 V0/V1/V2 的排列")
    c2 = freeze.get("c2_config") or {}
    if c2.get("isolated_arms") is not True:
        errors.append("c2_config.isolated_arms 必须为 true（§十四禁止 V1/V2 探索历史串通）")
    if sorted(c2.get("arms") or []) != ["V1", "V2"]:
        errors.append("c2_config.arms 必须为 ['V1', 'V2']")
    exp_n = c2.get("explore_rounds_per_arm")
    if isinstance(exp_n, bool) or not isinstance(exp_n, int) or exp_n < 1:
        errors.append("c2_config.explore_rounds_per_arm 必须是 >=1 的整数")
    if c2.get("eval_rounds_per_arm") != 1:
        errors.append("c2_config.eval_rounds_per_arm 必须为 1")
    return errors


def validate_freeze(freeze: Mapping[str, Any], tracks_doc: Mapping[str, Any]) -> list[str]:
    """校验实验C冻结配置与曲库；返回错误列表（空列表表示通过）。"""
    errors: list[str] = []
    tracks = list(tracks_doc.get("tracks") or [])
    by_id = {t["file_id"]: t for t in tracks if t.get("file_id")}
    errors.extend(_validate_durations(freeze))
    scale = freeze.get("scale") or {}
    if scale.get("name") != SCALE_NAME:
        errors.append(f"量表必须是 {SCALE_NAME}，当前为 {scale.get('name')!r}")
    if not isinstance(scale.get("shuffle_items"), bool):
        errors.append("scale.shuffle_items 必须是 true/false")
    errors.extend(expb_proto._validate_makeup(freeze.get("makeup")))
    errors.extend(_validate_backend_and_verify(freeze))
    errors.extend(_validate_tracks_catalog(tracks))
    errors.extend(_validate_c0(freeze.get("c0_sequence") or [], by_id))
    errors.extend(_validate_policy_and_stages(freeze))
    return errors


def freeze_status(freeze: Mapping[str, Any]) -> dict[str, Any]:
    """正式模式仅在 11 项全部冻结、status='FROZEN' 且有冻结人时才允许。"""
    items = freeze["checklist"]
    missing = [i["label"] for i in items if not i.get("frozen")]
    complete = not missing and freeze.get("status") == "FROZEN" and bool(freeze.get("frozen_by"))
    return {"total": len(items), "frozen": len(items) - len(missing), "missing": missing, "complete": complete}


def c1_arm_order(freeze: Mapping[str, Any], latin_index: int | str | None, subject_id: str) -> tuple[list[str], int]:
    """返回 C1 阶段三版策略平衡次序及实际使用的拉丁方行索引。"""
    rows = freeze["c1_config"]["latin_square_orders"]
    if latin_index is None or str(latin_index).strip().lower() in ("", "auto"):
        idx = sum(ord(ch) for ch in subject_id) % len(rows)
    else:
        idx = int(latin_index)
        if not 0 <= idx < len(rows):
            raise ValueError(f"C1 拉丁方索引必须在 0–{len(rows) - 1} 之间")
    return list(rows[idx]), idx


def c2_arm_order(freeze: Mapping[str, Any], order_index: int | str | None, subject_id: str) -> tuple[list[str], int]:
    """返回 C2 阶段 V1/V2 臂执行次序及索引。"""
    rows = freeze["c2_config"]["arm_orders"]
    if order_index is None or str(order_index).strip().lower() in ("", "auto"):
        idx = sum(ord(ch) for ch in subject_id) % len(rows)
    else:
        idx = int(order_index)
        if not 0 <= idx < len(rows):
            raise ValueError(f"C2 臂次序索引必须在 0–{len(rows) - 1} 之间")
    return list(rows[idx]), idx


def pool_demand_per_cell(freeze: Mapping[str, Any], stage_scope: str) -> int:
    """计算所选阶段范围在最坏同格连续选中情形下，单格至少需要的未听新曲数（不含 C0）。"""
    if stage_scope not in STAGE_SCOPES:
        raise ValueError(f"stage_scope 只能是 {STAGE_SCOPES}")
    c1_need = 3 if freeze["policy"].get("same_cell_policy", "separate_unseen_track") != "reuse" else 1
    if stage_scope == "c0_c1":
        return c1_need
    c2 = freeze["c2_config"]
    c2_need = len(c2["arms"]) * (int(c2["explore_rounds_per_arm"]) + int(c2["eval_rounds_per_arm"]))
    return c1_need + c2_need


def validate_track_pool_for_scope(
    freeze: Mapping[str, Any],
    tracks_doc: Mapping[str, Any],
    stage_scope: str,
    *,
    excluded_file_ids: Sequence[str] = (),
    excluded_master_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """核对当前曲库各可实现格的未听新曲余量，是否足够支撑所选阶段的最坏需求。"""
    req = pool_demand_per_cell(freeze, stage_scope)
    c0_fids = {r["file_id"] for r in freeze["c0_sequence"] if r.get("kind") == "music" and r.get("file_id")}
    used_fids = set(c0_fids) | set(excluded_file_ids)
    req_master = bool(freeze["policy"].get("require_unseen_master", True))
    used_masters = ({master_id(fid) for fid in used_fids} | set(excluded_master_ids)) if req_master else set()
    feasible = [c for c in freeze["feasible_cells"] if c not in set(freeze.get("unachievable_cells") or [])]

    per_cell: dict[str, dict[str, Any]] = {}
    shortfalls: list[str] = []
    for cell in feasible:
        eligible = [
            t for t in tracks_doc["tracks"]
            if t["cell"] == cell
            and not t.get("tempo_half_double_flag")
            and t["file_id"] not in used_fids
            and (not req_master or master_id(t["file_id"]) not in used_masters)
        ]
        avail = len(eligible)
        per_cell[cell] = {"available": avail, "required_worst_case": req, "sufficient": avail >= req}
        if avail < req:
            shortfalls.append(f"{cell} 仅余 {avail} 首未听新曲（最坏需 {req} 首）")
    return {"sufficient": not shortfalls, "required_per_cell": req, "per_cell": per_cell, "shortfalls": shortfalls}


def planned_round_counts(freeze: Mapping[str, Any], stage_scope: str, c0_source: str) -> dict[str, int]:
    """计算计划轮次（不含补做）。"""
    c0 = len(freeze["c0_sequence"]) if c0_source == "onsite" else 0
    c1 = (1 if freeze["c1_config"].get("include_repeat_silence", True) else 0) + 3
    if stage_scope == "c0_c1":
        c2 = 0
    else:
        c2_cfg = freeze["c2_config"]
        c2 = (1 if c2_cfg.get("include_repeat_silence", True) else 0) + len(c2_cfg["arms"]) * (
            int(c2_cfg["explore_rounds_per_arm"]) + int(c2_cfg["eval_rounds_per_arm"])
        )
    return {"c0": c0, "c1": c1, "c2": c2, "total": c0 + c1 + c2}


def planned_seconds(freeze: Mapping[str, Any], n_rounds: int, rehearsal: bool = False) -> int:
    """估算整场固定计时秒数（不含问卷与人工确认）。"""
    d = freeze["rehearsal_durations_sec" if rehearsal else "durations_sec"]
    per_round = d["induce"] + d["pre_baseline"] + d["stimulus"]
    return int(n_rounds * per_round + max(0, n_rounds - 1) * d["rest"])


def validate_settings(
    settings: Mapping[str, Any],
    freeze: Mapping[str, Any],
    tracks_doc: Mapping[str, Any] | None = None,
    handoff: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """校验并返回规范化配置副本（不修改入参）；正式模式执行完整冻结与曲库门控。"""
    if not isinstance(settings, Mapping):
        raise ValueError("会话配置必须是字典。")
    out = deepcopy(dict(settings))
    sid = str(settings.get("subject_id", "")).strip()
    if not SUBJECT_RE.fullmatch(sid):
        raise ValueError("匿名受试者编号只能包含 1–24 位英文字母、数字、下划线或短横线。")
    out["subject_id"] = sid
    day = str(settings.get("day_id", "")).strip()
    if not day:
        raise ValueError("请填写采集日期/批次编号。")
    out["day_id"] = day
    site = str(settings.get("reference_site", "")).strip()
    if not site or not any(k in site.casefold() for k in ("左", "右", "left", "right")) or ("耳" not in site and "ear" not in site.casefold()):
        raise ValueError("REF 耳夹位置须写明左耳或右耳，例如‘左耳垂’。")
    out["reference_site"] = site

    for key, allowed in (
        ("stage_scope", STAGE_SCOPES),
        ("c0_source", C0_SOURCES),
        ("mode", MODES),
        ("listener_group", LISTENER_GROUPS),
    ):
        if settings.get(key) not in allowed:
            raise ValueError(f"{key} 只能是 {allowed}")
    if settings.get("eye_state") not in ("open", "closed"):
        raise ValueError("眼态只能是 open 或 closed。")
    vol = settings.get("volume_pct")
    if isinstance(vol, bool) or not isinstance(vol, (int, float)) or not 10 <= vol <= 100:
        raise ValueError("音量需在 10–100 之间。")
    out["volume_pct"] = int(vol)
    out["note"] = str(settings.get("note", ""))
    out["handoff_path"] = str(settings.get("handoff_path") or "").strip()

    raw_lat = settings.get("c1_latin_index") if settings.get("c1_latin_index") is not None else settings.get("latin_index")
    _, lat_idx = c1_arm_order(freeze, raw_lat, sid)
    _, c2_idx = c2_arm_order(freeze, settings.get("c2_order_index"), sid)
    out["c1_latin_index"] = lat_idx
    out["latin_index"] = lat_idx
    out["c2_order_index"] = c2_idx

    if out["c0_source"] == "import_expb" and not out["handoff_path"] and handoff is None:
        raise ValueError("选择导入实验B校准历史时，必须指定实验B冻结交接包路径（handoff_manifest.json）。")

    if out["mode"] == "formal":
        if not freeze_status(freeze)["complete"]:
            raise ValueError("冻结清单未全部冻结（11项需全冻结且填写冻结人）：只能试运行，不能进行正式记录。")
        if not (freeze.get("scale") or {}).get("shuffle_items"):
            raise ValueError("正式模式要求问卷题序随机打乱（scale.shuffle_items=true）。")
        if out["listener_group"] == "pilot":
            raise ValueError("预试听者不能用于正式模式；请选择开发或验收听者。")
        if out["c0_source"] == "import_expb":
            if not handoff or not handoff.get("valid_for_formal"):
                raise ValueError("导入的实验B交接包不是有效正式数据（试运行/模拟/中止数据禁止用于实验C正式运行）。")
        if tracks_doc is not None and not freeze["backend_and_verify"].get("live_generator_available"):
            ex_fids = list((handoff or {}).get("excluded_heard_file_ids") or ())
            ex_mids = list((handoff or {}).get("excluded_heard_master_ids") or ())
            pool_res = validate_track_pool_for_scope(
                freeze, tracks_doc, out["stage_scope"],
                excluded_file_ids=ex_fids, excluded_master_ids=ex_mids,
            )
            if not pool_res["sufficient"]:
                raise ValueError("缺曲：现有离线曲库不足以覆盖正式模式需求，拒绝正式运行：" + "；".join(pool_res["shortfalls"]))

    out["protocol_id"] = PROTOCOL_ID
    out["plugin_version"] = VERSION
    return out
