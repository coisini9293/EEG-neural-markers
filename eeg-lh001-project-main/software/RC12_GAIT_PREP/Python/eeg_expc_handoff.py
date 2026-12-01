"""实验B → 实验C 共同校准历史冻结交接（导出剔除验收标签 + 导入哈希/清单校验）。

依据：《实验B》§十四、《实验C》§二、§十二。
关键防泄漏设计：
1. 禁止把实验B的 `session.json` 直接当作交接输入（因其包含验收库 A1–A4 已揭示的听后标签）；
2. 导出包仅包含实验B `calibration` 阶段轮次（含实测 x、问卷、合格 EEG、静默参照），
   并仅以 ID 列表记录实验B已听曲目（含 A1–A4 file_id/master_id），绝不携带任何验收库听后标签或误差；
3. 导入时校验 `handoff_manifest.json` 的文件 SHA256 与载荷规范哈希，递归排查禁止字段，
   核对受试者编号与开发/正式听者分层边界，并在正式模式下拒绝非正式/模拟/中止的实验B结果包。
"""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from eeg_expb_model import hash_object
import eeg_expc_protocol as proto

HANDOFF_SCHEMA = "expb_to_expc_handoff_v1"
MANIFEST_SCHEMA = "expb_to_expc_handoff_manifest_v1"
FORBIDDEN_KEYS = frozenset({
    "acceptance", "acceptance_rounds", "acceptance_labels", "acceptance_y",
    "acceptance_y_star", "acceptance_z_star", "acceptance_stai_post",
    "acceptance_predictions", "acceptance_scores",
})


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _sanitize_calibration_round(rnd: Mapping[str, Any]) -> dict[str, Any]:
    """仅保留实验C共同校准所需的校准轮字段，剔除与前瞻验收相关的冗余内部字段。"""
    c0_rid = "C0_" + str(rnd["round_id"]) if not str(rnd["round_id"]).startswith("C0_") else str(rnd["round_id"])
    return {
        "round_id": c0_rid,
        "expb_round_id": rnd["round_id"],
        "expb_block": rnd["block"],
        "stage": "C0",
        "block": "C0",
        "kind": rnd["kind"],
        "cell": rnd.get("cell"),
        "file_id": rnd.get("file_id"),
        "track": deepcopy(rnd.get("track")),
        "order": int(rnd["order"]),
        "plan_order": int(rnd.get("plan_order", rnd["order"])),
        "makeup_of": ("C0_" + rnd["makeup_of"]) if rnd.get("makeup_of") else None,
        "attempt": int(rnd.get("attempt", 1)),
        "superseded_by": ("C0_" + rnd["superseded_by"]) if rnd.get("superseded_by") else None,
        "stai_pre": deepcopy(rnd.get("stai_pre")),
        "stai_post": deepcopy(rnd.get("stai_post")),
        "y": rnd.get("y"),
        "y_star": rnd.get("y_star"),
        "z_star": rnd.get("z_star"),
        "eeg": deepcopy(rnd.get("eeg")),
        "silence_ref": deepcopy(rnd.get("silence_ref")),
        "invalid": bool(rnd.get("invalid")),
        "invalid_reason": rnd.get("invalid_reason"),
        "aborted": bool(rnd.get("aborted", False)),
        "imported_from_expb": True,
    }


def export_expb_handoff(expb_folder: Path | str, out_dir: Path | str | None = None) -> dict[str, Any]:
    """从实验B会话目录导出剔除验收库标签的冻结交接包与 SHA256 清单。"""
    src_dir = Path(expb_folder)
    sess_path = src_dir / "session.json"
    if not sess_path.is_file():
        raise FileNotFoundError(f"找不到实验B会话文件：{sess_path}")
    sess = json.loads(sess_path.read_text(encoding="utf-8"))
    if sess.get("schema") != "expb_session_v1":
        raise ValueError(f"不是有效的实验B会话记录（schema={sess.get('schema')!r}）")

    rounds = list(sess.get("rounds") or [])
    cal_rounds = [r for r in rounds if r.get("block") == "calibration"]
    if not cal_rounds:
        raise ValueError("实验B会话中没有任何 calibration 轮次，无法导出交接包。")

    # 只收集全部已听曲目 ID（含校准与验收，绝不复制验收轮的任何得分或标签）
    heard_fids = sorted({str(r["file_id"]) for r in rounds if r.get("kind") == "music" and r.get("file_id")})
    heard_mids = sorted({proto.master_id(fid) for fid in heard_fids})
    c0_rounds = [_sanitize_calibration_round(r) for r in cal_rounds]

    source_files: dict[str, str] = {"session.json": _sha256_bytes(sess_path)}
    for optional_name in ("events.jsonl", "rounds.csv"):
        p = src_dir / optional_name
        if p.is_file():
            source_files[optional_name] = _sha256_bytes(p)

    s_info = sess.get("settings") or {}
    pkg_body: dict[str, Any] = {
        "schema": HANDOFF_SCHEMA,
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "source_experiment": sess.get("experiment", "expb_forward_prediction"),
        "source_protocol_id": sess.get("protocol_id"),
        "source_plugin_version": sess.get("plugin_version"),
        "source_freeze_version": sess.get("freeze_version"),
        "source_freeze_status": sess.get("freeze_status"),
        "source_mode": sess.get("mode"),
        "source_rehearsal": bool(sess.get("rehearsal")),
        "source_simulated_data": bool(sess.get("simulated_data")),
        "source_aborted": bool(sess.get("aborted")),
        "source_valid_for_analysis": bool(sess.get("valid_for_analysis")),
        "subject_id": s_info.get("subject_id"),
        "day_id": s_info.get("day_id"),
        "listener_group": s_info.get("listener_group"),
        "reference_site": s_info.get("reference_site"),
        "eye_state": s_info.get("eye_state"),
        "source_files_sha256": source_files,
        "excluded_heard_file_ids": heard_fids,
        "excluded_heard_master_ids": heard_mids,
        "acceptance_labels_stripped": True,
        "c0_rounds": c0_rounds,
    }
    pkg = {**pkg_body, "payload_sha256": hash_object(pkg_body)}

    dest = Path(out_dir) if out_dir is not None else (src_dir / "expc_handoff")
    dest.mkdir(parents=True, exist_ok=True)
    pkg_path = dest / "handoff_package.json"
    _write_json(pkg_path, pkg)

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "handoff_schema": HANDOFF_SCHEMA,
        "created_at": pkg["created_at"],
        "subject_id": pkg["subject_id"],
        "listener_group": pkg["listener_group"],
        "files": {"handoff_package.json": _sha256_bytes(pkg_path)},
        "payload_sha256": pkg["payload_sha256"],
        "note": "实验B→实验C冻结交接包：已剥离全部实验B验收库标签，仅含校准轮与已听曲目ID清单。",
    }
    manifest_path = dest / "handoff_manifest.json"
    _write_json(manifest_path, manifest)
    return {
        "handoff_dir": str(dest),
        "manifest_path": str(manifest_path),
        "package_path": str(pkg_path),
        "manifest_sha256": _sha256_bytes(manifest_path),
        "payload_sha256": pkg["payload_sha256"],
    }


def _scan_forbidden_keys(obj: Any, trail: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            kl = str(k).lower()
            here = f"{trail}.{k}" if trail else str(k)
            if kl in FORBIDDEN_KEYS:
                hits.append(here)
            hits.extend(_scan_forbidden_keys(v, here))
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            hits.extend(_scan_forbidden_keys(item, f"{trail}[{i}]"))
    return hits


def _validate_c0_rounds(c0_rounds: Sequence[Mapping[str, Any]]) -> list[str]:
    errors: list[str] = []
    if not c0_rounds:
        return ["交接包 c0_rounds 为空"]
    orders = [r.get("order") for r in c0_rounds]
    if any(not isinstance(o, int) for o in orders) or orders != sorted(orders) or len(set(orders)) != len(orders):
        errors.append("交接包 c0_rounds 的 order 必须严格递增且不重复")
    for r in c0_rounds:
        if r.get("expb_block") != "calibration" or r.get("block") != "C0":
            errors.append(f"交接包包含非校准轮次：{r.get('round_id')}（block={r.get('block')}/{r.get('expb_block')}）")
        rid_orig = str(r.get("expb_round_id") or r.get("round_id") or "")
        if rid_orig.startswith("A"):
            errors.append(f"交接包包含实验B验收轮次：{rid_orig}")
    active = [r for r in c0_rounds if not r.get("superseded_by") and not r.get("invalid")]
    kinds = [r.get("kind") for r in active]
    if kinds != list(proto.EXPECTED_C0_KINDS):
        errors.append(f"有效C0校准轮类型序列应为 {list(proto.EXPECTED_C0_KINDS)}，实际 {kinds}")
    music_cells = [r.get("cell") for r in active if r.get("kind") == "music"]
    if tuple(music_cells) != proto.EXPECTED_C0_CELLS:
        errors.append(f"有效C0音乐轮条件格应覆盖 {proto.EXPECTED_C0_CELLS}，实际 {music_cells}")
    return errors


def import_expb_handoff(
    handoff_path: Path | str,
    *,
    expected_subject_id: str | None = None,
    expected_listener_group: str | None = None,
    mode: str = "trial",
) -> dict[str, Any]:
    """加载并严格校验实验B→实验C冻结交接包；发现篡改、验收标签泄漏或边界冲突立即抛错。"""
    p = Path(handoff_path)
    if p.is_dir():
        manifest_path = p / "handoff_manifest.json"
    else:
        manifest_path = p
    if not manifest_path.is_file():
        raise FileNotFoundError(f"找不到交接清单文件：{manifest_path}")

    raw_first = json.loads(manifest_path.read_text(encoding="utf-8"))
    if raw_first.get("schema") == "expb_session_v1" or manifest_path.name == "session.json":
        raise ValueError("不能直接导入含验收库标签的实验B session.json；请先通过导出交接包生成 handoff_manifest.json。")
    if raw_first.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"无效的交接清单 schema：{raw_first.get('schema')!r}")

    files_map = raw_first.get("files") or {}
    if "handoff_package.json" not in files_map:
        raise ValueError("交接清单缺少 handoff_package.json 哈希记录。")
    base_dir = manifest_path.parent
    for rel, expected_sha in files_map.items():
        fp = (base_dir / rel).resolve()
        if not fp.is_relative_to(base_dir.resolve()):
            raise ValueError(f"非法交接文件路径：{rel}")
        if not fp.is_file():
            raise FileNotFoundError(f"交接包缺失文件：{rel}")
        if _sha256_bytes(fp) != expected_sha:
            raise ValueError(f"交接文件哈希校验失败（可能被修改）：{rel}")

    pkg = json.loads((base_dir / "handoff_package.json").read_text(encoding="utf-8"))
    if pkg.get("schema") != HANDOFF_SCHEMA:
        raise ValueError(f"无效的交接载荷 schema：{pkg.get('schema')!r}")

    recorded_hash = pkg.get("payload_sha256")
    body = {k: v for k, v in pkg.items() if k != "payload_sha256"}
    if hash_object(body) != recorded_hash or recorded_hash != raw_first.get("payload_sha256"):
        raise ValueError("交接载荷规范哈希不一致（handoff_package.json 与清单不匹配）。")

    if not pkg.get("acceptance_labels_stripped"):
        raise ValueError("交接包未声明已剥离验收库标签。")
    forbidden_hits = _scan_forbidden_keys(pkg)
    if forbidden_hits:
        raise ValueError("交接包疑似泄露实验B验收库标签字段：" + ", ".join(forbidden_hits))

    c0_errors = _validate_c0_rounds(pkg.get("c0_rounds") or [])
    if c0_errors:
        raise ValueError("交接包C0校准轮校验失败：" + "；".join(c0_errors))

    if expected_subject_id and pkg.get("subject_id") != expected_subject_id:
        raise ValueError(f"受试者编号不一致：交接包为 {pkg.get('subject_id')!r}，当前场次为 {expected_subject_id!r}")
    if expected_listener_group and pkg.get("listener_group") != expected_listener_group:
        raise ValueError(
            f"开发/正式听者分层与实验B冲突（§十二）：交接包为 {pkg.get('listener_group')!r}，"
            f"当前设置为 {expected_listener_group!r}"
        )

    valid_for_formal = (
        bool(pkg.get("source_valid_for_analysis"))
        and not pkg.get("source_simulated_data")
        and not pkg.get("source_rehearsal")
        and not pkg.get("source_aborted")
        and pkg.get("source_mode") == "formal"
    )
    if mode == "formal" and not valid_for_formal:
        raise ValueError("正式模式拒绝导入非正式/模拟/演练/中止的实验B交接包。")

    return {
        **deepcopy(pkg),
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256_bytes(manifest_path),
        "valid_for_formal": valid_for_formal,
    }
