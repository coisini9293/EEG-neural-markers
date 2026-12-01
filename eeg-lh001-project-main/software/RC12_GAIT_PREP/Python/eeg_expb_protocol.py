"""实验B（相同试听历史上的前瞻预测）：协议常量、冻结配置校验、轮次编排、STAI-S（20 题，题序每次打乱）。

依赖：仅标准库。对应技术规定 V1.1（docs/实验B_相同试听历史上的前瞻预测技术规定.docx）。

要点
- 校准序列固定为 R1 静默、R2 T1D1、R3 T1D2、R4 静默、R5 T2D1、R6 T2D2；
- 验收库与校准库文件互不相交、母版互不相同（默认），否则拒绝运行；
- 16 项冻结清单未全部冻结时只允许「试运行」，不得产出主结论。
本模块不接触设备、不播放音频、不显示界面，因此可以在没有硬件的电脑上完整测试。
"""
from __future__ import annotations

import json
import random
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence

VERSION = "0.1.0"                      # 本插件实现版本（程序界面），与科学协议分开记录
PROTOCOL_ID = "expb_forward_prediction_spec_v1.1"
SPEC_DOCUMENT = "docs/实验B_相同试听历史上的前瞻预测技术规定.docx V1.1"

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "eeg_plugins" / "expb"
FREEZE_PATH = DATA_DIR / "expb_freeze.json"
TRACKS_PATH = DATA_DIR / "expb_tracks.json"

CELLS: tuple[str, ...] = ("T1D1", "T1D2", "T2D1", "T2D2")
EXPECTED_CAL_KINDS: tuple[str, ...] = ("silence", "music", "music", "silence", "music", "music")
DURATION_TARGET_SEC = 60.0
DURATION_TOL_SEC = 0.5
SCOPES = ("full", "calibration_only")
MODES = ("trial", "formal")
LISTENER_GROUPS = ("pilot", "dev", "test")
SUBJECT_RE = re.compile(r"[A-Za-z0-9_-]{1,24}")


# ---------------------------------------------------------------- STAI-S（状态焦虑，20 题）
# 题目顺序 = 量表标准编号（题号即 id，数据里始终用标准编号）；受试者看到的顺序每次随机打乱。
# 注意：量表受版权保护，正式使用前请核对下列文字与团队持有授权的中文版逐题一致（冻结清单“量表”项）。
SCALE_NAME = "STAI-S"
STAI_LEVELS = 4                                    # 1=完全没有 … 4=非常明显
STAI_SCORE_RANGE = (20, 80)                        # 20 题 × 1–4 分
STAI_ITEMS: tuple[dict[str, Any], ...] = (
    {"id": 1, "text": "我感到心情平静。", "reverse": True},
    {"id": 2, "text": "我感到安全。", "reverse": True},
    {"id": 3, "text": "我是紧张的。", "reverse": False},
    {"id": 4, "text": "我感到紧张束缚。", "reverse": False},
    {"id": 5, "text": "我感到安逸。", "reverse": True},
    {"id": 6, "text": "我感到烦乱。", "reverse": False},
    {"id": 7, "text": "我现在正在为可能发生的不幸烦恼。", "reverse": False},
    {"id": 8, "text": "我感到满意。", "reverse": True},
    {"id": 9, "text": "我感到害怕。", "reverse": False},
    {"id": 10, "text": "我感到舒适。", "reverse": True},
    {"id": 11, "text": "我有自信心。", "reverse": True},
    {"id": 12, "text": "我觉得神经过敏。", "reverse": False},
    {"id": 13, "text": "我极度紧张不安。", "reverse": False},
    {"id": 14, "text": "我优柔寡断。", "reverse": False},
    {"id": 15, "text": "我是轻松的。", "reverse": True},
    {"id": 16, "text": "我感到心满意足。", "reverse": True},
    {"id": 17, "text": "我是烦恼的。", "reverse": False},
    {"id": 18, "text": "我感到慌乱。", "reverse": False},
    {"id": 19, "text": "我感觉镇定。", "reverse": True},
    {"id": 20, "text": "我感到愉快。", "reverse": True},
)
LIKERT_LABELS: tuple[tuple[int, str], ...] = (
    (1, "完全没有"), (2, "有些"), (3, "中等程度"), (4, "非常明显"),
)


def stai_item_order(seed: int | str, round_id: str, kind: str, shuffle: bool = True) -> list[int]:
    """本次问卷呈现给受试者的题号顺序。

    每个“轮次×听前/听后”独立随机打乱；同一 (seed, round_id, kind) 永远得到同一顺序，
    因此事后可以复现，也会随结果一起保存。
    """
    ids = [int(i["id"]) for i in STAI_ITEMS]
    if shuffle:
        random.Random(f"expb-stai|{seed}|{round_id}|{kind}").shuffle(ids)  # nosec B311 - 非安全用途的可复现随机
    return ids


def score_stai(answers: Mapping[Any, Any]) -> dict[str, Any]:
    """答案 {标准题号: 1..4} → 总分 20–80（越高越焦虑；带“反向”的题按 5−分 计分）。

    缺题或超界一律视为未完成（total=None），绝不补默认值。
    """
    total = 0
    detail: list[dict[str, Any]] = []
    for item in STAI_ITEMS:
        raw = answers.get(item["id"], answers.get(str(item["id"])))
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not 1 <= raw <= STAI_LEVELS or raw != int(raw):
            return {"total": None, "detail": detail, "complete": False}
        raw = int(raw)
        scored = STAI_LEVELS + 1 - raw if item["reverse"] else raw
        total += scored
        detail.append({"id": item["id"], "raw": raw, "scored": scored, "reverse": item["reverse"]})
    return {"total": total, "detail": detail, "complete": True}


# ---------------------------------------------------------------- 配置加载
def load_json(path: Path | str) -> dict[str, Any]:
    """读取 JSON；文件缺失或格式错误直接抛错（不静默回退）。"""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_freeze_and_tracks(freeze_path: Path | str = FREEZE_PATH,
                           tracks_path: Path | str = TRACKS_PATH) -> tuple[dict, dict]:
    freeze, tracks = load_json(freeze_path), load_json(tracks_path)
    errors = validate_freeze(freeze, tracks)
    if errors:
        raise ValueError("冻结配置与曲库不一致：" + "；".join(errors))
    return freeze, tracks


def master_id(file_id: str) -> str:
    """母版 ID：去掉末尾 _D1/_D2；同一母版的 D1/D2 互为同源变体。"""
    return re.sub(r"_D[12]$", "", file_id)


def _music(seq: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [r for r in seq if r["kind"] == "music"]


def _validate_makeup(cfg: Any) -> list[str]:
    """补做规则（规定 §四：由冻结的缺失处理规则决定；补做不得改变其余轮既定曲目）。"""
    if not isinstance(cfg, Mapping):
        return ["缺少 makeup（补做规则）配置"]
    errors: list[str] = []
    if not isinstance(cfg.get("enabled"), bool):
        errors.append("makeup.enabled 必须是 true/false")
    n = cfg.get("max_attempts_per_round")
    if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= 3:
        errors.append("makeup.max_attempts_per_round 必须是 0–3 的整数")
    if not isinstance(cfg.get("redo_when_eeg_unusable"), bool):
        errors.append("makeup.redo_when_eeg_unusable 必须是 true/false")
    return errors


def validate_freeze(freeze: Mapping[str, Any], tracks_doc: Mapping[str, Any]) -> list[str]:
    """返回错误文字列表；空列表 = 通过。规则与规定 §三、§八一致。"""
    errors: list[str] = []
    by_id = {t["file_id"]: t for t in tracks_doc["tracks"]}
    cal, acc = freeze["calibration_sequence"], freeze["acceptance_sequence"]

    # 规定 §二/§四：诱发固定 3.0 分钟、刺激/静默固定 60 s；改动必须升版本，不能悄悄改配置
    dur = freeze.get("durations_sec") or {}
    for key, expected in (("induce", 180), ("stimulus", 60)):
        if dur.get(key) != expected:
            errors.append(f"durations_sec.{key} 必须为 {expected} s（规定固定值，改动须升协议版本）")

    scale = freeze.get("scale") or {}
    if scale.get("name") != SCALE_NAME:
        errors.append(f"量表必须是 {SCALE_NAME}（程序内置 20 题计分），冻结配置写的是 {scale.get('name')!r}")
    if not isinstance(scale.get("shuffle_items"), bool):
        errors.append("scale.shuffle_items 必须明确写 true/false（正式采集要求 true）")
    errors.extend(_validate_makeup(freeze.get("makeup")))

    kinds = [r["kind"] for r in cal]
    if kinds != list(EXPECTED_CAL_KINDS):
        errors.append(f"校准序列类型应为 {'/'.join(EXPECTED_CAL_KINDS)}，实际 {'/'.join(kinds)}")
    cal_music, acc_music = _music(cal), _music(acc)
    for label, music in (("校准", cal_music), ("验收", acc_music)):
        cells = [r.get("cell") for r in music]
        if set(cells) != set(CELLS) or len(cells) != len(CELLS):
            errors.append(f"{label}库必须覆盖 2×2 全部四格且每格一首")
    ids = [r.get("file_id") for r in cal_music + acc_music]
    if len(set(ids)) != len(ids):
        errors.append("校准/验收序列内存在重复 file_id")

    for r in cal_music + acc_music:
        t = by_id.get(r.get("file_id"))
        if t is None:
            errors.append(f"{r.get('round_id')}：file_id 不在曲库：{r.get('file_id')}")
            continue
        if t["cell"] != r.get("cell"):
            errors.append(f"{r['round_id']}：曲目格 {t['cell']} 与条件 {r.get('cell')} 不一致")
        if abs(t["measured"]["duration_sec"] - DURATION_TARGET_SEC) > DURATION_TOL_SEC:
            errors.append(f"{r['file_id']}：时长不在 60.0±0.5 s")
        if not t.get("audio_file") or not t.get("sha256"):
            errors.append(f"{r['file_id']}：曲库缺少音频路径或 sha256")
        hc = t.get("human_check") or {}
        if hc.get("vocal") != "pass" or hc.get("instrumentation") != "pass":
            errors.append(f"{r['file_id']}：人工听感未通过")

    cal_ids = {r.get("file_id") for r in cal_music}
    if any(r.get("file_id") in cal_ids for r in acc_music):
        errors.append("验收库与校准库不得共用音频文件")
    if not freeze.get("allow_shared_master_between_libraries"):
        cal_masters = {master_id(r["file_id"]) for r in cal_music if r.get("file_id")}
        if any(master_id(r["file_id"]) in cal_masters for r in acc_music if r.get("file_id")):
            errors.append("校准库与验收库存在同源母版（默认不允许）")
    return errors


def build_schedule(freeze: Mapping[str, Any], tracks_doc: Mapping[str, Any],
                   scope: str = "full") -> list[dict[str, Any]]:
    """本次运行的轮次计划：order 从 1 连续编号；scope=calibration_only 时不含验收轮。"""
    if scope not in SCOPES:
        raise ValueError(f"场次范围只能是 {SCOPES}")
    by_id = {t["file_id"]: t for t in tracks_doc["tracks"]}

    def make(block: str, seq: Sequence[Mapping[str, Any]], offset: int) -> list[dict[str, Any]]:
        return [{
            "order": offset + i + 1, "round_id": r["round_id"], "block": block, "kind": r["kind"],
            "cell": r.get("cell") if r["kind"] == "music" else None,
            "file_id": r.get("file_id") if r["kind"] == "music" else None,
            "track": deepcopy(by_id[r["file_id"]]) if r["kind"] == "music" else None,
        } for i, r in enumerate(seq)]

    cal = make("calibration", freeze["calibration_sequence"], 0)
    acc = make("acceptance", freeze["acceptance_sequence"], len(cal)) if scope == "full" else []
    return cal + acc


def freeze_status(freeze: Mapping[str, Any]) -> dict[str, Any]:
    """正式模式仅在 16 项全部冻结、status=FROZEN 且有冻结人时才允许。"""
    items = freeze["checklist"]
    missing = [i["label"] for i in items if not i.get("frozen")]
    complete = not missing and freeze.get("status") == "FROZEN" and bool(freeze.get("frozen_by"))
    return {"total": len(items), "frozen": len(items) - len(missing), "missing": missing, "complete": complete}


def planned_seconds(freeze: Mapping[str, Any], plan: Sequence[Mapping[str, Any]], rehearsal: bool = False) -> int:
    """估算整场时长（秒，不含人工确认等待）。"""
    d = freeze["rehearsal_durations_sec" if rehearsal else "durations_sec"]
    rounds = len(plan)
    per_round = d["induce"] + d["pre_baseline"] + d["stimulus"]
    return int(rounds * per_round + max(0, rounds - 1) * d["rest"])


# ---------------------------------------------------------------- 设置校验
def validate_settings(settings: Mapping[str, Any], freeze: Mapping[str, Any]) -> dict[str, Any]:
    """校验并返回规范化副本；不修改入参，也不替用户补默认的未知项。"""
    if not isinstance(settings, Mapping):
        raise ValueError("会话配置必须是字典。")
    out = deepcopy(dict(settings))
    sid = str(settings.get("subject_id", "")).strip()
    if not SUBJECT_RE.fullmatch(sid):
        raise ValueError("匿名受试者编号只能包含1—24位英文字母、数字、下划线或短横线。")
    out["subject_id"] = sid
    day = str(settings.get("day_id", "")).strip()
    if not day:
        raise ValueError("请填写采集日期/批次编号。")
    out["day_id"] = day
    site = str(settings.get("reference_site", "")).strip()
    if not site or not any(k in site.casefold() for k in ("左", "右", "left", "right")) or "耳" not in site and "ear" not in site.casefold():
        raise ValueError("REF 耳夹位置须写明左耳或右耳，例如‘左耳垂’。")
    out["reference_site"] = site
    for key, allowed in (("scope", SCOPES), ("mode", MODES), ("listener_group", LISTENER_GROUPS)):
        if settings.get(key) not in allowed:
            raise ValueError(f"{key} 只能是 {allowed}")
    if settings.get("eye_state") not in ("open", "closed"):
        raise ValueError("眼态只能是 open 或 closed。")
    vol = settings.get("volume_pct")
    if isinstance(vol, bool) or not isinstance(vol, (int, float)) or not 10 <= vol <= 100:
        raise ValueError("音量需在 10–100 之间。")
    out["volume_pct"] = int(vol)
    out["note"] = str(settings.get("note", ""))
    if out["mode"] == "formal" and not freeze_status(freeze)["complete"]:
        raise ValueError("冻结清单未全部冻结：只能试运行，不能进行正式记录。")
    if out["mode"] == "formal" and not (freeze.get("scale") or {}).get("shuffle_items"):
        raise ValueError("正式模式要求问卷题序随机打乱（冻结配置 scale.shuffle_items=true）。")
    if out["mode"] == "formal" and out["listener_group"] == "pilot":
        raise ValueError("预试听者不能用于正式模式；请选择开发或验收听者。")
    out["protocol_id"] = PROTOCOL_ID
    out["plugin_version"] = VERSION
    return out


# ---------------------------------------------------------------- 受试者画面文字
def participant_text(name: str, info: Mapping[str, Any] | None = None) -> tuple[str, str]:
    """(大标题, 说明)。基线/刺激阶段只显示中央加号，保证各条件屏幕一致。"""
    if name in ("BASELINE", "STIMULUS"):
        return "+", ""
    table = {
        "GAME_READY": ("准备游戏", "请开始跑酷游戏（3 分钟）。\n操作者确认游戏已经开始后开始计时。"),
        "GAME": ("游戏进行中", "请继续玩游戏，放松但保持投入。计时结束会有提示音。"),
        "STAI_PRE": ("听前问卷", "请按“此刻”的真实感受作答，没有对错；不要在任何一题上停留太久。"),
        "STAI_POST": ("听后问卷", "请按“此刻”的真实感受作答，没有对错；不要在任何一题上停留太久。"),
        "REST": ("休息", "自由休息，不需要做任何事。"),
        "WAIT": ("请稍候", "操作者正在处理，请稍等。"),
        "END": ("实验结束", "谢谢。请等待操作者。"),
    }
    return table.get(name, (name, ""))
