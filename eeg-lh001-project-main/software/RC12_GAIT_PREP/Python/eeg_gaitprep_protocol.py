"""Locked, dependency-free protocol for the RC12 gait preparation experiment.

Instruction labels are experimental conditions, never measured intent or model
predictions. Physical electrode mapping is an explicit per-session setting.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import date as Date
import random
import re

VERSION = "1.2.0"
RELEASE_DATE = "2026-11-12"
PROTOCOL_ID = "gaitprep_rc12_1.2.0"
BASELINE_ID = "RC12_GAIN12_NOTIFY_RLD_OFF_20261110"
DEFAULT_MAPPING = "wide16_v1"
MAPPINGS = {
    "wide16_v1": {
        "name": "广域脑电16通道（当前采集基线）",
        "channels": ["Fp1", "F3", "F7", "C3", "T7", "P3", "O1", "Fz",
                     "Fp2", "F4", "F8", "C4", "T8", "P4", "O2", "Cz"],
        "source": "RC12 platform TASKS[广域脑电] and config/current_acquisition.json",
    },
    "motor16_gaitprep_v1": {
        "name": "运动意图16通道（仅实际换线后选择）",
        "channels": ["C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4", "FCz",
                     "CPz", "Fz", "P3", "Pz", "P4", "O1", "Oz", "O2"],
        "source": "RC12 platform TASKS[运动意图]",
    },
}
LABELS = ("quiet_stand", "prepare_step")
REVIEW_FIELDS = ["index", "decision", "task_compliance", "early_movement",
                 "eye_head_jaw_motion", "signal_issue", "reviewer", "notes"]
PHASE_SECONDS = {"settle": 2.0, "baseline": 3.0, "cue": 2.0,
                 "go": 3.0, "recovery": 5.0}
SEATED_BREAK_SECONDS = 60.0
DEFAULT_REST_EVERY = 8
SUPPORTED_PROTOCOLS = ("1.1.0", "1.2.0")
DISPLAY_REVISION = "central_fixation_2026-11-12.2"

def rest_interval(value):
    if isinstance(value, bool) or value not in (4, 8, "4", "8"):
        raise ValueError("坐休间隔只能为4轮或8轮。")
    return int(value)

def rest_signature(protocol):
    if protocol.get("version") == "1.1.0":
        return {"protocol_version": "1.1.0", "rest_every_trials": 4, "display_revision": protocol.get("instruction_revision", "legacy_1.1.0")}
    return {"protocol_version": protocol.get("version"), "rest_every_trials": rest_interval(protocol.get("rest_every_trials")), "display_revision": protocol.get("display_revision")}

QC_PREPARATION_SECONDS = 5.0
QC_RECORDING_SECONDS = 30.0
ACQUISITION_REQUIREMENTS = {
    "baseline_id": BASELINE_ID,
    "afe_pga_gain": 12,
    "timing_profile": 2,
    "timing_mode": "NOTIFY",
    "rld_enabled": False,
    "ref_connection": "ear_clip_to_REF",
    "rld_connection": "cap_AFz_GND_to_RLD",
    "reference_method": "physical_common_reference_no_rereference",
    "sampling_rate_source": "device_timestamps_and_channel_slot_offsets",
    "qc_required_electrodes": ["Cz"],
    "qc_auxiliary_electrodes": ["C3", "C4"],
}


def mapping_rows(mapping_id=DEFAULT_MAPPING):
    """Hardware CH numbers are zero-based; connector positions are one-based."""
    if mapping_id not in MAPPINGS:
        raise ValueError("未知接线布局，必须选择并核对实际16通道接线。")
    return [{"hardware_channel": i, "channel_id": f"CH{i}",
             "connector_position": i + 1, "electrode": name}
            for i, name in enumerate(MAPPINGS[mapping_id]["channels"])]


def _required_text(settings, key, caption):
    value = settings.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"请填写{caption}。")
    value = value.strip()
    if value.casefold() in {"unknown", "none", "null", "n/a", "未知", "未填写", "不详"}:
        raise ValueError(f"{caption}不能填写为未知。")
    return value


def validate_settings(settings):
    """Return a copy with explicit metadata; never change original settings."""
    if not isinstance(settings, dict):
        raise ValueError("会话配置必须是字典。")
    result = deepcopy(settings)
    result["subject_id"] = _required_text(settings, "subject_id", "匿名受试者编号")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", result["subject_id"]):
        raise ValueError("匿名受试者编号只能包含1—24位英文字母、数字、下划线或短横线。")
    result["day_id"] = _required_text(settings, "day_id", "采集日期/批次编号")
    result["reference_site"] = _required_text(settings, "reference_site", "REF耳夹实际位置及左右侧")
    site = result["reference_site"].casefold()
    if not any(x in site for x in ("左", "右", "left", "right")):
        raise ValueError("REF耳夹位置须写明左耳或右耳，例如‘左耳垂’。")
    if not any(x in site for x in ("耳", "ear")):
        raise ValueError("本版接线要求耳夹接REF，请填写具体耳部位置。")
    if result.get("side") not in ("left", "right"):
        raise ValueError("必须明确本次左脚或右脚先迈步。")
    if result.get("mode") not in ("short", "formal"):
        raise ValueError("实验长度只能为short或formal。")
    if result.get("purpose") not in ("development", "validation"):
        raise ValueError("必须明确开发熟悉或独立日期验证用途。")
    if result["mode"] == "short" and result["purpose"] == "validation":
        raise ValueError("短版只用于熟悉和流程检查，不能用作独立日期验证。")
    result.setdefault("mapping_id", DEFAULT_MAPPING)
    mapping_rows(result["mapping_id"])
    result.setdefault("date", Date.today().isoformat())
    try:
        day = Date.fromisoformat(result["date"])
    except (ValueError, TypeError):
        raise ValueError("采集日期必须使用真实当地日期YYYY-MM-DD。") from None
    if day.isoformat() != result["date"]:
        raise ValueError("采集日期须使用YYYY-MM-DD，不接受紧缩日期。")
    # UI records the actual local date. Historical imports keep their own dates;
    # this validator does not silently rewrite them or invent a date from day_id.
    result["channels"] = list(MAPPINGS[result["mapping_id"]]["channels"])
    result["channel_mapping"] = mapping_rows(result["mapping_id"])
    result["baseline_id"] = BASELINE_ID
    result["protocol_id"] = PROTOCOL_ID
    result["reference_method"] = "physical_common_reference_no_rereference"
    result["note"] = str(result.get("note", ""))
    result["rest_every_trials"] = rest_interval(settings.get("rest_every_trials", DEFAULT_REST_EVERY))
    result["display_revision"] = DISPLAY_REVISION
    result["randomization_block_trials"] = 4
    return result


def blank_review(index):
    return {"index": index, "decision": "unreviewed", "task_compliance": "unknown",
            "early_movement": "unknown", "eye_head_jaw_motion": "unknown",
            "signal_issue": "unknown", "reviewer": "", "notes": ""}


def blank_reviews(plan):
    return [blank_review(trial["index"]) for trial in plan]


def make_plan(seed, mode="short", purpose="development"):
    """Balance labels within each block; balance waiting times within each role.

    A validation day has 8 calibration trials followed by 24 locked test trials.
    Condition timing is identically distributed, so delay is not a label cue.
    """
    if mode not in ("short", "formal") or purpose not in ("development", "validation"):
        raise ValueError("实验模式或用途无效。")
    if mode == "short" and purpose == "validation":
        raise ValueError("短版不可用作独立日期验证。")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("随机种子必须是整数。")
    rng = random.Random(seed)
    # Each segment is independently balanced, including its 4/5/6-second delays.
    segments = [(2, [4.0, 4.0, 6.0, 6.0], "practice")] if mode == "short" else [
        (2, [4.0, 5.0, 5.0, 6.0], "daily_calibration" if purpose == "validation" else "development"),
        (6, [4.0] * 4 + [5.0] * 4 + [6.0] * 4, "locked_test" if purpose == "validation" else "development"),
    ]
    trials = []
    for blocks, delays, role in segments:
        delay_pool = {label: list(delays) for label in LABELS}
        for values in delay_pool.values():
            rng.shuffle(values)
        for _ in range(blocks):
            block = len(trials) // 4 + 1
            labels = list(LABELS) * 2
            rng.shuffle(labels)
            for label in labels:
                index = len(trials)
                trials.append({"index": index, "trial_id": f"T{index+1:03d}",
                    "block": block, "label": label, "instruction_label": label,
                    "role": role, "prepare_seconds": delay_pool[label].pop(),
                    "complete": False, "review": blank_review(index)})
    return trials


def phase_schedule(trial):
    """Displayed preparation and GO screens are identical for both conditions."""
    if trial["label"] not in LABELS:
        raise ValueError("未知任务条件。")
    delay = float(trial["prepare_seconds"])
    if delay not in (4.0, 5.0, 6.0):
        raise ValueError("准备期时长须为预先固定的4、5或6秒。")
    text = "准备迈步" if trial["label"] == "prepare_step" else "继续静站"
    return [
        {"phase": "settle", "duration_s": 2.0, "center_text": "+", "manual_gate": False},
        {"phase": "baseline", "duration_s": 3.0, "center_text": "+", "manual_gate": False},
        {"phase": "cue", "duration_s": 2.0, "center_text": text, "manual_gate": False},
        {"phase": "preparation", "duration_s": delay, "center_text": "+", "manual_gate": False},
        {"phase": "go", "duration_s": 3.0, "center_text": "执行", "manual_gate": False},
        {"phase": "recovery", "duration_s": 5.0, "center_text": "返回起点" if trial["label"] == "prepare_step" else "放松静站", "manual_gate": True},
    ]


def planned_duration_seconds(plan, include_qc=False, rest_every_trials=DEFAULT_REST_EVERY):
    """Minimum clock time; operator waits, reading and cap fitting are extra."""
    cadence = rest_interval(rest_every_trials)
    if not plan:
        return QC_PREPARATION_SECONDS + QC_RECORDING_SECONDS if include_qc else 0.0
    total = sum(sum(p["duration_s"] for p in phase_schedule(t)) for t in plan)
    total += ((len(plan) - 1) // cadence) * SEATED_BREAK_SECONDS
    if include_qc:
        total += QC_PREPARATION_SECONDS + QC_RECORDING_SECONDS
    return total


def duration_summary(plan, rest_every_trials=DEFAULT_REST_EVERY):
    seconds = planned_duration_seconds(plan, rest_every_trials=rest_every_trials)
    qc = QC_PREPARATION_SECONDS + QC_RECORDING_SECONDS
    return {"trial_count": len(plan), "block_count": len({t["block"] for t in plan}),
            "rest_every_trials": rest_interval(rest_every_trials), "seated_break_count": max(0,(len(plan)-1)//rest_interval(rest_every_trials)),
            "planned_minimum_duration_s": seconds, "qc_minimum_duration_s": qc,
            "minimum_with_qc_s": seconds + qc,
            "display": f"至少{int(seconds)//60}分{int(seconds)%60:02d}秒；另加35秒质控及阅读/人工等待",
            "excludes": "reading, fitting, standing/reset confirmation and extra seated recovery"}


def session_metadata(settings, plan, analysis_config, analysis_config_hash):
    """Snapshot the plan and the canonical analysis configuration before capture."""
    meta = validate_settings(settings)
    meta.update(version=VERSION, release_date=RELEASE_DATE, trials=deepcopy(plan),
                acquisition_requirements=deepcopy(ACQUISITION_REQUIREMENTS),
                task_definition={"action": "cued_single_step_preparation", "side": meta["side"],
                    "labels_are": "randomized_instructions_not_measured_intent",
                    "instruction": instruction_text(meta["side"], meta["rest_every_trials"])},
                analysis_config=deepcopy(analysis_config), analysis_config_sha256=str(analysis_config_hash),
                duration=duration_summary(plan,meta["rest_every_trials"]), output_devices="none",
                clinical_claim=False, fingerprint_claim=False)
    return meta


def instruction_text(side, rest_every_trials=DEFAULT_REST_EVERY):
    if side not in ("left", "right"):
        raise ValueError("必须指定本次先迈左脚或右脚。")
    foot = "左脚" if side == "left" else "右脚"
    return (
        f"本次由{foot}先迈一小步。地面贴双脚起始轮廓与迈步脚目标轮廓；先试走找到舒适小步，量脚跟向前位移（厘米）并记录。另一脚始终不跟上。\n\n"
        "1. 操作者确认已安全站稳后开始。先稳定2秒，再安静看加号3秒；此时还不知道本轮条件，不猜测、不提前准备。\n\n"
        f"2. 看到‘准备迈步’：准备在后面的‘执行’信号出现时，用{foot}向前迈一小步。等待加号期间双脚着地，不提前移重心，不数秒。这是准备真实迈一步，不是反复想象抬脚尖。\n\n"
        "3. 看到‘继续静站’：保持自然站立；后面出现‘执行’信号时仍不迈步。两类等待阶段画面相同，均只显示加号。\n\n"
        f"4. 只有准备迈步轮，在‘执行’出现后用{foot}迈一步并安全站稳，另一只脚留在原处。不要追求速度，不要突然跨大步。\n\n"
        "5. 迈步轮显示‘返回起点’，把迈出的脚放回地面起始标记（原脚印），这就是复位；静站轮显示‘放松静站’，留在原位即可。恢复至少5秒后，操作者确认站稳，按一下并松开空格/回车继续；受试者不操作键鼠。\n\n"
        f"6. 每{rest_interval(rest_every_trials)}轮坐下休息至少60秒（最后一轮结束后不再计时）。休息结束后仍需操作者确认站稳才继续。疲劳、不稳或不适立即停止；不必为完成轮数勉强坚持。\n\n"
        "请如实报告提前动脚、移重心、眨眼/头动/咬牙、想错指令或信号问题。逐轮复核未填写时保留‘未知’，不视为没有伪迹。"
    )
