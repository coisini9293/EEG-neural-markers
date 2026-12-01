# -*- coding: utf-8 -*-
"""
PLUGIN_FocusDigitCount_V5.py

迁移自原 EEG_Focus_Experiment.py：
1. baseline      睁眼基线 30s
2. relax         睁眼放松 30s
3. passive       被动观看 60s
4. focus         专注计数 60s
5. feedback      反馈10s（不公布答案）
6. alpha_check   闭眼验证 30s（中间另有过渡阶段）

原实验核心参数：
- STIM_INTERVAL = 1.2s
- TARGET_PROB = 0.20
- 每次随机目标数字
- 看到目标数字时只在心里默数
- 不按键、不说话

本插件不连接EEG。采集、帧号、raw_eeg.bin和标签全部由主平台V4统一负责。
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy import signal

PLUGIN_API = 2

PLUGIN_INFO = {
    "id": "focus_digit_count_v5",
    "name": "专注实验A｜数字目标计数+视觉匹配对照",
    "version": "5.3-research-order",
    "description": "现场轻负担版：被动观看与主动计数默认各60秒；主动计数后由受试者在刺激屏幕直接填写次数并自动核对。",
    "layout": "广域脑电",
    "duration_s": 263,
    "required_channels": ["Fz", "Cz", "O1", "O2"],
    "author": "EEG Platform",
}

# Visible release metadata (Beijing time, not file modification time).
PLUGIN_INFO['version'] = '5.4.0'
PLUGIN_INFO['released_at_beijing'] = '2026-10-17 19:54'
PLUGIN_INFO['release_id'] = 'R20261017-1954'
PLUGIN_INFO['display_short'] = '数字计数'
PLUGIN_INFO['release_notes'] = 'V19.1统一布局、任务随机计划、反馈归档与质控；本次添加源码版本追溯标签。'

STIM_INTERVAL = 1.2
TARGET_PROB = 0.20

_RUN_INFO = {}


def _make_timeline(duration_s, target_digit, seed):
    rng = random.Random(seed)
    timeline = []
    true_count = 0
    t = 0.0
    stim_index = 0

    while t < duration_s - 0.05:
        stim_index += 1
        is_target = rng.random() < TARGET_PROB

        if is_target:
            digit = target_digit
            true_count += 1
        else:
            choices = [d for d in range(10) if d != target_digit]
            digit = rng.choice(choices)

        timeline.append({
            "offset_s": round(t, 3),
            "event": "focus_stimulus",
            "display_text": str(digit),
            "payload": {
                "stim_index": stim_index,
                "stimulus": int(digit),
                "target_digit": int(target_digit),
                "is_target": bool(is_target),
            }
        })

        t += STIM_INTERVAL

    return timeline, true_count


def build_protocol(fast_mode=False):
    target_digit = random.randint(2, 9)
    seed = random.randint(100000, 999999)

    if fast_mode:
        baseline_s, relax_s, rest_s = 4, 8, 3
        prep_s, focus_s, feedback_s, alpha_s = 3, 12, 3, 8
    else:
        baseline_s, relax_s, rest_s = 30, 30, 8
        prep_s, focus_s, feedback_s, alpha_s = 8, 60, 10, 30

    # The durations are adjustable in focus_field_settings.json; simulation timings unchanged.
    if not fast_mode:
        cfg_path=Path(__file__).with_name('focus_field_settings.json')
        if cfg_path.exists():
            cfg=json.loads(cfg_path.read_text(encoding='utf-8-sig'))
            baseline_s=float(cfg.get('baseline_s',baseline_s))
            relax_s=float(cfg.get('relax_s',relax_s))
            focus_s=float(cfg.get('focus_s',focus_s))
            alpha_s=float(cfg.get('alpha_s',alpha_s))
            if not all(15<=v<=900 for v in [baseline_s,relax_s,focus_s,alpha_s]):
                raise ValueError('正式阶段时长均须在15~900秒之间')
    timeline, true_count = _make_timeline(
        focus_s, target_digit, seed
    )

    _RUN_INFO.clear()
    _RUN_INFO.update({
        "target_digit": target_digit,
        "seed": seed,
        "true_count": true_count,
        "fast_mode": bool(fast_mode),
        "stim_interval_s": STIM_INTERVAL,
        "target_probability": TARGET_PROB,
    })

    return [
        {
            "code": "TRANS_INTRO",
            "name": "实验说明｜数字计数",
            "duration_s": 2.0 if fast_mode else 8.0,
            "eyes": "open", "model_label": "exclude", "cycle": 0,
            "analyze": False, "center_text": "数字计数专注实验",
            "instruction": ("本次实验依次包括：睁眼基线、放松、数字计数、反馈和闭眼Alpha验证。"
                            "请保持坐姿舒适、尽量不动头部。目标数字只在开始前提示；"
                            "任务期间只在心里计数，不按键、不说话。每个关键阶段前都会提醒。"),
        },
        {
            "code": "TRANS_BASELINE",
            "name": "基线即将开始",
            "duration_s": 3.0,
            "eyes": "open", "model_label": "exclude", "cycle": 0,
            "analyze": False, "center_text": "睁眼基线",
            "instruction": "自然睁眼，注视中央定位点，不需要做计数或其他任务；请尽量少眨眼、少动头部。"
        },
        {
            "code": "BASELINE",
            "name": "睁眼基线",
            "duration_s": baseline_s,
            "eyes": "open",
            "model_label": "baseline",
            "cycle": 0,
            "analyze": True,
            "center_text": "+",
            "instruction": "注视中央十字，保持自然清醒、安静和静止。"
        },
        {
            "code": "TRANS_RELAX",
            "name": "放松阶段即将开始",
            "duration_s": 3.0,
            "eyes": "open", "model_label": "exclude", "cycle": 0,
            "analyze": False, "center_text": "安静放松",
            "instruction": "继续保持睁眼和固定注视，身体尽量不动；放松期间不要数数字。"
        },
        {
            "code": "RELAX",
            "name": "睁眼放松",
            "duration_s": relax_s,
            "eyes": "open",
            "model_label": "relax",
            "cycle": 0,
            "analyze": True,
            "center_text": "+",
            "instruction": "睁眼放松，不进行计数，不说话，尽量保持静止。"
        },
        {
            "code": "REST",
            "name": "休息过渡",
            "duration_s": rest_s,
            "eyes": "open",
            "model_label": "exclude",
            "cycle": 0,
            "analyze": False,
            "center_text": "",
            "instruction": "短暂休息，准备进入专注任务。"
        },
        {
            "code": "FOCUS_PREP",
            "name": "专注任务说明",
            "duration_s": prep_s,
            "eyes": "open",
            "model_label": "exclude",
            "cycle": 0,
            "analyze": False,
            "center_text": str(target_digit),
            "instruction": (
                f"本次目标数字是 {target_digit}。"
                f"看到数字 {target_digit} 时，在心里默数一次；"
                "不要按键、不要点击鼠标、不要说话。"
            )
        },
        {
            "code": "FOCUS",
            "name": "专注计数",
            "duration_s": focus_s,
            "eyes": "open",
            "model_label": "focus",
            "cycle": 0,
            "analyze": True,
            "center_text": "",
            "clear_stimulus_after_s": 1.15,
            "visual_mode": "digit_count",
            "timeline": timeline,
            "instruction": "专注观察中央数字，只在目标数字出现时心里默数。"
        },
        {
            "code": "FEEDBACK",
            "name": "结果反馈",
            "duration_s": feedback_s,
            "eyes": "open",
            "model_label": "exclude",
            "cycle": 0,
            "analyze": False,
            "center_text": "计数完成",
            "instruction": (
                "请记住自己刚才心中数到的次数。"
                "请在受试者屏幕直接输入你刚才数到的次数，不要询问实验员；真实次数在整体实验结束后显示。"
            )
        },
        {
            "code": "TRANS_ALPHA",
            "name": "闭眼验证即将开始",
            "duration_s": 3.0,
            "eyes": "open", "model_label": "exclude", "cycle": 0,
            "analyze": False, "center_text": "准备闭眼",
            "instruction": "倒数结束后请轻轻闭眼，保持清醒，不刻意思考；避免用力闭眼和挪动头部。"
        },
        {
            "code": "ALPHA_CHECK",
            "name": "闭眼Alpha验证",
            "duration_s": alpha_s,
            "eyes": "closed",
            "model_label": "alpha_check",
            "cycle": 0,
            "analyze": True,
            "center_text": "",
            "instruction": "轻轻闭眼，保持清醒、放松和静止。"
        },
    ]


def on_phase_start(ctx, phase):
    ctx.add_marker(
        event="focus_phase_start",
        note=phase["code"],
        payload={
            "model_label": phase.get("model_label", "exclude"),
            "target_digit": _RUN_INFO.get("target_digit"),
            "simulated": ctx.is_simulation,
        }
    )


def _band(f, pxx, lo, hi):
    m = (f >= lo) & (f < hi)
    return float(trapezoid(pxx[m], f[m])) if np.any(m) else 0.0


def _phase_segment(data, events, code, fs):
    e = next((x for x in events if x["code"] == code), None)
    if e is None:
        return None

    s = int(e["start_frame"])
    t = int(e["end_frame"])
    dur = max((t - s) / fs, 0.0)
    trim = min(1.0, dur * 0.10)

    s += int(trim * fs)
    t -= int(trim * fs)

    s = max(0, s)
    t = min(len(data), t)

    return data[s:t] if t > s else None


def _bands(x, fs):
    x = signal.detrend(np.asarray(x, dtype=float), type="linear")
    n = min(1024, len(x))

    f, p = signal.welch(
        x,
        fs=fs,
        nperseg=n,
        noverlap=n // 2,
        nfft=2048,
        window="hann",
        detrend=False
    )

    total = _band(f, p, 1, 40)
    eps = np.finfo(float).tiny

    return {
        "theta_rel": _band(f, p, 4, 8) / max(total, eps),
        "alpha_rel": _band(f, p, 8, 13) / max(total, eps),
        "beta_rel": _band(f, p, 13, 30) / max(total, eps),
    }


def analyze(ctx, data, events, fs, channel_names):
    session_dir = Path(ctx.session_dir)

    stimulus_rows = []

    for m in ctx.app.extra_markers:
        if m.get("event") != "focus_stimulus":
            continue

        payload = m.get("payload", {})

        stimulus_rows.append({
            "frame": m.get("frame", ""),
            "elapsed_s": m.get("elapsed_s", ""),
            "target_digit": payload.get("target_digit", ""),
            "stim_index": payload.get("stim_index", ""),
            "stimulus": payload.get("stimulus", ""),
            "is_target": payload.get("is_target", ""),
        })

    with open(
        session_dir / "focus_stimuli.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        fields = [
            "frame", "elapsed_s", "target_digit",
            "stim_index", "stimulus", "is_target"
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(stimulus_rows)

    spectral = {}

    for code in ("BASELINE", "RELAX", "FOCUS", "ALPHA_CHECK"):
        seg = _phase_segment(data, events, code, fs)

        if seg is None or len(seg) < fs * 3:
            continue

        per_channel = [
            _bands(seg[:, ch], fs)
            for ch in range(16)
        ]

        spectral[code] = {
            "median_theta_rel": float(np.median([x["theta_rel"] for x in per_channel])),
            "median_alpha_rel": float(np.median([x["alpha_rel"] for x in per_channel])),
            "median_beta_rel": float(np.median([x["beta_rel"] for x in per_channel])),
        }

    result = {
        "plugin_id": PLUGIN_INFO["id"],
        "data_source": "SIMULATED" if ctx.is_simulation else "REAL_EEG",
        "run_info": dict(_RUN_INFO),
        "stimuli_recorded": len(stimulus_rows),
        "phase_spectral_summary": spectral,
        "summary_cn": (
            f"专注/放松插件完成；共记录 {len(stimulus_rows)} 个数字刺激，"
            f"目标数字={_RUN_INFO.get('target_digit')}，"
            f"实际目标出现={_RUN_INFO.get('true_count')}次。"
            + (
                " 当前是模拟数据，只验证刺激、标签和插件流程。"
                if ctx.is_simulation
                else
                " 当前是真实EEG；频谱摘要仅用于快速质控，不代表专注分类准确率。"
            )
        )
    }

    (
        session_dir / "focus_plugin_summary.json"
    ).write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    return result


# ============================================================
# V4 extension: visually matched passive-digit control condition
# ============================================================
PROTOCOL_MODE = 'matched'
TASK_ORDER = 'PASSIVE_FIRST'
ORDER_SEED = None

def set_task_order(order, seed=None):
    global TASK_ORDER, ORDER_SEED
    order = str(order).upper()
    if order not in ('PASSIVE_FIRST', 'ACTIVE_FIRST'):
        raise ValueError('task_order only PASSIVE_FIRST / ACTIVE_FIRST')
    TASK_ORDER = order
    ORDER_SEED = seed

_BASE_BUILD_PROTOCOL = build_protocol
_BASE_ANALYZE = analyze

def set_protocol_mode(mode):
    global PROTOCOL_MODE
    if mode not in ('matched','classic'):
        raise ValueError('protocol_mode only matched / classic')
    PROTOCOL_MODE=mode


def build_protocol(fast_mode=False):
    proto=_BASE_BUILD_PROTOCOL(fast_mode=fast_mode)
    _RUN_INFO['protocol_mode']=PROTOCOL_MODE
    _RUN_INFO['behavior_feedback_revealed_to_subject']=False
    if PROTOCOL_MODE!='matched':
        return proto

    focus_phase=next(p for p in proto if p['code']=='FOCUS')
    duration=float(focus_phase['duration_s'])
    target=int(_RUN_INFO['target_digit'])
    passive_seed=int(_RUN_INFO['seed'])+9876
    passive_timeline,_=_make_timeline(duration,target,passive_seed)
    for item in passive_timeline:
        item['event']='passive_digit_stimulus'
        item['payload']['task_mode']='passive_view_no_count'
        # No explicit target is given to participants during passive phase.
    for item in focus_phase['timeline']:
        item['payload']['task_mode']='active_target_count'

    # Passive visual stimulation before learning the target digit reduces
    # stimulus-present vs stimulus-absent confounding; task-order cannot be
    # perfectly counterbalanced within a single session. Repeat across sessions.
    passive=[
       dict(code='TRANS_PASSIVE',name='视觉匹配对照说明',duration_s=3.0 if fast_mode else 5.0,
            eyes='open',model_label='exclude',cycle=0,analyze=False,
            center_text='接下来只看数字，不需要计数',
            instruction='屏幕将出现连续数字。请自然观看，不记数字、不计数、不按键、尽量保持头部不动。'),
       dict(code='PASSIVE_DIGITS',name='被动观看数字｜视觉对照',duration_s=duration,
            eyes='open',model_label='passive_visual',cycle=0,analyze=True,
            center_text='',visual_mode='digit_count',timeline=passive_timeline,
            clear_stimulus_after_s=1.15,
            instruction='仅看数字，不做目标计数。与正式计数阶段采用相同类型的数字显示和节奏。'),
       dict(code='TRANS_FOCUS',name='从观看切换到计数',duration_s=3.0 if fast_mode else 5.0,
            eyes='open',model_label='exclude',cycle=0,analyze=False,
            center_text='观看结束，稍后开始计数',
            instruction='允许自然眨眼。下一阶段开始前会提示目标数字，正式计数时请只在心里统计目标出现次数。'),
    ]
    focus_idx=next(i for i,p in enumerate(proto) if p['code']=='FOCUS_PREP')
    proto[focus_idx:focus_idx]=passive
    _RUN_INFO['passive_stimuli_count']=len(passive_timeline)
    _RUN_INFO['control_design']='visually_matched_passive_active_with_order_logged'
    _RUN_INFO['task_order']=TASK_ORDER
    _RUN_INFO['order_assignment_seed']=ORDER_SEED
    if TASK_ORDER == 'ACTIVE_FIRST':
        # Active is immediately followed by feedback: digit-answer window needs
        # the next phase to be FEEDBACK. Then passive viewing follows, with an
        # explicit instruction against further counting. This condition remains
        # subject to possible target-knowledge carryover and is NOT blindly
        # equivalent to passive-first in psychological interpretation.
        moved=[proto.pop(i) for i in range(focus_idx+2, focus_idx-1, -1)]
        # The above slice pops in reverse: TRANS_PASSIVE, PASSIVE_DIGITS,
        # TRANS_FOCUS were inserted at focus_idx...focus_idx+2; reorder safely.
        moved.reverse()
        a=next(i for i,x in enumerate(proto) if x['code']=='FEEDBACK')
        proto[a+1:a+1]=[moved[0],moved[1]]
        # TRANS_FOCUS is redundant if FOCUS comes before passive.
        _RUN_INFO['passive_target_known_after_active']=True
        intro=next(x for x in proto if x['code']=='TRANS_INTRO')
        intro['instruction']='本轮先主动计数，填写本人答案后再被动观看数字。后段请不再计数；此顺序存在目标知识残留风险，分析时须控制。'
    else:
        _RUN_INFO['passive_target_known_after_active']=False

    _RUN_INFO['interpretation_warning']='passive visual vs active counting; task order must be controlled across sessions.'
    PLUGIN_INFO['duration_s']=sum(float(p['duration_s']) for p in proto)
    return proto


def analyze(ctx,data,events,fs,channel_names):
    result=_BASE_ANALYZE(ctx,data,events,fs,channel_names)
    path=Path(ctx.session_dir)
    if PROTOCOL_MODE=='matched':
        rows=[]
        for m in ctx.app.extra_markers:
            if m.get('event')!='passive_digit_stimulus':continue
            payload=m.get('payload',{})
            rows.append(dict(frame=m.get('frame',''),elapsed_s=m.get('elapsed_s',''),
                             stim_index=payload.get('stim_index',''),
                             stimulus=payload.get('stimulus',''),
                             target_digit_hidden_from_subject=True))
        with (path/'passive_digit_stimuli.csv').open('w',newline='',encoding='utf-8-sig') as f:
            fields=['frame','elapsed_s','stim_index','stimulus','target_digit_hidden_from_subject']
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader();writer.writerows(rows)
        passive=_phase_segment(data,events,'PASSIVE_DIGITS',fs)
        if passive is not None and len(passive)>=fs*3:
            per_channel=[_bands(passive[:,ch],fs) for ch in range(16)]
            result['phase_spectral_summary']['PASSIVE_DIGITS']={
                'median_theta_rel':float(np.median([v['theta_rel'] for v in per_channel])),
                'median_alpha_rel':float(np.median([v['alpha_rel'] for v in per_channel])),
                'median_beta_rel':float(np.median([v['beta_rel'] for v in per_channel])),
            }
        result['passive_digit_stimuli_recorded']=len(rows)
        result['interpretation']='Compare matched passive-digit visual stimulation with active target counting; movement/eye artifacts and task-order remain possible.'
    result['behavior_response_required']='Participant reports count directly on the stimulus screen immediately after active counting.'
    (path/'focus_plugin_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result


# Integrated operator feedback definition. The V19 host renders this inside the
# plugin workflow immediately after stopping the EEG recorder.
def feedback_spec():
    return {
        'title':'数字计数｜结束后立即核对',
        'intro':'受试者计数结束时直接在刺激屏幕输入。本表单仅用于后续可追溯核对。',
        'fields':[
            {'id':'reported_count','label':'受试者报告的目标数字次数','kind':'integer','required':True,'min':0,'max':999},
            {'id':'task_difficulty','label':'主观任务难度（1低－7高）','kind':'scale'},
            {'id':'notes','label':'异常情况/备注','kind':'text'},
        ]
    }

def feedback_postprocess(values):
    expected = _RUN_INFO.get('true_count')
    target = _RUN_INFO.get('target_digit')
    answer = values.get('reported_count')
    comparison = {'target_digit':target, 'true_count':expected,
                  'reported_count':answer,'protocol_mode':_RUN_INFO.get('protocol_mode')}
    if answer is not None and expected is not None:
        comparison['absolute_error'] = abs(int(answer)-int(expected))
        comparison['exact_match'] = bool(int(answer)==int(expected))
    return comparison

# V20 release metadata: original plugin protocol retained, host compatibility updated.
PLUGIN_INFO.update(release_id="R20261019-V20-RC4", released_at_beijing="2026-10-19", version=PLUGIN_INFO["version"]+".v20")

# RC7: host freezes the actual physical channel map for every session.
PLUGIN_INFO.update(supported_layouts=["广域脑电","运动意图"],release_id="R20261020-V20-RC7",released_at_beijing="2026-10-20",version=PLUGIN_INFO["version"]+".rc7")
