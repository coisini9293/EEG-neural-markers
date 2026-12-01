# -*- coding: utf-8 -*-
"""
PLUGIN_AlphaValidation_V2_FIELD.py
============================

示例正式插件：睡眠 Alpha 基础验证

这个文件可以单独保存、发送给别人、导入到 EEG_PLUGIN_PLATFORM_V2.py。

插件自身：
- 不连接 ESP32
- 不打开 socket
- 不负责 raw_eeg.bin
- 只定义实验阶段 + 实验后分析
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy import signal

import matplotlib
matplotlib.use("Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PLUGIN_API = 1

PLUGIN_INFO = {
    "id": "alpha_validation",
    "name": "睁闭眼Alpha验证｜两轮短版",
    "version": "2.0-field",
    "description": "2轮睁闭眼反应短版；输出O1/O2 Alpha变化。",
    "layout": "广域脑电",
    "duration_s": 130,
    "required_channels": ["O1", "O2"],
    "author": "EEG Platform",
}

# Visible release metadata (Beijing time, not file modification time).
PLUGIN_INFO['version'] = '2.1.0'
PLUGIN_INFO['released_at_beijing'] = '2026-10-17 19:54'
PLUGIN_INFO['release_id'] = 'R20261017-1954'
PLUGIN_INFO['display_short'] = '睁闭眼Alpha'
PLUGIN_INFO['release_notes'] = 'V19.1统一布局、任务随机计划、反馈归档与质控；本次添加源码版本追溯标签。'


def build_protocol(fast_mode=False):
    if fast_mode:
        return [
            {
                "code": "SETTLE",
                "name": "准备",
                "duration_s": 4,
                "eyes": "open",
                "cycle": 0,
                "analyze": False,
                "instruction": "框架测试准备。"
            },
            {
                "code": "EO1",
                "name": "快速测试：睁眼",
                "duration_s": 8,
                "eyes": "open",
                "cycle": 1,
                "analyze": True,
                "instruction": "睁眼阶段。模拟模式下无需真实执行。"
            },
            {
                "code": "TRANS_CLOSE1",
                "name": "闭眼过渡",
                "duration_s": 2,
                "eyes": "transition",
                "cycle": 1,
                "analyze": False,
                "instruction": "切换阶段。"
            },
            {
                "code": "EC1",
                "name": "快速测试：闭眼",
                "duration_s": 8,
                "eyes": "closed",
                "cycle": 1,
                "analyze": True,
                "instruction": "闭眼阶段。模拟模式下无需真实执行。"
            },
            {
                "code": "TRANS_OPEN1",
                "name": "结束过渡",
                "duration_s": 2,
                "eyes": "transition",
                "cycle": 1,
                "analyze": False,
                "instruction": "即将结束。"
            },
        ]

    protocol = [
        {
            "code": "SETTLE",
            "name": "实验准备",
            "duration_s": 10,
            "eyes": "open",
            "cycle": 0,
            "analyze": False,
            "instruction": "睁眼，注视中央，身体放松，保持不动。"
        }
    ]

    for cycle in (1, 2):
        protocol.extend([
            {
                "code": f"EO{cycle}",
                "name": f"第{cycle}轮：睁眼",
                "duration_s": 25,
                "eyes": "open",
                "cycle": cycle,
                "analyze": True,
                "instruction": "睁眼，注视中央十字，保持放松、不要说话。"
            },
            {
                "code": f"TRANS_CLOSE{cycle}",
                "name": "闭眼过渡",
                "duration_s": 5,
                "eyes": "transition",
                "cycle": cycle,
                "analyze": False,
                "instruction": "现在轻轻闭眼，闭好后保持不动。"
            },
            {
                "code": f"EC{cycle}",
                "name": f"第{cycle}轮：闭眼",
                "duration_s": 25,
                "eyes": "closed",
                "cycle": cycle,
                "analyze": True,
                "instruction": "保持闭眼、清醒、放松，不要移动。"
            },
            {
                "code": f"TRANS_OPEN{cycle}",
                "name": "睁眼过渡",
                "duration_s": 5,
                "eyes": "transition",
                "cycle": cycle,
                "analyze": False,
                "instruction": "现在睁眼，重新注视中央。"
            },
        ])

    return protocol


def on_phase_start(ctx, phase):
    ctx.add_marker(
        event="alpha_phase_start",
        note=phase["code"],
        payload={
            "plugin": PLUGIN_INFO["id"],
            "simulated": ctx.is_simulation,
        }
    )


def _band_power(f, pxx, lo, hi):
    mask = (f >= lo) & (f < hi)

    if not np.any(mask):
        return 0.0

    return float(
        trapezoid(
            pxx[mask],
            f[mask]
        )
    )


def _psd_metrics(x, fs):
    x = np.asarray(
        x,
        dtype=np.float64
    )

    if len(x) < fs * 3:
        raise RuntimeError(
            "阶段数据不足3秒"
        )

    x = signal.detrend(
        x,
        type="linear"
    )

    nperseg = min(
        1024,
        len(x)
    )

    f, pxx = signal.welch(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        nfft=2048,
        detrend=False,
        scaling="density",
    )

    total = _band_power(
        f,
        pxx,
        1.0,
        40.0
    )

    alpha = _band_power(
        f,
        pxx,
        8.0,
        13.0
    )

    return {
        "f": f,
        "pxx": pxx,
        "alpha_rel": (
            alpha
            /
            max(
                total,
                np.finfo(float).tiny
            )
        ),
    }


def _event(events, code):
    for e in events:
        if e["code"] == code:
            return e

    return None


def _segment(data, event, fs):
    s = int(
        event["start_frame"]
    )

    t = int(
        event["end_frame"]
    )

    duration = (
        t - s
    ) / fs

    trim = min(
        3.0,
        max(
            0.5,
            duration * 0.12
        )
    )

    s += int(
        trim * fs
    )

    t -= int(
        trim * fs
    )

    s = max(
        0,
        s
    )

    t = min(
        len(data),
        t
    )

    if t <= s:
        raise RuntimeError(
            f"{event['code']}无有效数据"
        )

    return data[s:t]


def analyze(
    ctx,
    data,
    events,
    fs,
    channel_names
):
    session_dir = Path(
        ctx.session_dir
    )

    o1 = channel_names.index(
        "O1"
    )

    o2 = channel_names.index(
        "O2"
    )

    cycles = []

    for cycle in (1, 2):
        if (
            _event(
                events,
                f"EO{cycle}"
            )
            is not None
            and
            _event(
                events,
                f"EC{cycle}"
            )
            is not None
        ):
            cycles.append(
                cycle
            )

    if not cycles:
        raise RuntimeError(
            "没有完整EO/EC周期"
        )

    rows = []

    psd_store = {
        "O1": {
            "open": [],
            "closed": [],
        },
        "O2": {
            "open": [],
            "closed": [],
        },
    }

    for cycle in cycles:
        eo_data = _segment(
            data,
            _event(
                events,
                f"EO{cycle}"
            ),
            fs
        )

        ec_data = _segment(
            data,
            _event(
                events,
                f"EC{cycle}"
            ),
            fs
        )

        for ch, name in (
            (o1, "O1"),
            (o2, "O2"),
        ):
            eo = _psd_metrics(
                eo_data[:, ch],
                fs
            )

            ec = _psd_metrics(
                ec_data[:, ch],
                fs
            )

            ratio = (
                ec["alpha_rel"]
                /
                max(
                    eo["alpha_rel"],
                    np.finfo(float).tiny
                )
            )

            rows.append({
                "cycle": cycle,
                "electrode": name,
                "open_alpha_rel": (
                    eo["alpha_rel"]
                ),
                "closed_alpha_rel": (
                    ec["alpha_rel"]
                ),
                "closed_open_ratio": ratio,
            })

            psd_store[name][
                "open"
            ].append(
                (
                    eo["f"],
                    eo["pxx"]
                )
            )

            psd_store[name][
                "closed"
            ].append(
                (
                    ec["f"],
                    ec["pxx"]
                )
            )

    with open(
        session_dir
        /
        "plugin_alpha_results.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        fields = list(
            rows[0].keys()
        )

        w = csv.DictWriter(
            f,
            fieldnames=fields
        )

        w.writeheader()
        w.writerows(
            rows
        )

    cycle_ratios = {}

    for cycle in cycles:
        cycle_ratios[str(cycle)] = float(
            np.median(
                [
                    r[
                        "closed_open_ratio"
                    ]
                    for r in rows
                    if r["cycle"] == cycle
                ]
            )
        )

    median_ratio = float(
        np.median(
            [
                r["closed_open_ratio"]
                for r in rows
            ]
        )
    )

    if ctx.is_simulation:
        verdict = (
            "SIMULATED_PLUGIN_PIPELINE_PASS"
        )

        summary_cn = (
            f"模拟插件流程通过："
            f"O1/O2闭眼Alpha比值中位数={median_ratio:.2f}。"
            f"该结果仅用于验证软件，不代表真实脑电。"
        )

    else:
        strong = sum(
            v >= 1.15
            for v in cycle_ratios.values()
        )

        if (
            len(cycles) >= 2
            and
            strong >= 2
            and
            median_ratio >= 1.20
        ):
            verdict = (
                "STRONG_ALPHA_RESPONSE"
            )

            summary_cn = (
                f"真实Alpha实验出现可重复闭眼增强，"
                f"总体中位比值={median_ratio:.2f}。"
            )

        else:
            verdict = (
                "ALPHA_INCONCLUSIVE"
            )

            summary_cn = (
                f"插件流程正常，但本次真实Alpha"
                f"反应不够稳定，中位比值={median_ratio:.2f}。"
            )

    result = {
        "plugin_id": (
            PLUGIN_INFO["id"]
        ),
        "data_source": (
            "SIMULATED"
            if ctx.is_simulation
            else "REAL_EEG"
        ),
        "cycles": cycles,
        "cycle_ratios": (
            cycle_ratios
        ),
        "median_ratio": (
            median_ratio
        ),
        "verdict": verdict,
        "summary_cn": summary_cn,
    }

    (
        session_dir
        /
        "plugin_analysis.json"
    ).write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    # 每轮先PSD，再平均，不直接拼接不连续时段
    for name in (
        "O1",
        "O2"
    ):
        open_list = (
            psd_store[name]["open"]
        )

        closed_list = (
            psd_store[name]["closed"]
        )

        f = open_list[0][0]

        open_mean = np.mean(
            np.vstack(
                [
                    p
                    for _, p
                    in open_list
                ]
            ),
            axis=0
        )

        closed_mean = np.mean(
            np.vstack(
                [
                    p
                    for _, p
                    in closed_list
                ]
            ),
            axis=0
        )

        mask = (
            (f >= 1)
            &
            (f <= 40)
        )

        fig = plt.figure(
            figsize=(8.0, 4.6)
        )

        ax = fig.add_subplot(
            111
        )

        ax.plot(
            f[mask],
            10
            *
            np.log10(
                open_mean[mask]
                +
                np.finfo(float).tiny
            ),
            label="Eyes Open"
        )

        ax.plot(
            f[mask],
            10
            *
            np.log10(
                closed_mean[mask]
                +
                np.finfo(float).tiny
            ),
            label="Eyes Closed"
        )

        ax.axvspan(
            8,
            13,
            alpha=0.12,
            label="Alpha 8-13 Hz"
        )

        ax.set_xlabel(
            "Frequency (Hz)"
        )

        ax.set_ylabel(
            "PSD (dB)"
        )

        ax.set_title(
            f"{name} Alpha Validation"
        )

        ax.legend()
        ax.grid(
            True,
            alpha=0.2
        )

        fig.tight_layout()

        fig.savefig(
            session_dir
            /
            f"plugin_{name}_PSD.png",
            dpi=160
        )

        plt.close(
            fig
        )

    return result


def feedback_spec():
    return {'title':'睁闭眼Alpha｜完成确认',
      'intro':'检查阶段执行情况和睁闭眼遵循情况；主观确认不能替代脑电质量分析。',
      'fields':[
        {'id':'eyes_compliance','label':'是否按口令睁眼、闭眼','kind':'choice','choices':['全部遵循','部分遵循','未遵循','不确定'],'required':True},
        {'id':'distractions','label':'明显动作/眨眼/咳嗽等干扰','kind':'choice','choices':['无明显干扰','有干扰','不确定']},
        {'id':'notes','label':'干扰阶段或备注','kind':'text'},
      ]}

# V20 release metadata: original plugin protocol retained, host compatibility updated.
PLUGIN_INFO.update(release_id="R20261019-V20-RC4", released_at_beijing="2026-10-19", version=PLUGIN_INFO["version"]+".v20")

# RC7: host freezes the actual physical channel map for every session.
PLUGIN_INFO.update(supported_layouts=["广域脑电","运动意图"],release_id="R20261020-V20-RC7",released_at_beijing="2026-10-20",version=PLUGIN_INFO["version"]+".rc7")
