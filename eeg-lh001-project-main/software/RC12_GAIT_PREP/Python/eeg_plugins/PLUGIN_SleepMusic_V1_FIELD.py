# -*- coding: utf-8 -*-
"""
PLUGIN_SleepMusic_V1_FIELD.py

入睡相关脑电与助眠音乐响应插件。
迁移自原 EEG_SLEEP.py 的590秒正式主流程。

正式流程：
- 睁眼基线30s
- 闭眼基线30s
- 伪迹模板30s
- 四轮：心算20s + 音乐90s
- 前三轮之间静音10s
- 实验后闭眼静息30s
原始研究正式设计590秒；本次现场候选版330秒（5分30秒）

条件：
A = 固定助眠音乐
B = 项目助眠音乐
顺序随机 ABBA / BAAB。

模拟快速模式不会播放真实音乐，只验证流程。
真实模式从主平台同目录 music/ 中寻找：
  Music_A_Vivaldi_Autumn_II_120s.wav
  Music_B_Vivaldi_Summer_III_120s.wav
"""

from __future__ import annotations
import csv
import json
import random
from pathlib import Path

PLUGIN_API = 2

PLUGIN_INFO = {
    "id": "sleep_music",
    "name": "音乐与闭眼静息响应｜短版可选",
    "version": "1.1-field",
    "description": "4个音乐区块，ABBA/BAAB；固定/音乐B短版比较。",
    "layout": "广域脑电",
    "duration_s": 330,
    "required_channels": ["Fp1","Fp2","Fz","Cz","O1","O2"],
    "author": "EEG Platform",
}

# Visible release metadata (Beijing time, not file modification time).
PLUGIN_INFO['version'] = '1.2.0'
PLUGIN_INFO['released_at_beijing'] = '2026-10-17 19:54'
PLUGIN_INFO['release_id'] = 'R20261017-1954'
PLUGIN_INFO['display_short'] = '睡眠音乐'
PLUGIN_INFO['release_notes'] = 'V19.1统一布局、任务随机计划、反馈归档与质控；本次添加源码版本追溯标签。'

_RUN_INFO = {}
_AUDIO = {"pygame": None, "playing": False, "path": ""}


def _artifact_timeline(duration_s):
    base = [
        (0.0,  "still",     "保持静止"),
        (5.0,  "blink",     "自然眨眼3次"),
        (15.0, "eye_move",  "眼睛左右移动3轮，头不要动"),
        (22.0, "jaw",       "咬牙2次，每次约2秒"),
        (28.0, "still_end", "恢复静止"),
    ]
    scale = duration_s / 30.0
    return [
        {
            "offset_s": round(t * scale, 3),
            "event": "artifact_segment_start",
            "display_text": text,
            "payload": {"artifact_label": label},
        }
        for t, label, text in base
    ]


def build_protocol(fast_mode=False):
    sequence = random.choice(["ABBA", "BAAB"])

    if fast_mode:
        eyes_open, eyes_closed, artifact = 2.0, 2.0, 5.0
        cognitive, music, washout, post_rest = 2.0, 3.0, 1.0, 2.0
    else:
        eyes_open, eyes_closed, artifact = 20.0, 20.0, 18.0
        cognitive, music, washout, post_rest = 12.0, 45.0, 8.0, 20.0

    protocol = [
        dict(
            code="EYES_OPEN_BASELINE", name="睁眼基线",
            duration_s=eyes_open, eyes="open",
            model_label="eyes_open_baseline",
            center_text="+", analyze=True,
            instruction="睁眼注视中央，保持安静和静止。"
        ),
        dict(
            code="EYES_CLOSED_BASELINE", name="闭眼基线",
            duration_s=eyes_closed, eyes="closed",
            model_label="eyes_closed_baseline",
            center_text="", analyze=True,
            instruction="轻轻闭眼，保持放松和静止。"
        ),
        dict(
            code="ARTIFACT_TEMPLATE", name="伪迹模板",
            duration_s=artifact, eyes="open",
            model_label="exclude",
            center_text="", analyze=False,
            timeline=_artifact_timeline(artifact),
            instruction="按照中央提示完成伪迹模板动作。"
        ),
    ]

    cmap = {
        "A": ("fixed", "fixed_music", "fixed"),
        "B": ("project", "project_music", "project"),
    }

    blocks = []

    for block_index, symbol in enumerate(sequence, start=1):
        condition, model_base, music_key = cmap[symbol]
        start_number = random.randrange(850, 1051)

        protocol.append(dict(
            code=f"COGNITIVE_{block_index}",
            name=f"第{block_index}轮：心算激活",
            duration_s=cognitive, eyes="open",
            model_label="high_arousal_proxy",
            condition=f"before_{condition}",
            block_index=block_index,
            task_value=str(start_number),
            center_text=str(start_number),
            analyze=True,
            instruction="从中央数字开始连续减7，只在心里计算，不说话。"
        ))

        delay = min(30.0, music / 3.0)

        protocol.append(dict(
            code=f"MUSIC_{block_index}_{symbol}",
            name=(
                f"第{block_index}轮：固定助眠音乐"
                if symbol == "A"
                else f"第{block_index}轮：项目助眠音乐"
            ),
            duration_s=music, eyes="closed",
            model_label=f"{model_base}_response",
            condition=condition,
            block_index=block_index,
            music_key=music_key,
            center_text="",
            analyze=True,
            timeline=[
                dict(
                    offset_s=round(delay,3),
                    event="analysis_window_start",
                    display_text="",
                    payload={
                        "condition": condition,
                        "block_index": block_index,
                    }
                )
            ],
            instruction="请闭眼、放松、保持身体不动。"
        ))

        blocks.append(dict(
            block_index=block_index,
            symbol=symbol,
            condition=condition,
            start_number=start_number,
        ))

        if block_index < 4:
            protocol.append(dict(
                code=f"WASHOUT_{block_index}",
                name="静音过渡",
                duration_s=washout, eyes="closed",
                model_label="exclude",
                condition="silence",
                block_index=block_index,
                center_text="",
                analyze=False,
                instruction="保持闭眼，不要移动。"
            ))

    protocol.append(dict(
        code="EYES_CLOSED_POST",
        name="实验后闭眼静息",
        duration_s=post_rest, eyes="closed",
        model_label="post_music_rest",
        center_text="",
        analyze=True,
        instruction="继续闭眼，保持放松和静止。"
    ))

    _RUN_INFO.clear()
    _RUN_INFO.update(dict(
        sequence=sequence,
        blocks=blocks,
        fast_mode=bool(fast_mode),
        formal_design_total_s=590.0,
        current_protocol_total_s=sum(float(p["duration_s"]) for p in protocol),
        condition_A="fixed_music",
        condition_B="project_music",
    ))

    return protocol


def _music_path(ctx, key):
    config=Path(__file__).with_name('sleep_music_files.json')
    if config.exists():
        saved=json.loads(config.read_text(encoding='utf-8')).get(key)
        if saved:
            from eeg_audio import resolve_audio_path
            return resolve_audio_path(saved,config.parent)
    music_dir = Path(ctx.base_dir) / "music"
    if key == "fixed":
        return music_dir / "Music_A_Vivaldi_Autumn_II_120s.wav"
    if key == "project":
        return music_dir / "Music_B_Vivaldi_Summer_III_120s.wav"
    return None


def on_phase_start(ctx, phase):
    ctx.add_marker(
        event="sleep_phase_start",
        note=phase["code"],
        payload=dict(
            condition=phase.get("condition",""),
            block_index=phase.get("block_index",0),
            music_key=phase.get("music_key",""),
            sequence=_RUN_INFO.get("sequence",""),
            simulated=ctx.is_simulation,
        )
    )

    key = phase.get("music_key")
    if not key:
        return

    if ctx.is_simulation:
        ctx.add_marker("music_simulated_start", note=key)
        return

    path = _music_path(ctx, key)
    if path is None or not path.is_file():
        raise RuntimeError(f"真实睡眠音乐实验缺少音乐文件：{path}")

    try:
        import pygame
        if pygame.mixer.get_init() is None:
            pygame.mixer.init(frequency=44100,size=-16,channels=2,buffer=1024)
        pygame.mixer.music.stop()
        pygame.mixer.music.load(str(path))
        pygame.mixer.music.set_volume(0.35)
        pygame.mixer.music.play(loops=-1,fade_ms=800)
        _AUDIO.update(pygame=pygame,playing=True,path=str(path))
        ctx.add_marker("music_start",note=path.name,payload={"volume":0.35})
    except Exception as exc:
        raise RuntimeError(f"音乐播放失败：{exc}")


def on_phase_end(ctx, phase):
    key = phase.get("music_key")
    if not key:
        return

    if ctx.is_simulation:
        ctx.add_marker("music_simulated_end",note=key)
        return

    if _AUDIO.get("playing"):
        try:
            pg = _AUDIO.get("pygame")
            if pg is not None:
                pg.mixer.music.fadeout(600)
        finally:
            ctx.add_marker("music_fadeout",note=Path(_AUDIO.get("path","")).name)
            _AUDIO.update(playing=False,path="")


def analyze(ctx, data, events, fs, channel_names):
    session_dir = Path(ctx.session_dir)
    rows = []

    for block in _RUN_INFO.get("blocks",[]):
        idx = block["block_index"]
        cog = next((e for e in events if e["code"]==f"COGNITIVE_{idx}"),None)
        mus = next((e for e in events if e["code"].startswith(f"MUSIC_{idx}_")),None)

        rows.append({
            **block,
            "cognitive_start_frame": cog["start_frame"] if cog else "",
            "cognitive_end_frame": cog["end_frame"] if cog else "",
            "music_start_frame": mus["start_frame"] if mus else "",
            "music_end_frame": mus["end_frame"] if mus else "",
        })

    with open(session_dir/"sleep_music_blocks.csv","w",newline="",encoding="utf-8-sig") as f:
        fields=list(rows[0].keys()) if rows else ["block_index","symbol","condition","start_number"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        if rows:w.writerows(rows)

    analysis_markers=[
        m for m in ctx.app.extra_markers
        if m.get("event")=="analysis_window_start"
    ]

    result=dict(
        plugin_id=PLUGIN_INFO["id"],
        data_source="SIMULATED" if ctx.is_simulation else "REAL_EEG",
        sequence=_RUN_INFO.get("sequence"),
        blocks=rows,
        analysis_window_markers=len(analysis_markers),
        frames=int(len(data)),
        formal_design_total_s=590.0,
        summary_cn=(
            f"睡眠音乐插件流程完成；顺序={_RUN_INFO.get('sequence')}，"
            f"4轮音乐块和3段静音washout均已完成，"
            f"分析窗口marker={len(analysis_markers)}个。"
            + (
                " 当前为模拟快速模式，不播放真实音乐，只验证软件流程。"
                if ctx.is_simulation
                else
                " 当前为真实EEG，请后续比较固定音乐与音乐B脑电响应。"
            )
        )
    )

    (session_dir/"sleep_music_plugin_summary.json").write_text(
        json.dumps(result,ensure_ascii=False,indent=2),
        encoding="utf-8"
    )

    return result


def feedback_spec():
    return {'title':'睡眠音乐｜主观反馈',
      'intro':'两种音乐已按实验协议播放；填写主观评价以便同一受试者做配对分析。',
      'fields':[
        {'id':'comfort_A','label':'A音乐舒适度（1－7）','kind':'scale','required':True},
        {'id':'comfort_B','label':'B音乐舒适度（1－7）','kind':'scale','required':True},
        {'id':'preferred','label':'主观更偏好哪一种','kind':'choice','choices':['A','B','差不多','不确定'],'required':True},
        {'id':'felt_sleepy','label':'结束后困倦程度（1－7）','kind':'scale'},
        {'id':'notes','label':'播放中断/环境变化或备注','kind':'text'},
      ]}


def cleanup(ctx):
    pg=_AUDIO.get('pygame')
    if pg is not None and pg.mixer.get_init():
        pg.mixer.music.stop()
    _AUDIO.update(playing=False,path='')

# V20 release metadata: original plugin protocol retained, host compatibility updated.
PLUGIN_INFO.update(release_id="R20261019-V20-RC4", released_at_beijing="2026-10-19", version=PLUGIN_INFO["version"]+".v20")

# RC7: host freezes the actual physical channel map for every session.
PLUGIN_INFO.update(supported_layouts=["广域脑电","运动意图"],release_id="R20261020-V20-RC7",released_at_beijing="2026-10-20",version=PLUGIN_INFO["version"]+".rc7")
PLUGIN_INFO["required_channels"]=["Fz","Cz","O1","O2"]
