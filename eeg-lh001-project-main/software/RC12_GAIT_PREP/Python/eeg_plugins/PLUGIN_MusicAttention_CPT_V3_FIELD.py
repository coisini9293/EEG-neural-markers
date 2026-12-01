# -*- coding: utf-8 -*-
"""
PLUGIN_MusicAttention_CPT_V3_FIELD.py
--------------------------------
音乐干预对持续注意力影响：CPT-X 前后测实验 (V19 平台 API2)。

本插件只定义视觉刺激、音乐和按键行为；EEG由V19主平台统一通过
平台当前已连接的数据流采集；插件不修改实际采样率、设备时序或连接。
绝不打开COM端口或第二条EEG TCP连接。

默认short：75秒前测 + 120秒音乐 + 75秒后测（另有基线、练习和评分）。
可选standard：120秒前测 + 180秒音乐 + 120秒后测；长版formal单独供正式研究使用。
同一受试者A/B应保持一致的刺激时长、音量和电极条件；单次测试
不支持声称“目标音乐优于对照音乐”。

重要：ERP/P3b属于探索指标。V19上屏刺激事件是主机UI分发时刻，
并不是光学测量的物理亮屏时刻。正式ERP精确时序需光电二极管校准。
"""
from __future__ import annotations

import bisect
import csv
import hashlib
import json
import math
import random
import time
import traceback
import wave
import struct
from datetime import datetime
from pathlib import Path

PLUGIN_API = 2
PLUGIN_INFO = {
    'id': 'music_attention_cpt_v3',
    'name': '音乐干预｜CPT持续注意力（短版默认）',
    'version': '3.4-research-wide',
    'description': '自动选曲与自动播放；A/B交叉前后测；按键RT、d-prime及刺激事件。',
    'layout': '广域脑电',  # 依照现场固定16路物理接线；不得由插件改变电极布局。
    'required_channels': ['Fz', 'Cz', 'O1', 'O2'],
    'duration_s': 381,
    'author': 'EEG Platform / Music Attention CPT',
}

# Visible release metadata (Beijing time, not file modification time).
PLUGIN_INFO['version'] = '3.5.0'
PLUGIN_INFO['released_at_beijing'] = '2026-10-17 19:54'
PLUGIN_INFO['release_id'] = 'R20261017-1954'
PLUGIN_INFO['display_short'] = '音乐CPT'
PLUGIN_INFO['release_notes'] = 'V19.1统一布局、任务随机计划、反馈归档与质控；本次添加源码版本追溯标签。'

CPT_INTERVAL_S = 1.60  # onset-to-onset
CPT_RESPONSE_MAX_MS = 1200.0
CPT_RESPONSE_MIN_MS = 150.0

CONFIG_FILE = Path(__file__).with_name('music_cpt_settings.json')
DEFAULT_CONFIG = {
    'protocol': 'short',         # short=轻负担、与既有75秒CPT记录保持口径；standard=中等时长；formal=研究计划长版；mini/short=测试备用
    'session_number': 1,         # 1或2，两次使用相同participant_id
    'participant_id': '',        # 必须留空以跟随V19当前受试者；非空且与主平台冲突时拒绝启动
    'audio_mode': 'file',        # V2统一自动播放，不再允许人工播放
    'target_audio': '',         # 自动播放时填目标音频的绝对路径
    'control_audio': '',        # 自动播放时填对照音频的绝对路径
    'audio_volume': 0.65,      # 播放器统一相对音量，不能代替LUFS/声压匹配
    'audio_loop_to_fill': False, # 正式实验默认不循环短曲目
    'choose_audio_when_missing': True, # 正式实验首次运行弹出文件选择器
    'ask_session_on_real_run': True,  # 真实模式启动时询问第几次Session
    'target_ratio': 0.20,
    'rng_seed': 0,               # 0=每次生成新随机刺激序列
    'condition_order_override': '',  # 留空根据P001等编号做AB/BA平衡；可写AB或BA
}

RUN = {}
RESPONSE_LOG = []
BOUND_WINDOWS = set()
_AUDIO = None
_AUDIO_STARTED = False
_AUDIO_ERROR = ''
_LAST_KEY_NS = 0


def _load_config():
    if not CONFIG_FILE.exists():
        CONFIG_FILE.write_text(json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2), encoding='utf-8')
    try:
        d = json.loads(CONFIG_FILE.read_text(encoding='utf-8-sig'))
    except Exception as e:
        raise RuntimeError('music_cpt_settings.json读取失败：'+str(e))
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(d)
    return cfg


def _save_config(cfg):
    CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8')


def _participant_id():
    """从V19主平台读取正在使用的受试者编号；不再默认为P001。"""
    try:
        import tkinter as tk
        root = tk._default_root
        if root is not None and hasattr(root, 'subject_id'):
            value = str(root.subject_id.get()).strip().upper()
            if value:
                return value
    except Exception:
        pass
    return None


def _balanced_order(participant):
    # 固定且可复现的AB/BA分配，实际正式研究应预先保存整套随机表。
    digits = ''.join(ch for ch in participant if ch.isdigit())
    if digits:
        return 'AB' if int(digits) % 2 else 'BA'
    parity = int(hashlib.sha256(participant.encode('utf-8')).hexdigest()[:4],16)%2
    return 'AB' if parity else 'BA'


def _generate_test_audio(path):
    """仅供软件验收：一个8秒合成测试旋律，不是经验证的音乐干预材料。"""
    path=Path(path)
    if path.is_file():
        return path
    fs=22050; seconds=8
    notes=[261.63,329.63,392.00,523.25,440.00,392.00,329.63,261.63]
    with wave.open(str(path),'wb') as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(fs)
        samples=bytearray()
        for i in range(fs*seconds):
            n=min(len(notes)-1,int(i/fs))
            f=notes[n]; local=(i%fs)/fs
            env=min(1.0, local/0.035, (1.0-local)/0.060)
            env=max(0.0,env)
            x=(math.sin(2*math.pi*f*(i/fs))+0.17*math.sin(4*math.pi*f*(i/fs)))
            samples.extend(struct.pack('<h',int(max(-1,min(1,0.18*env*x))*32767)))
        wf.writeframes(bytes(samples))
    return path


def _audio_duration_seconds(path):
    from eeg_audio import wav_seconds,prepare_audio
    try:return wav_seconds(path)
    except Exception:
        try:return prepare_audio(path,allow_test='TEST_ONLY' in str(path).upper())[1]
        except Exception:return None

def _resolve_audio_file(cfg,condition,fast_mode,nominal_duration):
    from eeg_audio import prepare_audio,resolve_audio_path,portable_audio_path,wav_seconds
    key='target_audio' if condition=='A' else 'control_audio'
    if fast_mode:
        p=_generate_test_audio(Path(__file__).resolve().parent/'AUDIO_TEST_ONLY.wav')
        return str(p),wav_seconds(p)
    raw=str(cfg.get(key,'') or '').strip()
    candidate=resolve_audio_path(raw,CONFIG_FILE.parent) if raw else None
    from tkinter import filedialog,messagebox
    reason='请先选择实验音乐'
    while True:
        if candidate is not None:
            try:
                # Prepared PCM needs no re-encoding. Metadata parser failure never invents a duration.
                if candidate.suffix.lower()=='.wav' and candidate.parent.name=='prepared':
                    path,duration=candidate,wav_seconds(candidate)
                else:path,duration=prepare_audio(candidate)
                if duration+.2<nominal_duration and not cfg.get('audio_loop_to_fill',False):
                    raise ValueError(f'音乐实际{duration:.1f}秒，本实验需要{nominal_duration:.0f}秒，请选择足够长的音乐。')
                cfg[key]=portable_audio_path(path,CONFIG_FILE.parent);_save_config(cfg)
                return str(path),duration
            except Exception as exc:reason=str(exc)
        choice=filedialog.askopenfilename(title=f'音乐{condition}需要{nominal_duration:.0f}秒。'+reason[:90],filetypes=[('音频','*.mp3 *.wav *.ogg *.flac *.m4a'),('全部文件','*.*')])
        if not choice:raise RuntimeError('已取消选曲，尚未开始采集；可点击音频准备后再开始。')
        candidate=Path(choice)


def _make_cpt_list(duration_s, ratio, seed):
    """每1.6s一次，X目标约20%，控制相邻X不连续；两份独立随机列表。"""
    rng = random.Random(seed)
    n = int(round(duration_s / CPT_INTERVAL_S))
    target_n = int(round(n*ratio))
    target_n = min(target_n, (n+1)//2)
    placement = [0]*n
    positions = list(range(n))
    rng.shuffle(positions)
    for i in positions:
        if sum(placement)>=target_n:
            break
        if placement[i] or (i and placement[i-1]) or (i+1<n and placement[i+1]):
            continue
        placement[i]=1
    if sum(placement)<target_n:
        raise RuntimeError('无法按当前任务设置生成足够目标刺激')
    alphabet = 'ABCDEFGHJKLMNPRSTUVZ'
    timeline=[]
    for k in range(n):
        ch = 'X' if placement[k] else rng.choice(alphabet)
        timeline.append({
            'offset_s': round(k*CPT_INTERVAL_S,4),
            'event': 'cpt_letter_onset',
            'display_text': ch,
            'payload': {'stim_index':k+1, 'letter':ch, 'is_target':int(ch=='X'),
                        'scheduled_offset_s':round(k*CPT_INTERVAL_S,4), 'nominal_on_s':0.35,
                        'response_window_s':[0.150,1.200]},
        })
    return timeline


def _phase(code,name,sec,center,guide='',analyze=False,model_label='exclude',timeline=None,cycle=0):
    p = dict(code=code,name=name,duration_s=float(sec),instruction=guide,
             center_text=center,eyes='open',analyze=bool(analyze),
             model_label=model_label,cycle=cycle)
    if timeline is not None:
        p['timeline']=timeline
        p['clear_stimulus_after_s']=0.350
        p['visual_mode']='cpt_letter'
    return p


def build_protocol(fast_mode=False):
    cfg=_load_config()
    import tkinter as tk
    from tkinter import simpledialog, messagebox
    current_subject = _participant_id()
    configured_subject = str(cfg.get('participant_id') or '').strip().upper()
    if not current_subject:
        # 无主平台受试者身份时拒绝正式实验，避免静默将陌生人记成P001。
        if fast_mode and configured_subject:
            current_subject = configured_subject
        else:
            raise RuntimeError('未能读取V19主平台当前受试者编号；请在受试者页选择/保存编号后重试。')
    if configured_subject and configured_subject != current_subject:
        raise RuntimeError('音乐插件设置中的participant_id=' + configured_subject
                           + '与V19当前受试者' + current_subject
                           + '不一致。请将eeg_plugins/music_cpt_settings.json中的participant_id设为空字符串。')
    subject = current_subject
    if fast_mode:
        # 仅调试程序，不构成有效研究样本。约25秒，不弹出问询。
        pre=8; music=4; post=8; base=2; practice=3
        session_no=int(cfg.get('session_number',1))
        protocol_name='SIM_FAST'
    else:
        if cfg.get('ask_session_on_real_run',True):
            no=simpledialog.askinteger('CPT实验Session',
                 f'受试者：{subject}\n本次是第几次音乐干预测试？\n1=第一次；2=第二次。',
                 initialvalue=int(cfg.get('session_number',1)),minvalue=1,maxvalue=2)
            if no is None:
                raise RuntimeError('研究人员取消了Session设置')
            cfg['session_number']=int(no)
            _save_config(cfg)
        session_no=int(cfg.get('session_number',1))
        protocol_name=str(cfg.get('protocol','pilot')).lower().strip()
        if protocol_name=='formal':
            pre=480; music=600; post=480; base=120;practice=12
        elif protocol_name=='standard':
            pre=120; music=180; post=120; base=30;practice=16
        elif protocol_name in ('short','pilot'):
            pre=75; music=120; post=75; base=15;practice=8
        elif protocol_name=='mini':
            pre=60; music=90; post=60; base=12;practice=7
        else:
            raise ValueError('protocol只能是standard、short、mini、formal')
    order=str(cfg.get('condition_order_override') or '').upper() or _balanced_order(subject)
    if order not in ('AB','BA'):
        raise ValueError('condition_order_override仅允许AB或BA')
    condition=(order[session_no-1] if 1<=session_no<=2 else 'A')
    condition_name='目标音乐' if condition=='A' else '对照音乐'
    # V2 始终使用自动播放。兼容旧的manual配置并自动迁移，避免误进入人工模式。
    if str(cfg.get('audio_mode','file')).lower()!='file':
        cfg['audio_mode']='file'
        _save_config(cfg)
    audio_file,audio_duration=_resolve_audio_file(cfg,condition,fast_mode,music)
    # 防止向受试者泄露音乐条件标签，减少期望效应；仅研究人员管理端知晓A/B。
    if not fast_mode and cfg.get("show_assignment_dialog",False):
        messagebox.showinfo('研究人员条件分配',
            f'受试者 {subject}，Session {session_no}：{condition_name}（{condition}）。\n'
            '本条件音乐将自动播放；请确认扬声器、统一音量和受试者刺激屏幕。')

    seed=int(cfg.get('rng_seed') or 0) or random.SystemRandom().randrange(1,2**30)
    pre_list=_make_cpt_list(pre,float(cfg.get('target_ratio',0.2)),seed+101)
    post_list=_make_cpt_list(post,float(cfg.get('target_ratio',0.2)),seed+202)
    RUN.clear(); RESPONSE_LOG.clear(); BOUND_WINDOWS.clear()
    RUN.update(participant=subject,session_number=session_no,condition=condition,
               condition_name=condition_name,order=order,protocol=protocol_name,
               fast_mode=bool(fast_mode),audio_mode='file',
               audio_file=audio_file,audio_duration_s=audio_duration,
               audio_volume=float(cfg.get('audio_volume',0.65)),
               audio_loop_to_fill=bool(cfg.get('audio_loop_to_fill',False)),
               audio_file_sha256=hashlib.sha256(Path(audio_file).read_bytes()).hexdigest(),
               seed=seed,nominal_music_s=music,
               pre_s=pre,post_s=post,reference_channels=['Fz','Cz','O1','O2'],
               tasks={'CPT_PRE':pre_list,'CPT_POST':post_list},
               warning='Short pilot does not directly test the 10-minute intervention from the research plan.',
               audio_events=[],rating_events=[])

    proto=[
        _phase('TRANS_INTRO','研究说明｜音乐干预',6 if fast_mode else 9,
          '音乐与持续注意',f'受试者 {subject}，第{session_no}次测试。'
          '实验包括干预前字母检测、音乐播放、干预后字母检测。'
          '看到 X 时尽快按空格，其余字母不要按。请保持坐姿，减少头动。'),
        _phase('TRANS_PRACTICE','练习说明',2 if fast_mode else 4,
          '练习即将开始','每次显示一个英文字母；只在出现X时按空格，其他字母不按。'
          '字母出现350ms，之后短暂空屏。',False),
        _phase('PRACTICE','字母检测练习',practice,'',
           '仅练习，不计入正式效果。',False,'practice',
           timeline=_make_cpt_list(practice,.25,seed+303)),
        _phase('TRANS_REST','静息准备',2 if fast_mode else 3,
          '睁眼基线','自然睁眼，注视中央十字，避免说话、移动头部。'),
        _phase('REST_BASELINE','睁眼静息',base,'+',
          '保持自然放松，固定注视。',True,'rest'),
        _phase('TRANS_PRE','前测准备',2 if fast_mode else 4,
          '干预前测试','只对 X 按空格，越快且越准确越好；不要按其他字母。'),
        _phase('CPT_PRE','干预前持续注意',pre,'',
          '看到X按空格，其余不按。',True,'cpt_pre',pre_list,cycle=1),
        _phase('TRANS_MUSIC_PREP','准备音乐播放',2 if fast_mode else 5,
          '准备聆听','即将开始音乐暴露。请坐稳，放松倾听；暂停视觉任务。'
          '到达音乐阶段后程序自动播放，并在阶段结束时停止。'),
        _phase('TRANS_MUSIC','音乐聆听',music,'♪',
          '音乐播放中。不要进行字母检测。',False,'music_exposure'),
        _phase('TRANS_RATE_PLEASANT','音乐体验：愉悦度',0.35 if fast_mode else 18,
          '1–7','用数字键1–7评分：刚才音乐令你感到愉悦的程度，1=低，7=高。',False,'exclude'),
        _phase('TRANS_RATE_FAMILIAR','音乐体验：熟悉度',0.35 if fast_mode else 18,
          '1–7','用数字键1–7评分：对刚才音乐的熟悉程度，1=低，7=高。',False,'exclude'),
        _phase('TRANS_RATE_AROUSAL','音乐体验：唤醒程度',0.35 if fast_mode else 18,
          '1–7','用数字键1–7评分：刚才音乐让你清醒/兴奋的程度，1=低，7=高。',False,'exclude'),
        _phase('TRANS_POST','后测准备',2 if fast_mode else 4,
          '音乐后测试','音乐停止后立即进行同类任务。仍然只在X出现时按空格。'),
        _phase('CPT_POST','干预后持续注意',post,'',
          '看到X按空格，其余不按。',True,'cpt_post',post_list,cycle=2),
        _phase('TRANS_FINISH','实验结束',2 if fast_mode else 5,'完成',
          '本次EEG与按键记录已保存。音乐愉悦度、熟悉度、唤醒评分已在刺激屏幕由受试者填写；缺项请在主平台核对。'),
    ]
    PLUGIN_INFO['duration_s']=sum(float(p['duration_s']) for p in proto)
    return proto


def _key_handler(ctx,event):
    global _LAST_KEY_NS
    if getattr(event,'keysym','').lower()!='space':
        return None
    app=ctx.app
    if not getattr(app,'plugin_running',False):
        return 'break'
    phase=dict(getattr(app,'plugin_state',{}) or {})
    code=phase.get('code','')
    if code not in ('PRACTICE','CPT_PRE','CPT_POST'):
        return 'break'
    now=time.perf_counter_ns()
    # 防止Windows控件键事件重复回调；不禁止真正的双击，稍后单独标记。
    if now-_LAST_KEY_NS<40_000_000:
        return 'break'
    _LAST_KEY_NS=now
    rec=getattr(app,'plugin_receiver',None)
    frames=(rec.recording_status().get('frames',0) if rec is not None else 0)
    entry={'phase':code,'response_mono_ns':int(now),'eeg_recorded_frame':int(frames),
           'response_wall':datetime.now().isoformat(timespec='milliseconds')}
    RESPONSE_LOG.append(entry)
    ctx.add_marker('cpt_space_response',code,entry)
    return 'break'


def _bind_keys(ctx):
    app=ctx.app
    win=getattr(app,'participant_window',None)
    if win is None or not win.exists():
        raise RuntimeError('本实验要求开启独立受试者刺激窗口并保持可见，才能准确记录空格反应。')
    if not bool(app.plugin_present_enabled.get()):
        raise RuntimeError('请勾选使用独立受试者刺激窗口。')
    wid=str(win.win)
    # 用覆盖式绑定，防止同一PC重复执行多次实验后累积多个旧响应回调。
    win.win.bind('<KeyPress>',lambda ev:None)
    win.win.bind('<KeyPress-space>',lambda ev:_key_handler(ctx,ev))
    BOUND_WINDOWS.add(wid)
    win.win.lift()
    win.win.focus_force()


def _rating_key(ctx,event):
    phase=(getattr(ctx.app,'plugin_state',{}) or {}).get('code','')
    if not phase.startswith('TRANS_RATE_'):
        return None
    val=str(getattr(event,'char',''))
    if val not in '1234567' or len(val)!=1:
        return None
    if any(x.get('phase')==phase for x in RUN['rating_events']):
        return 'break'
    record={'phase':phase,'rating':int(val),'response_mono_ns':time.perf_counter_ns()}
    RUN['rating_events'].append(record)
    ctx.add_marker('music_subject_rating',phase,record)
    # A valid rating can advance early, avoiding a forced 18-second wait.
    # Phase boundaries and actual frame positions still come from the host.
    try:
        ctx.app.plugin_phase_end_ns=min(ctx.app.plugin_phase_end_ns,time.perf_counter_ns()+800_000_000)
    except Exception:
        pass
    return 'break'


def _bind_rating_keys(ctx):
    win=getattr(ctx.app,'participant_window',None)
    if win is not None and win.exists():
        win.win.bind('<KeyPress>',lambda ev:_rating_key(ctx,ev))
        win.win.lift();win.win.focus_force()


def _audio_start(ctx):
    """无论EEG是模拟还是真实模式，都实际播放音频。"""
    global _AUDIO,_AUDIO_STARTED,_AUDIO_ERROR
    name=RUN['condition_name'];path=RUN['audio_file']
    detail={'condition':RUN['condition'],'condition_name':name,'mode':'AUTO_FILE',
            'path':path,'sha256':RUN['audio_file_sha256'],
            'audio_duration_s':RUN.get('audio_duration_s'),
            'nominal_duration_s':RUN['nominal_music_s'],
            'volume_0_1':RUN['audio_volume'],
            'loop_to_fill':RUN['audio_loop_to_fill'],
            'eeg_source':'SIMULATED' if ctx.is_simulation else 'REAL',
            'start_mono_ns':time.perf_counter_ns()}
    _AUDIO_STARTED=False
    try:
        import pygame
        if not pygame.mixer.get_init():
            pygame.mixer.init()
        pygame.mixer.music.load(path)
        pygame.mixer.music.set_volume(max(0.0,min(1.0,RUN['audio_volume'])))
        pygame.mixer.music.play(loops=-1 if RUN['audio_loop_to_fill'] else 0)
        _AUDIO=pygame
        _AUDIO_STARTED=bool(pygame.mixer.music.get_busy())
        if not _AUDIO_STARTED:
            raise RuntimeError('音乐播放器没有进入busy播放状态，请检查声卡及音频文件')
        detail['status']='AUTOPLAY_STARTED'
    except ImportError:
        exc=RuntimeError('缺少pygame，请用PyCharm当前解释器执行：python -m pip install pygame')
        _AUDIO_ERROR=str(exc)
        detail.update(status='AUDIO_PLAY_FAILED',error=str(exc))
        RUN['audio_events'].append(detail)
        ctx.add_marker('music_audio_error',str(exc),detail)
        raise exc
    except Exception as exc:
        _AUDIO_ERROR=str(exc)
        detail.update(status='AUDIO_PLAY_FAILED',error=str(exc))
        RUN['audio_events'].append(detail)
        ctx.add_marker('music_audio_error',str(exc),detail)
        raise RuntimeError('自动播放音乐失败：'+str(exc))
    RUN['audio_events'].append(detail)
    ctx.add_marker('music_audio_start',name,detail)


def _audio_stop(ctx):
    global _AUDIO_STARTED
    busy_before=False
    if _AUDIO_STARTED and _AUDIO:
        try:
            busy_before=bool(_AUDIO.mixer.music.get_busy())
            _AUDIO.mixer.music.stop()
        except Exception:
            pass
    _AUDIO_STARTED=False
    detail={'condition':RUN.get('condition'),'mode':'AUTO_FILE',
            'stop_mono_ns':time.perf_counter_ns(),
            'was_busy_before_stop':busy_before,
            'note':'软件自动结束播放；不代表已测量扬声器真实出声延迟'}
    RUN['audio_events'].append(detail)
    ctx.add_marker('music_audio_stop','',detail)


def on_phase_start(ctx,phase):
    code=phase['code']
    ctx.add_marker('music_cpt_phase_start',code,{
        'participant':RUN['participant'],'session_number':RUN['session_number'],
        'condition':RUN['condition'],'protocol':RUN['protocol'],
        'simulated':ctx.is_simulation,
    })
    if code in ('PRACTICE','CPT_PRE','CPT_POST'):
        _bind_keys(ctx)
    if code=='TRANS_MUSIC':
        _audio_start(ctx)
    if code.startswith('TRANS_RATE_'):
        _bind_rating_keys(ctx)



def on_phase_end(ctx,phase):
    if phase.get('code')=='TRANS_MUSIC':
        _audio_stop(ctx)


def _dprime(hits,targets,false_alarms,nontargets):
    # Hautus loglinear correction: (H+.5)/(targets+1), (FA+.5)/(nontargets+1)
    from scipy.stats import norm
    hr=(hits+.5)/(targets+1.0)
    far=(false_alarms+.5)/(nontargets+1.0)
    return float(norm.ppf(hr)-norm.ppf(far)),float(hr),float(far)


def _match_stimuli(ctx,code):
    """以V18 presentation_events的主机上屏分发时间和空格键mono时间配对。"""
    app=ctx.app
    displays=[x for x in getattr(app,'presentation_log',[])
              if x.get('phase_code')==code and len(str(x.get('stimulus','')))==1
              and str(x.get('stimulus','')).isalpha()]
    expected=RUN['tasks'].get(code, [])
    # 每次刺激在下一次刺激前会清屏；重复字母也会重新触发上屏记录。
    rows=[]
    for i,item in enumerate(expected):
        disp=next((d for d in displays if d.get('stim_index')==i+1),{})
        if disp.get('stimulus')!=item['payload']['letter']:disp={}
        rows.append(dict(
           phase=code,stim_index=i+1,scheduled_offset_s=item['offset_s'],
           letter=item['payload']['letter'],is_target=item['payload']['is_target'],
           display_letter=str(disp.get('stimulus','')),
           display_mono_ns=int(disp.get('dispatch_mono_ns') or 0),
           display_frame=int(disp.get('frame') or 0),
           pressed=0,rt_ms='',reaction_class='NO_RESPONSE',
           response_mono_ns='',response_frame=''
        ))
    presented=sorted([r for r in rows if r['display_mono_ns']],key=lambda r:r['display_mono_ns'])
    ons=[r['display_mono_ns'] for r in presented]
    presses=sorted([r for r in RESPONSE_LOG if r['phase']==code],key=lambda x:x['response_mono_ns'])
    unmatched=[]
    for r in presses:
        t=int(r['response_mono_ns'])
        idx=bisect.bisect_right(ons,t)-1
        if idx<0 or not ons[idx]:
            unmatched.append({'phase':code,'reason':'NO_ONSET','time_ns':t});continue
        rr=presented[idx]
        rt=(t-rr['display_mono_ns'])/1e6
        if rt>CPT_RESPONSE_MAX_MS:
            unmatched.append({'phase':code,'reason':'LATE_GT1200MS','time_ns':t,'rt_ms':round(rt,2)})
            continue
        if rr['pressed']:
            unmatched.append({'phase':code,'reason':'DUPLICATE','time_ns':t,'rt_ms':round(rt,2)})
            continue
        rr['pressed']=1
        rr['rt_ms']=round(rt,3)
        rr['response_mono_ns']=t
        rr['response_frame']=r['eeg_recorded_frame']
        rr['reaction_class']='EARLY_LT150MS' if rt<CPT_RESPONSE_MIN_MS else ('HIT' if rr['is_target'] else 'FALSE_ALARM')
    return rows,unmatched


def _behavior_metrics(rows):
    targets=[r for r in rows if r['is_target']==1]
    nontargets=[r for r in rows if r['is_target']==0]
    h=[r for r in targets if r['reaction_class']=='HIT']
    fa=[r for r in nontargets if r['reaction_class']=='FALSE_ALARM']
    rts=[float(r['rt_ms']) for r in h]
    dp,hit_rate,fa_rate=_dprime(len(h),len(targets),len(fa),len(nontargets))
    valid=bool(rows) and all(r['display_mono_ns']>0 for r in rows)
    return dict(valid_visual_onsets=valid,total_stimuli=len(rows),targets=len(targets),nontargets=len(nontargets),
         hits=len(h),misses=len(targets)-len(h),false_alarms=len(fa),
         early_responses=sum(r['reaction_class']=='EARLY_LT150MS' for r in rows),
         hit_rate=hit_rate if valid else None,false_alarm_rate=fa_rate if valid else None,dprime=dp if valid else None,
         rt_mean_ms=float(sum(rts)/len(rts)) if rts else None,
         rt_cv=float((__import__('numpy').std(rts,ddof=1)/__import__('numpy').mean(rts))) if len(rts)>1 else None,
         valid_hit_rts=len(rts))


def analyze(ctx,data,events,fs,channel_names):
    # 防止受试者提前中止时留有后台音乐在播放。
    if _AUDIO_STARTED:
        _audio_stop(ctx)
    session=Path(ctx.session_dir)
    all_rows=[];unknown=[];block_metrics={}
    for code in ('CPT_PRE','CPT_POST'):
        rows,extra=_match_stimuli(ctx,code)
        all_rows.extend(rows);unknown.extend(extra)
        block_metrics[code]=_behavior_metrics(rows)

    if all_rows:
        with (session/'music_cpt_stimulus_responses.csv').open('w',newline='',encoding='utf-8-sig') as f:
            wr=csv.DictWriter(f,fieldnames=list(all_rows[0].keys()))
            wr.writeheader();wr.writerows(all_rows)
    (session/'music_cpt_unmatched_keys.json').write_text(
        json.dumps(unknown,ensure_ascii=False,indent=2),encoding='utf-8')
    (session/'music_cpt_run_info.json').write_text(
        json.dumps({k:v for k,v in RUN.items() if k not in ('tasks',)},ensure_ascii=False,indent=2,default=str),
        encoding='utf-8')

    pre=block_metrics['CPT_PRE'];post=block_metrics['CPT_POST']
    # Perfect/near-perfect CPT scores cannot resolve an improvement. The
    # pre/post difference must not be sold as a demonstrated music effect.
    behavior_valid=pre['valid_visual_onsets'] and post['valid_visual_onsets']
    ceiling=behavior_valid and all(
        block['targets']>0 and block['misses']==0 and block['false_alarms']==0
        for block in (pre,post)
    )
    d_delta=post['dprime']-pre['dprime'] if behavior_valid else None
    rtpre=pre['rt_cv'];rtpost=post['rt_cv']
    metrics={'behavior_valid':behavior_valid,'PRE':pre,'POST':post,'within_session_delta_dprime':d_delta,
             'behavior_ceiling_effect':ceiling,
             'ceiling_warning':'BOTH_PRE_POST_PERFECT_CPT_NOT_SENSITIVE_TO_IMPROVEMENT' if ceiling else None,
             'within_session_delta_rt_cv':(rtpost-rtpre) if (rtpre is not None and rtpost is not None) else None,
             'valid_visual_onsets':sum(r['display_mono_ns']>0 for r in all_rows),
             'expected_visual_onsets':len(all_rows),'unmatched_response_count':len(unknown),
             'analysis_warning':'single music condition only; target-versus-control requires paired 2-session comparison',
             'erp_warning':'P3b/alpha not automatically proven; requires artifact rejection, per-stimulus epochs and real display-time calibration',
             'note':'Wide 16-channel montage: Fz, Cz, O1 and O2 are available; Pz was not recorded. Do not infer Pz/P3b.'}
    # 音乐刚结束后，受试者在刺激窗用数字键1–7填写三种主观评分。
    with (session/'music_cpt_audio_playback.json').open('w',encoding='utf-8') as f:
        json.dump(RUN.get('audio_events',[]),f,ensure_ascii=False,indent=2)
    ratings={r['phase']:r['rating'] for r in RUN.get('rating_events',[])}
    rating_file=session/'music_cpt_audio_ratings.csv'
    with rating_file.open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f)
        wr.writerow(['participant','session_number','condition','pleasantness_1_7',
                     'familiarity_1_7','arousal_1_7','audio_file','notes'])
        missing=[n for n in ('TRANS_RATE_PLEASANT','TRANS_RATE_FAMILIAR','TRANS_RATE_AROUSAL') if n not in ratings]
        wr.writerow([RUN['participant'],RUN['session_number'],RUN['condition'],
                     ratings.get('TRANS_RATE_PLEASANT',''),ratings.get('TRANS_RATE_FAMILIAR',''),
                     ratings.get('TRANS_RATE_AROUSAL',''),RUN['audio_file'],
                     '评分缺失: '+','.join(missing) if missing else '全部已提交'])
    (session/'music_cpt_behavior_summary.json').write_text(
        json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    fields=['phase','valid_visual_onsets','total_stimuli','targets','nontargets','hits','misses','false_alarms',
            'early_responses','hit_rate','false_alarm_rate','dprime','rt_mean_ms','rt_cv','valid_hit_rts']
    with (session/'music_cpt_behavior_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader()
        for code,label in [('CPT_PRE','PRE'),('CPT_POST','POST')]:
            wr.writerow({'phase':label,**block_metrics[code]})
    summary=(f"CPT 前测d′={pre['dprime']:.2f}，后测d′={post['dprime']:.2f}，变化={d_delta:+.2f}。"
             '单一条件不可判断音乐优劣。' if behavior_valid else
             '刺激上屏记录缺失或不一致：不计算有效CPT正确率/d′，请检查呈现日志。')
    return {'summary_cn':summary,
            'cpt_metrics':metrics,'session_condition':RUN['condition'],
            'session_number':RUN['session_number']}


# Existing in-task 1-7 key ratings are preserved; this operator form confirms
# them and permits entry of missed responses without a separate Python tool.
def feedback_spec():
    ratings = {r['phase']:r['rating'] for r in RUN.get('rating_events',[])}
    return {
      'title':'音乐CPT｜评分核对与补全',
      'intro':'前测、音乐、后测数据已保存。请核对本条件的主观评分；漏按的项目现在可补录，绝不自动填造。',
      'fields':[
        {'id':'pleasantness','label':'音乐愉悦度（1－7）','kind':'scale','required':True,
         'default':ratings.get('TRANS_RATE_PLEASANT')},
        {'id':'familiarity','label':'音乐熟悉度（1－7）','kind':'scale','required':True,
         'default':ratings.get('TRANS_RATE_FAMILIAR')},
        {'id':'arousal','label':'音乐唤醒/激动程度（1－7）','kind':'scale','required':True,
         'default':ratings.get('TRANS_RATE_AROUSAL')},
        {'id':'notes','label':'本次音乐播放/噪声等备注','kind':'text'},
      ]
    }

def feedback_postprocess(values):
    return {'music_condition':RUN.get('condition'),
            'session_number':RUN.get('session_number'),
            'rating_entry':'participant_during_task_confirmed_or_operator_posttask',
            'in_task_rating_events':RUN.get('rating_events',[])}


def cleanup(ctx):
    """Always release callbacks/audio, including abort and normal final phase."""
    _audio_stop(ctx)
    win=getattr(ctx.app,'participant_window',None)
    if win is not None and win.exists():
        for key in ('<KeyPress>','<KeyPress-space>'):
            win.win.unbind(key)
    BOUND_WINDOWS.clear()

# V20 release metadata: original plugin protocol retained, host compatibility updated.
PLUGIN_INFO.update(release_id="R20261019-V20-RC4", released_at_beijing="2026-10-19", version=PLUGIN_INFO["version"]+".v20")

# 2026-10-20: actual-collection audio selection repair; task protocol unchanged.
PLUGIN_INFO.update(version="3.5.1.v20", released_at_beijing="2026-10-20",
                   release_id="R20261020-MUSIC-AUDIOFIX",
                   release_notes="实际采集遇到遗留测试音频、失效或过短音乐时重新选曲；有效音频校验后才保存。")

# RC7: host freezes the actual physical channel map for every session.
PLUGIN_INFO.update(supported_layouts=["广域脑电","运动意图"],release_id="R20261020-V20-RC7",released_at_beijing="2026-10-20",version=PLUGIN_INFO["version"]+".rc7")
