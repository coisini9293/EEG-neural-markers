# -*- coding: utf-8 -*-
"""
PLUGIN_FocusRedBall_V4_FIELD.py | V19 PLUGIN_API=2

改造自 focus_experiment_v2(2).py：
  A. pursuit：红球平滑追踪，眼睛跟随目标
  B. ssvep：盯中央十字、外周红球标称10Hz闪烁（隐性注意）

本插件绝不连接COM32、USB或TCP：唯一EEG采集者是通用平台。
目标位置/亮灭由主平台V15渲染，并在target_trajectory.csv记录PC显示命令时间。
* 两种模式对应不同视觉/眼动机制，不建议合并当作一种“专注度标签”。
* 10Hz是标称闪烁，Tk+普通显示器不等于已验证10Hz刺激；ERP/SSVEP精密
  定时需检查真实刷新率并使用光电触发测量。
"""
from __future__ import annotations
import csv, json, random
from pathlib import Path
import numpy as np
from scipy.integrate import trapezoid
from scipy import signal

PLUGIN_API = 2
PLUGIN_INFO = {
    'id':'focus_redball_v4',
    'name':'视觉注意｜红球高低负荷（短版）',
    'version':'4.2-research-balanced',
    'layout':'广域脑电',
    'description':'默认平滑追踪，4轮高低负荷；SSVEP仅用于未校准的探索模式。',
    'required_channels':['Fp1','Fp2','Fz','Cz','O1','O2'],
    'duration_s':202,
    'author':'EEG Platform',
}

# Visible release metadata (Beijing time, not file modification time).
PLUGIN_INFO['version'] = '4.3.0'
PLUGIN_INFO['released_at_beijing'] = '2026-10-17 19:54'
PLUGIN_INFO['release_id'] = 'R20261017-1954'
PLUGIN_INFO['display_short'] = '红球视觉'
PLUGIN_INFO['release_notes'] = 'V19.1统一布局、任务随机计划、反馈归档与质控；本次添加源码版本追溯标签。'
MODE='pursuit'
RUN_INFO={}
SETTINGS=Path(__file__).with_name('redball_settings.json')
ORDER_SEED=None
BALANCE_SCHEME='MIRRORED'

def set_task_order(seed=None, scheme='MIRRORED'):
    global ORDER_SEED, BALANCE_SCHEME
    ORDER_SEED = seed
    BALANCE_SCHEME = str(scheme).upper()
    if BALANCE_SCHEME not in ('MIRRORED', 'FULL_RANDOM'):
        raise ValueError('scheme must be MIRRORED or FULL_RANDOM')

def _read_mode():
    global MODE
    if not SETTINGS.exists():
        SETTINGS.write_text(json.dumps({'mode':'pursuit'},ensure_ascii=False,indent=2),encoding='utf-8')
    cfg=json.loads(SETTINGS.read_text(encoding='utf-8-sig'))
    mode=str(cfg.get('mode','pursuit')).strip().lower()
    if mode not in ('pursuit','ssvep'):raise ValueError('红球 mode 只能设 pursuit 或 ssvep')
    MODE=mode


def set_mode(value):
    global MODE
    if value not in ('pursuit','ssvep'):
        raise ValueError('redball mode must be pursuit or ssvep')
    MODE=value

def build_protocol(fast_mode=False):
    _read_mode()
    seed = int(ORDER_SEED) if ORDER_SEED is not None else random.SystemRandom().randrange(1,2**30)
    rng = random.Random(seed)
    if fast_mode:
        initial,practice,task_dur,rest,num_blocks = 3.0,5.0,7.0,3.0,2
    else:
        initial,practice,task_dur,rest,num_blocks = 20.0,12.0,25.0,8.0,4
    if num_blocks == 4 and BALANCE_SCHEME == 'MIRRORED':
        # H L L H or L H H L: mean temporal position is the same for both loads.
        blocks = rng.choice([['HIGH','LOW','LOW','HIGH'],['LOW','HIGH','HIGH','LOW']])
    else:
        blocks = ['HIGH']*(num_blocks//2) + ['LOW']*(num_blocks//2)
        rng.shuffle(blocks)
    RUN_INFO.clear()
    RUN_INFO.update(mode=MODE,seed=seed,order_scheme=BALANCE_SCHEME,fast=bool(fast_mode),sequence=blocks,
                    nominal_flicker_hz=10.0 if MODE=='ssvep' else 0.0,
                    duration_s=task_dur,blocks=num_blocks,
                    attention_type='covert_peripheral' if MODE=='ssvep' else 'overt_smooth_pursuit',
                    clinical_interpretation='auxiliary visual attention only, NOT validated generic concentration score')

    def phase(code,name,duration,label='exclude',analyze=False,text='+',instruction='',ball=None,cycle=0):
        d=dict(code=code,name=name,duration_s=float(duration),eyes='open',
               model_label=label,analyze=analyze,center_text=text,cycle=cycle,
               instruction=instruction)
        if ball:
            d['visual_mode']='red_ball'
            d['ball_mode']=MODE
            d['ball_config']=ball
        return d

    mode_intro=('眼睛跟随红色目标移动；不要转头、不要说话。' if MODE=='pursuit'
                else '注视中央十字，尽量不移动眼球，用注意力关注外围闪烁红球。')
    proto=[
        phase('TRANS_INTRO','实验说明｜红球',3 if fast_mode else 9,
              text='红球专注实验',instruction=('本次实验包含基线、练习、高低负荷任务与组间休息。'+mode_intro+' 正式任务前均有明确提示；不必按键。')),
        phase('TRANS_BASELINE','基线准备',3 if fast_mode else 4,
              text='睁眼基线',instruction='请自然睁眼，看中央十字，保持安静；倒数结束后进入基线采集。'),
        phase('BASELINE','睁眼基线',initial,'baseline',True,'+',
              '注视中央十字，自然放松，不主动追踪目标。'),
        phase('TRANS_PRACTICE','练习说明',2 if fast_mode else 5,
              text='练习',instruction=mode_intro+' 稍后根据目标运动/闪烁熟悉任务。'),
        phase('PRACTICE','红球练习',practice,'practice',False,'',
              mode_intro,ball=dict(level='PRACTICE',speed_norm=0.16,
                                   radius_norm=0.031,seed=seed+101),cycle=0),
    ]
    for idx,level in enumerate(blocks,1):
        # Original script used 960-1680 px/s high, too fast for smooth pursuit.
        # Here velocity is normalized to canvas width per second to keep visible tracking.
        if level=='HIGH':
            speed,radius,label=.26,.024,'focus_high'
            descr='高视觉追踪负荷：小球、较快；记录眼动相关干扰。'+mode_intro
        else:
            speed,radius,label=.105,.047,'focus_low'
            descr='低视觉追踪负荷：大球、较慢。'+mode_intro
        proto += [
            phase('REST_'+str(idx),'任务间休息',rest,'exclude',False,'+',
                  '自然放松，尽量少动头部；可正常眨眼。',cycle=idx),
            phase('TRANS_BLOCK_'+str(idx),'下一段任务说明',2 if fast_mode else 4,
                  text='准备',instruction=descr,cycle=idx),
            phase('TRACK_'+level+'_'+str(idx),
                  ('高负荷追踪' if level=='HIGH' else '低负荷追踪'),
                  task_dur,label,True,'',descr,
                  ball=dict(level=level,speed_norm=speed,
                            radius_norm=radius,seed=seed+idx*137),cycle=idx)
        ]
    proto.append(phase('TRANS_END','结束缓冲',2 if fast_mode else 4,
                       text='完成',instruction='实验结束。请继续保持安静，等待保存。'))
    return proto

def on_phase_start(ctx,phase):
    ctx.add_marker('redball_phase_start',phase['code'],{
        'model_label':phase['model_label'],'ball_mode':MODE,
        'cycle':phase.get('cycle',0),'run_seed':RUN_INFO.get('seed'),
        'display_is_simulated':ctx.is_simulation,
    })

def _power(seg,fs,lo,hi):
    if len(seg)<fs*2:return None
    arr=signal.detrend(np.asarray(seg,dtype=np.float64),axis=0,type='linear')
    f,p=signal.welch(arr,fs=fs,nperseg=min(1024,len(arr)),axis=0)
    m=(f>=lo)&(f<hi)
    if not np.any(m):return None
    return float(np.median(trapezoid(p[m],f[m],axis=0)))

def analyze(ctx,data,events,fs,channel_names):
    dest=Path(ctx.session_dir)
    summaries=[]
    for ev in events:
        if not str(ev.get('code','')).startswith('TRACK_'):continue
        s=int(ev.get('start_frame') or 0);e=int(ev.get('end_frame') or 0)
        s+=int(min(.5,max(0,(e-s)/fs*.08))*fs)
        seg=data[s:e] if 0<=s<e<=len(data) else np.empty((0,16))
        row={
            'phase':ev.get('code'),'label':ev.get('model_label'),
            'start_frame':ev.get('start_frame'),'end_frame':ev.get('end_frame'),
            'theta_power':_power(seg,fs,4,8),
            'alpha_power':_power(seg,fs,8,13),
            'beta_power':_power(seg,fs,13,30),
        }
        summaries.append(row)
    with (dest/'redball_block_spectrum.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['phase','label','start_frame','end_frame','theta_power','alpha_power','beta_power']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(summaries)
    trajectory=dest/'target_trajectory.csv'
    nrows=0
    if trajectory.exists():
        with trajectory.open('r',encoding='utf-8-sig',newline='') as f:
            nrows=max(0,sum(1 for _ in f)-1)
    result=dict(plugin_id=PLUGIN_INFO['id'],run_info=RUN_INFO.copy(),
                source='SIMULATED' if ctx.is_simulation else 'REAL_EEG',
                blocks=summaries,trajectory_display_samples=nrows,
                summary_cn=(f'红球任务（{MODE}）结束：保存{nrows}个目标显示采样点；'
                            '高/低负荷PSD仅用于探索，眼动/视觉/肌电干扰可能混入，不能报告为专注准确率。'))
    (dest/'redball_analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    return result


def feedback_spec():
    return {'title':'红球注意｜结束后反馈',
      'intro':'这里收集的是主观完成情况，不等于眼动仪记录或已验证的注意力标签。',
      'fields':[
        {'id':'followed_target','label':'是否大部分时间按要求观察红球','kind':'choice','choices':['是','部分做到','否','不确定'],'required':True},
        {'id':'task_difficulty','label':'跟踪难度（1低－7高）','kind':'scale'},
        {'id':'visual_discomfort','label':'视觉不适程度（1无－7强）','kind':'scale'},
        {'id':'notes','label':'注视偏移/暂停/其他情况','kind':'text'},
      ]}

# V20 release metadata: original plugin protocol retained, host compatibility updated.
PLUGIN_INFO.update(release_id="R20261019-V20-RC4", released_at_beijing="2026-10-19", version=PLUGIN_INFO["version"]+".v20")

# RC7: host freezes the actual physical channel map for every session.
PLUGIN_INFO.update(supported_layouts=["广域脑电","运动意图"],release_id="R20261020-V20-RC7",released_at_beijing="2026-10-20",version=PLUGIN_INFO["version"]+".rc7")
PLUGIN_INFO["required_channels"]=["Fz","Cz","O1","O2"]
