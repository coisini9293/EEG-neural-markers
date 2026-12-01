# -*- coding: utf-8 -*-
"""API2 sleep-onset acquisition, no audio, no participant response task.
Host owns EEG reception/recording. Offline trailing features are NOT live inference.
"""
from __future__ import annotations
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path

PLUGIN_API=2
PLUGIN_INFO={
    'id':'sleep_rest_short_v2','name':'睡眠｜3分钟闭眼静息（可调整）',
    'version':'2.1-field','description':'默认30秒睁眼+180秒闭眼；独立保存阶段标签与30秒频段特征。',
    'layout':'广域脑电','required_channels':['F3','F4','Fz','C3','C4','Cz','P3','P4','O1','O2'],
    'duration_s':210,'tags':['睡眠','入眠','无音乐'],'author':'EEG Platform / Sleep Onset'}

# Visible release metadata (Beijing time, not file modification time).
PLUGIN_INFO['version'] = '2.2.0'
PLUGIN_INFO['released_at_beijing'] = '2026-10-17 19:54'
PLUGIN_INFO['release_id'] = 'R20261017-1954'
PLUGIN_INFO['display_short'] = '睡眠静息'
PLUGIN_INFO['release_notes'] = 'V19.1统一布局、任务随机计划、反馈归档与质控；本次添加源码版本追溯标签。'
CONFIG_FILE=Path(__file__).with_name('sleep_rest_short_settings.json')
DEFAULT_CONFIG={'closed_rest_seconds':180,'baseline_seconds':30,
                'allow_simulation':False,'show_ready_dialog':True}
RUN={}
REGIONS={'frontal':['F3','F4','Fz'],'central':['C3','C4','Cz'],
         'posterior':['P3','P4','O1','O2'],'frontocentral':['F3','F4','Fz','C3','C4','Cz']}
BANDS={'delta':(.5,4),'theta':(4,8),'alpha':(8,13),'sigma':(12,16),'beta':(13,30)}

def _config():
    cfg=dict(DEFAULT_CONFIG)
    if CONFIG_FILE.exists():cfg.update(json.loads(CONFIG_FILE.read_text(encoding='utf-8-sig')))
    if not isinstance(cfg['allow_simulation'],bool):raise ValueError('allow_simulation须为true或false')
    return cfg

def _phase(code,name,seconds,eyes,text,instruction):
    return dict(code=code,name=name,duration_s=float(seconds),eyes=eyes,
                center_text=text,instruction=instruction,analyze=code in ('BASELINE_OPEN','SLEEP_OBSERVE'),
                model_label='eyes_open_unscored' if code=='BASELINE_OPEN' else 'eyes_closed_unscored',cycle=0)

def build_protocol(fast_mode=False):
    cfg=_config();closed=float(cfg['closed_rest_seconds']);baseline=float(cfg['baseline_seconds'])
    if not math.isfinite(closed) or not 10<=closed<=7200:raise ValueError('闭眼休息须为10–7200秒')
    if not math.isfinite(baseline) or not 10<=baseline<=120:raise ValueError('睁眼参考须为10–120秒')
    if not fast_mode:
        from tkinter import messagebox
        if cfg['show_ready_dialog'] and not messagebox.askokcancel('闭眼静息观察：准备好了再开始',
            f'先自然睁眼{baseline:g}秒，再闭眼休息{closed:g}秒。\n'
            '看到“请闭眼休息”后闭眼；无需睡着、听音乐或按键。\n'
            '准备窗口不限时。请操作者关闭主平台提示声。\n'
            '主平台须使用真实EEG；不舒服可结束本次。'):
            raise RuntimeError('已取消睡眠实验')
    CONFIG_FILE.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    RUN.clear();RUN.update(task_tag='睡眠',task_id='sleep_related_rest_short',protocol_version='2.0',
        source='UNVERIFIED',completed=False,fast_mode=bool(fast_mode),
        allow_simulation=cfg['allow_simulation'],planned_sleep_seconds=10 if fast_mode else closed,
        phase_events=[],observer_events=[],created_at=datetime.now().isoformat(),
        scoring_status='UNSCORED',model_status='NOT_PROVIDED',stable_n2_definition=None,
        prediction_horizon_seconds=300,epoch_seconds=30,feature_window_seconds=30,feature_step_seconds=3,
        reference='Host reference unchanged; must match training preprocessing before model use',
        region_channels=REGIONS,band_edges_hz=BANDS,
        warning='Sleep is a task tag, not W/N1/N2 ground truth. No trained model is bundled.')
    phases=[_phase('BASELINE_OPEN','睁眼参考',2 if fast_mode else baseline,'open','+',
                   '自然睁眼，放松看前方；看到闭眼提示再闭眼，无需按键。')]
    phases.append(_phase('SLEEP_OBSERVE','闭眼休息／入眠探索',RUN['planned_sleep_seconds'],'closed','请闭眼休息',
                         '闭眼，舒适休息，不必努力睡着；无需按键。'))
    # No wake-up stimulus or rating phase at the end.
    RUN['planned_phases']=[dict(code=p['code'],duration_s=p['duration_s']) for p in phases]
    RUN['planned_total_seconds']=sum(p['duration_s'] for p in phases)
    PLUGIN_INFO['duration_s']=RUN['planned_total_seconds']
    return phases

def _frames(ctx):
    rec=getattr(ctx.app,'plugin_receiver',None)
    return int(rec.recording_status().get('frames',0)) if rec else None

def _save(ctx):
    p=Path(ctx.session_dir);p.mkdir(parents=True,exist_ok=True)
    tmp=p/'sleep_run.json.tmp';dst=p/'sleep_run.json'
    tmp.write_text(json.dumps(RUN,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(dst)
    form=p/'sleep_subjective.csv'
    if not form.exists():
        _write(form,[dict(timepoint=t,sleepiness_0_10='',comfort_0_10='',recorded_wall_time='',
                          provenance='NOT_COLLECTED',notes='') for t in ('before','after')],
               ['timepoint','sleepiness_0_10','comfort_0_10','recorded_wall_time','provenance','notes'])
    observer=p/'sleep_observer_notes.csv'
    if not observer.exists():
        _write(observer,[],['wall_time','start_frame','end_frame','kind','note','provenance'])

def _event(ctx,code,event):
    entry=dict(code=code,event=event,frame=_frames(ctx),mono_ns=time.perf_counter_ns(),
               wall_time=datetime.now().isoformat(timespec='milliseconds'))
    RUN['phase_events'].append(entry);ctx.add_marker('sleep_phase_'+event,code,entry)

def on_phase_start(ctx,phase):
    sim=getattr(ctx,'is_simulation',None)
    if sim is not True and sim is not False:raise RuntimeError('无法确认EEG来源，已停止。')
    RUN['source']='SIMULATED' if sim else 'REAL'
    if sim and not RUN['allow_simulation']:
        RUN['blocked_reason']='SIMULATION_NOT_ALLOWED';_save(ctx)
        raise RuntimeError('当前为模拟EEG，睡眠插件已阻止开始；请连接真实设备并切换真实模式。')
    RUN['current_phase']=phase['code'];_event(ctx,phase['code'],'start');_save(ctx)

def on_phase_end(ctx,phase):
    _event(ctx,phase['code'],'end')
    # End callback alone can be emitted during host abort. Require elapsed duration as well.
    if phase['code']=='SLEEP_OBSERVE':
        starts=[e for e in RUN['phase_events'] if e['code']=='SLEEP_OBSERVE' and e['event']=='start']
        elapsed=(RUN['phase_events'][-1]['mono_ns']-starts[-1]['mono_ns'])/1e9 if starts else 0
        RUN['completed']=elapsed>=float(phase['duration_s'])-.1
        RUN['end_state']='PLANNED_OBSERVATION_ENDED' if RUN['completed'] else 'ENDED_EARLY'
    _save(ctx)

def add_observer_event(ctx,kind,note=''):
    """Optional operator API, no participant hotkey and no guessed stage labels."""
    allowed={'lights_off','movement','electrode_adjustment','observed_awake','subject_requested_stop','other'}
    if kind not in allowed:raise ValueError('Unsupported observer event; do not use observation as sleep ground truth')
    e=dict(kind=kind,note=str(note),frame=_frames(ctx),mono_ns=time.perf_counter_ns(),
           wall_time=datetime.now().isoformat(timespec='milliseconds'),provenance='operator_observation')
    RUN['observer_events'].append(e);ctx.add_marker('sleep_observer_event',kind,e);_save(ctx)

def _write(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def export_analysis(session_dir,data,events,fs,channel_names):
    """Retrospective causal-window indexing; never applies zero-phase filtering or predicts stages."""
    import numpy as np
    from scipy.signal import welch
    x=np.asarray(data,dtype=float);names=list(channel_names);fs=float(fs)
    if not 100<=fs<=1000 or x.ndim!=2 or x.shape[1]!=16 or len(names)!=16 or len(set(names))!=16:
        raise ValueError('需要200或250Hz、samples×16数据及16个唯一通道名，不能猜测布局')
    regions=REGIONS if 'F3' in names and 'F4' in names else {**REGIONS,'frontal':['Fz','FC3','FC4','FCz'],'frontocentral':['FC3','FC4','FCz','C3','C4','Cz']}
    missing=sorted(set(sum(regions.values(),[]))-set(names))
    if missing:raise ValueError('当前布局缺少分析通道：'+','.join(missing))
    path=Path(session_dir);path.mkdir(parents=True,exist_ok=True);n=len(x)
    # Epochs originate at recording sample 0, NOT retrospectively at stable-N2 onset.
    def phase_at(a,b):
        found=[]
        for e in events:
            if e.get('start_frame') in (None,''):continue
            start=int(e['start_frame']);end=int(e['end_frame']) if e.get('end_frame') not in (None,'') else n
            if a<end and b>start:found.append(str(e.get('code','UNKNOWN')))
        return '|'.join(dict.fromkeys(found)) or 'UNMAPPED'
    epoch_rows=[];size=int(30*fs)
    for i,a in enumerate(range(0,n,size)):
        b=min(a+size,n)
        epoch_rows.append(dict(epoch_index=i,start_frame=a,end_frame=b,start_sample_s=a/fs,
            end_sample_s=b/fs,full_30s=b-a==size,task_tag='睡眠',protocol_phase=phase_at(a,b),
            stage_label='UNKNOWN',label_source='UNSCORED',scorer='',quality_note='',
            future_300s_sample_coverage=(n-b)>=300*fs,future_stable_n2_label='',
            stable_n2_definition='',temporal_note='sample_time_only; device gaps cannot be localized'))
    epoch_fields=list(epoch_rows[0]) if epoch_rows else ['epoch_index','start_frame','end_frame','stage_label','label_source']
    _write(path/'sleep_epoch_index.csv',epoch_rows,epoch_fields)
    # Preserve manual scoring if analysis is run again.
    if not (path/'sleep_epochs_to_score.csv').exists():
        _write(path/'sleep_epochs_to_score.csv',epoch_rows,epoch_fields)
    feature_rows=[]
    for end in range(size,n+1,int(3*fs)):
        a=end-size;seg=x[a:end];finite=bool(np.isfinite(seg).all())
        flat=int(np.sum(np.ptp(seg,axis=0)==0)) if finite else 16
        rail=float(np.mean(np.abs(seg)>=.99*8388607)*100) if finite else None
        row=dict(start_frame=a,end_frame=end,feature_available_sample_s=end/fs,
                 protocol_phase=phase_at(a,end),source=RUN.get('source','UNKNOWN'),finite=finite,
                 flat_channels=flat,rail99_pct=rail,quality_status='CHECK' if not finite or flat or rail else 'NOT_FULLY_ASSESSED')
        if finite:
            f,p=welch(seg,fs=fs,nperseg=min(len(seg),int(4*fs)),noverlap=min(len(seg)//2,int(2*fs)),axis=0,detrend='linear');df=f[1]-f[0]
            for region,chans in regions.items():
                inds=[names.index(c) for c in chans]
                for band,(lo,hi) in BANDS.items():
                    power=np.sum(p[(f>=lo)&(f<hi)][:,inds],axis=0)*df
                    value=float(np.median(np.log10(np.maximum(power,1e-30))))
                    key=region+'_'+band+'_log10_counts2';row[key]=value
                    prev=feature_rows[-1].get(key) if feature_rows else None
                    row[key+'_slope_per_s']=(value-prev)/3 if prev is not None else None
        feature_rows.append(row)
    fields=list(dict.fromkeys(k for r in feature_rows for k in r)) or ['start_frame','end_frame','feature_available_sample_s']
    _write(path/'sleep_features_30s_step3s.csv',feature_rows,fields)
    # A 20-second baseline has no pure 30-second window. Use separate 4s windows
    # inside each condition; never relabel a mixed open/closed window as baseline.
    condition_rows=[]
    for e in events:
        if e.get('code') not in ('BASELINE_OPEN','SLEEP_OBSERVE') or e.get('start_frame') in (None,''):continue
        start=max(0,int(e['start_frame']));stop=min(n,int(e['end_frame']) if e.get('end_frame') not in (None,'') else n)
        # Trim 2 s at each boundary to reduce instruction/eye-closure transitions.
        for a in range(start+int(2*fs),stop-int(2*fs)-int(4*fs)+1,int(4*fs)):
            b=a+int(4*fs);seg=x[a:b];finite=bool(np.isfinite(seg).all())
            flat=int(np.sum(np.ptp(seg,axis=0)==0)) if finite else 16
            rail=float(np.mean(np.abs(seg)>=.99*8388607)*100) if finite else None
            row=dict(protocol_phase=e['code'],condition='eyes_open' if e['code']=='BASELINE_OPEN' else 'eyes_closed',
                     start_frame=a,end_frame=b,stage_label='UNKNOWN',source=RUN.get('source','UNKNOWN'),
                     end_marker_present=e.get('end_frame') not in (None,''),finite=finite,
                     flat_channels=flat,rail99_pct=rail,quality_status='CHECK' if not finite or flat or rail else 'NOT_FULLY_ASSESSED')
            if finite:
                f,p=welch(seg,fs=fs,nperseg=min(len(seg),int(4*fs)),noverlap=min(len(seg)//2,int(2*fs)),axis=0,detrend='linear');df=f[1]-f[0]
                power=lambda lo,hi:np.sum(p[(f>=lo)&(f<hi)],axis=0)*df
                side=((f>=45)&(f<=48))|((f>=52)&(f<=55))
                row['median_50hz_peak_db']=float(np.median(10*np.log10(np.maximum(np.max(p[(f>=49)&(f<=51)],axis=0),1e-30)/np.maximum(np.median(p[side],axis=0),1e-30))))
                row['median_drift_ratio']=float(np.median(power(.5,2)/np.maximum(power(2,40),1e-30)))
                row['median_hf_ratio']=float(np.median(power(30,45)/np.maximum(power(2,30),1e-30)))
                row['median_raw_ptp_counts']=float(np.median(np.ptp(seg,axis=0)))
                for region,chans in regions.items():
                    for band,(lo,hi) in BANDS.items():
                        row[region+'_'+band+'_log10_counts2']=float(np.median(np.log10(np.maximum(power(lo,hi)[[names.index(c) for c in chans]],1e-30))))
            condition_rows.append(row)
    cfields=list(dict.fromkeys(k for r in condition_rows for k in r)) or ['protocol_phase','start_frame','end_frame','stage_label']
    _write(path/'sleep_condition_features_4s.csv',condition_rows,cfields)
    _write(path/'sleep_prediction_status.csv',
           [dict(model_status='NOT_PROVIDED',p_W='',p_N1='',p_N2='',p_stable_N2_next300s='',reason='Trained model, exact preprocessing and stable-N2 definition not supplied')],
           ['model_status','p_W','p_N1','p_N2','p_stable_N2_next300s','reason'])
    return dict(samples=n,sample_seconds=n/fs,epochs=len(epoch_rows),full_epochs=sum(r['full_30s'] for r in epoch_rows),
                feature_windows=len(feature_rows),condition_windows_4s=len(condition_rows),actual_channels=names,region_channels=regions,model_status='NOT_PROVIDED',
                units='ADC counts assumed; verify host scaling; no microvolt conversion',
                processing='Offline trailing 30s Welch windows every 3s, no live stream integration',
                label_policy='UNKNOWN until independent scoring; future targets left blank including censored windows')

def analyze(ctx,data,events,fs,channel_names):
    _save(ctx)
    result=export_analysis(ctx.session_dir,data,events,fs,channel_names)
    result.update(task_tag='睡眠',source=RUN['source'],completed=RUN['completed'],
                  end_state=RUN.get('end_state','END_NOT_CONFIRMED'))
    (Path(ctx.session_dir)/'sleep_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return {'summary_cn':'睡眠观察数据已整理；W/N1/N2尚未评分，未加载预测模型。完成记录不等于已经睡着。',
            'sleep_result':result}


def feedback_spec():
    return {'title':'睡眠静息｜受试者反馈',
      'intro':'本任务主要记录闭眼静息和主观睡意；是否真实入睡、睡眠分期需要其他证据。',
      'fields':[
        {'id':'sleepiness_before','label':'测试前主观困倦（1无－7强）','kind':'scale'},
        {'id':'sleepiness_after','label':'测试后主观困倦（1无－7强）','kind':'scale','required':True},
        {'id':'felt_asleep','label':'主观感觉是否睡着','kind':'choice','choices':['否','可能短暂睡着','感觉确实睡着','不确定'],'required':True},
        {'id':'interruptions','label':'过程中是否被打断','kind':'choice','choices':['否','是','不确定']},
        {'id':'notes','label':'醒来时间/中断原因等备注','kind':'text'},
      ]}

# V20 release metadata: original plugin protocol retained, host compatibility updated.
PLUGIN_INFO.update(release_id="R20261019-V20-RC4", released_at_beijing="2026-10-19", version=PLUGIN_INFO["version"]+".v20")

# RC7: host freezes the actual physical channel map for every session.
PLUGIN_INFO.update(supported_layouts=["广域脑电","运动意图"],release_id="R20261020-V20-RC7",released_at_beijing="2026-10-20",version=PLUGIN_INFO["version"]+".rc7")
PLUGIN_INFO["required_channels"]=["Fz","C3","C4","Cz","P3","P4","O1","O2"]
