# -*- coding: utf-8 -*-
"""RC8 API1. Fixed physical montage; prospective within-trial band-power contrasts.
No device writes, motor commands, diagnostic inference or automatic optimization.
"""
from __future__ import annotations
import csv, hashlib, html, json, random, re
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.integrate import trapezoid

VERSION = '2.1.1.rc8'
ANALYSIS_VERSION = 'ankle_neural_2.0.0'
CHANNELS = ['Fp1','F3','F7','C3','T7','P3','O1','Fz','Fp2','F4','F8','C4','T8','P4','O2','Cz']
OLD_CHANNELS = ['C3','C4','Cz','FC3','FC4','CP3','CP4','FCz','CPz','Fz','P3','Pz','P4','O1','Oz','O2']
LABELS = ['rest','ankle_dorsiflexion_mi']
PLUGIN_API = 1
PLUGIN_INFO = dict(id='ankle_mi_v1',name='踝背屈运动想象｜静息/想象二分类',version=VERSION,
    layout='广域脑电',supported_layouts=['广域脑电'],required_channels=['Cz','C3','C4'],
    author='Ankle EEG project',description='广域实际接线；提示前基线与Cz Beta/Mu分析；24次短版9分10秒。',
    duration_s=550,display_short='踝背屈想象',release_id='R20261026-RC8-ANKLE-NEURAL-2.1.1',
    released_at_beijing='2026-10-26',release_notes='复用平台接线确认；准备页分区排版；便捷更新。')
DEFAULTS = dict(side='right',blocks=3,trials_per_class_per_block=4,baseline_s=3.0,
    cue_s=5.0,task_s=9.0,recovery_s=3.0,block_break_s=20.0,seed=None)
# Frozen before collection. Changing this object requires a NEW analysis version.
ANALYSIS = dict(version=ANALYSIS_VERSION,primary_electrode='Cz',primary_band='beta',
    supplementary_band='mu',bands_hz={'beta':[13.,30.],'mu':[8.,13.]},
    baseline_window_s=[0.5,2.5],task_window_s=[1.,7.],
    windows_relative_to='respective phase starts; NOT cue onset',
    preprocessing=dict(detrend='linear_per_phase',notch_hz=50.,notch_q=30.,
        bandpass_hz=[1.,40.],butter_order=4,filter='sosfiltfilt independently per phase',
        rereference='none; retain acquisition REF',power_unit='ADC_count_squared',
        welch_window='hann',welch_segment_s=1.,welch_overlap=0.5,band_edge='lo inclusive hi exclusive'),
    qc=dict(rail_abs=0.95*2**23,rail_fraction=0.01,flat_identical_fraction=0.98,
        transient_robust_z=12.,derivative_robust_z=12.,high_frequency_ratio_max=2.,line_noise_ratio_max=1.),
    manual_inclusion='keep AND compliance yes AND movement not_observed AND signal no_concern AND reviewer nonempty',
    statistic='10*log10(task_power/baseline_power); MI minus rest condition mean',
    significance='not automatically tested',selection='no electrode/band/window search')
REVIEW_FIELDS=['trial_id','decision','task_compliance','actual_movement','signal_issue','reviewer','notes']
RUN={}

def _json(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,
        default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')

def _csv(path,rows,fields):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for buf in iter(lambda:f.read(1024*1024),b''):h.update(buf)
    return h.hexdigest()

def config_hash():
    return hashlib.sha256(json.dumps(ANALYSIS,sort_keys=True).encode()).hexdigest()

def wiring_rows():
    return [dict(raw_column_index=i,platform_channel=f'CH{i}',hardware_channel_number_1based=i+1,
        electrode=c,reference='acquisition_REF') for i,c in enumerate(CHANNELS)]

def settings():
    p=Path(__file__).with_name('ankle_mi_settings.json')
    cfg={**DEFAULTS,**(json.loads(p.read_text(encoding='utf-8-sig')) if p.exists() else {})}
    for key in ['blocks','baseline_s','cue_s','task_s','recovery_s']:
        if cfg[key]!=DEFAULTS[key]:raise ValueError('v2预先固定参数不可临时改动：'+key)
    if cfg['trials_per_class_per_block'] not in (4,10):raise ValueError('选择短版4次/类/块或完整版10次/类/块')
    if cfg['side'] not in ('left','right'):raise ValueError('本版本仅支持左或右踝背屈；扩展任务需新协议')
    if cfg['block_break_s'] not in (20.,40.):raise ValueError('块间休息使用20或40秒')
    if cfg['seed'] is not None and (type(cfg['seed']) is not int or cfg['seed']<0):raise ValueError('seed须非负整数或null')
    return cfg

def instruction_text(side):
    foot={'left':'左脚','right':'右脚'}.get(side,'所选一侧脚')
    return (f'全程坐姿，本会话只想象{foot}。真实双脚、脚趾和腿都放松不动。\n\n'
        '每轮先安静注视加号约3秒，此时还不知道本轮任务，不提前想象。\n\n'
        '看到“想象”提示先阅读。等单独加号出现后，在心里以第一人称感受脚跟留在原处，'
        f'{foot}脚背慢慢靠近小腿，然后轻轻放回。按舒适的缓慢节奏重复约三次，不必数秒。\n\n'
        '看到“静息”提示后，等单独加号出现就自然放松，不想象动作、不数数、不刻意控制呼吸。'
        '任务期间两类画面完全相同，均只有固定加号。\n\n'
        '出现“恢复”立即停止刚才的任务，准备下一轮。全程睁眼、正常呼吸。'
        '实际动脚、用力、眨眼明显、走神或想错侧别，请记下轮次并如实告知操作者。')

def platform_wiring_snapshot(app):
    """Copy current platform assertions; never infer an exact unrecorded REF site."""
    def value(name,default=None):
        obj=getattr(app,name,None)
        return obj.get() if obj is not None and hasattr(obj,'get') else default
    import EEG_PLATFORM_V19_1_RESEARCH as base
    layout=getattr(app,'selected_task',None)
    channels=list(base.TASKS.get(layout,{}).get('channels',[]))
    if layout!='广域脑电' or channels!=CHANNELS:
        raise ValueError('请先在平台第1步选择实际“广域脑电”布局；插件不会自动切换接线。')
    if hasattr(app,'_restore_wear_state'):app._restore_wear_state()
    simulated=bool(value('plugin_sim_var',False))
    checks=[bool(v.get()) for v in getattr(app,'wear_checks',[])]
    ref=bool(value('ref_confirm_var',False));rld=bool(value('rld_confirm_var',False))
    confirmed=len(checks)==4 and all(checks) and ref and rld
    if not simulated and not confirmed:
        raise ValueError('请先完成平台第3步佩戴核对及第4步REF/RLD确认，再开始任务。插件会直接继承，不需重复填写。')
    key=app._current_wear_key() if hasattr(app,'_current_wear_key') else None
    record=getattr(app,'_wear_records',{}).get(key,{})
    return dict(confirmed=bool(confirmed and not simulated),layout=layout,channels=channels,
        ref_site='unknown',rld_site='unknown',reference_method='acquisition_REF_no_software_rereference',
        platform_reference_description=dict(base.REFERENCE_WIRING),exact_sites_recorded=False,
        method='simulation_no_physical_confirmation' if simulated else 'inherited_current_platform_confirmation',
        simulated=simulated,platform_subject_id=str(value('subject_id','')),
        platform_wear_key=key,platform_wear_checks=checks,platform_ref_confirmed=ref,platform_rld_confirmed=rld,
        platform_wear_saved_at=record.get('saved_at'),snapshot_at=datetime.now().astimezone().isoformat())


def _ask_side(cfg):
    import tkinter as tk
    from tkinter import ttk
    parent=tk._default_root
    if parent is None:raise RuntimeError('请在RC8平台内启动任务')
    snapshot=platform_wiring_snapshot(parent)
    win=tk.Toplevel(parent);win.title('采集前确认｜侧别与任务说明')
    win.geometry(f'{min(870,win.winfo_screenwidth()-60)}x{min(800,win.winfo_screenheight()-100)}')
    win.columnconfigure(0,weight=1);win.rowconfigure(1,weight=1)
    notice='软件演练：不需要填写真实接线；不会记为真人接线已确认。' if snapshot['simulated'] else '已继承平台的佩戴及REF/RLD确认，本页不再重复核对。'
    ttk.Label(win,text=notice,font=('Microsoft YaHei',11,'bold'),wraplength=780).grid(row=0,column=0,padx=12,pady=10)
    tabs=ttk.Notebook(win);tabs.grid(row=1,column=0,sticky='nsew',padx=12)
    guide=ttk.Frame(tabs);wiring=ttk.Frame(tabs)
    tabs.add(guide,text='侧别与任务说明');tabs.add(wiring,text='接线信息（只读）')
    table=ttk.Treeview(wiring,columns=('ch','number','site'),show='headings',height=16)
    for k,label in [('ch','平台编号（从0开始）'),('number','硬件序号（第1至16路）'),('site','真实电极')]:
        table.heading(k,text=label);table.column(k,width=200,anchor='center')
    for r in wiring_rows():table.insert('', 'end',values=(r['platform_channel'],r['hardware_channel_number_1based'],r['electrode']))
    table.pack(fill='both',expand=True,padx=10,pady=8)
    ttk.Label(wiring,text='广域实际接线；CH3=C3，CH11=C4，CH15=Cz。\nREF/RLD确认来自平台当前受试者。平台未单独保存精确位置，导出中如实保留为未记录；不会假设左耳垂或某个RLD位置。\n若重新戴帽、更换受试者或接线，请返回平台重新确认。',wraplength=740).pack(anchor='w',padx=10,pady=10)
    side=tk.StringVar();mode=tk.StringVar(value='full' if cfg.get('trials_per_class_per_block')==10 else 'short')
    read_ok=tk.BooleanVar(value=False);result={}
    row=ttk.Frame(guide);row.pack(fill='x',padx=10,pady=8)
    ttk.Label(row,text='本次想象哪只脚：').pack(side='left')
    for val,txt in [('left','左脚'),('right','右脚')]:ttk.Radiobutton(row,text=txt,value=val,variable=side).pack(side='left',padx=12)
    for val,txt in [('short','短版：24轮，9分10秒'),('full','完整版：60轮，21分50秒')]:ttk.Radiobutton(guide,text=txt,value=val,variable=mode).pack(anchor='w',padx=12)
    if cfg.get('_rehearsal'):ttk.Label(guide,text='当前为快速软件演练：4轮，1分40秒；不输出真人研究结果。').pack(anchor='w',padx=12)
    reading=ttk.Frame(guide);reading.pack(fill='both',expand=True,padx=10,pady=8)
    body=tk.Text(reading,wrap='word',font=('Microsoft YaHei',13),padx=12,pady=10,height=15)
    scrollbar=ttk.Scrollbar(reading,orient='vertical',command=body.yview);body.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side='right',fill='y');body.pack(side='left',fill='both',expand=True)
    ttk.Checkbutton(guide,text='已阅读并理解任务，确认坐姿、真实双脚不动和本次侧别',variable=read_ok).pack(anchor='w',padx=10,pady=6)
    def refresh(*_):
        body.configure(state='normal');body.delete('1.0','end');body.insert('1.0',instruction_text(side.get()));body.configure(state='disabled');read_ok.set(False)
    def enabled(*_):start.configure(state='normal' if read_ok.get() and side.get() in ('left','right') else 'disabled')
    def accept():
        enabled()
        if str(start['state'])=='disabled':return
        current=platform_wiring_snapshot(parent)
        if any(current.get(k)!=snapshot.get(k) for k in ('platform_subject_id','platform_wear_key','simulated')):
            raise ValueError('受试者或来源已变化，请关闭后重新开始')
        result.update(cfg,side=side.get(),trials_per_class_per_block=4 if mode.get()=='short' else 10,
            block_break_s=20. if mode.get()=='short' else 40.)
        result.pop('_rehearsal',None);result['wiring_confirmation']=current
        result['instruction_acknowledgement']=dict(confirmed=True,side=side.get(),text=instruction_text(side.get()),version=VERSION)
        win.destroy()
    bottom=ttk.Frame(win);bottom.grid(row=2,column=0,sticky='ew',padx=12,pady=10)
    start=ttk.Button(bottom,text='任务已了解，开始',command=accept,state='disabled');start.pack(side='left')
    ttk.Button(bottom,text='取消，不开始',command=win.destroy).pack(side='right')
    side.trace_add('write',refresh)
    for v in [read_ok,side]:v.trace_add('write',enabled)
    refresh();win.transient(parent);win.grab_set();parent.wait_window(win)
    if not result:raise RuntimeError('已取消：未开始本轮任务记录')
    return result


def make_protocol(cfg,fast_mode=False):
    for k in ['baseline_s','cue_s','task_s','recovery_s','blocks']:
        if cfg[k]!=DEFAULTS[k]:raise ValueError('预先固定的协议参数不匹配：'+k)
    if cfg['side'] not in ('left','right'):raise ValueError('必须指定左或右脚')
    seed=cfg.get('seed') if cfg.get('seed') is not None else random.SystemRandom().randrange(2**31)
    rng=random.Random(seed);p=[];trials=[];foot='左脚' if cfg['side']=='left' else '右脚'
    def add(code,name,duration,instruction,**kw):
        item=dict(code=code,name=name,duration_s=duration,instruction=instruction,eyes='open',cycle=0,
            model_label='exclude',analyze=False,center_text='+');item.update(kw);p.append(item)
    add('MI_SETUP','任务准备',15 if fast_mode else 20,
        f'本次只想象{foot}，真实双脚放松不动。\n安静注视加号，先等待本轮提示。\n看到提示先阅读；单独加号出现后再执行。\n恢复提示出现时，停止刚才的任务。',center_text=foot+'踝背屈想象')
    n=2 if fast_mode else cfg['trials_per_class_per_block']
    for b in range(1,2 if fast_mode else 4):
        for _ in range(10000):
            labels=LABELS*n;rng.shuffle(labels)
            if all(len(set(labels[i:i+4]))>1 for i in range(len(labels)-3)):break
        else:raise ValueError('无法生成平衡序列')
        if b>1:add(f'MI_BREAK_B{b}','块间休息',cfg['block_break_s'],'放松、眨眼；结束前恢复坐姿，下一块仍使用相同侧别。')
        for t,label in enumerate(labels,1):
            tid=f'B{b:02d}_T{t:02d}';suffix='REST' if label=='rest' else 'MI'
            add(tid+'_BASELINE','安静基线',3.,'安静注视加号，不提前想象，等待本轮提示。',trial_id=tid,phase_role='baseline',cycle=b)
            cue='静息：等单独加号出现后自然放松，不做动作想象。' if label=='rest' else f'{foot}想象：等单独加号出现后，在心里感受脚背慢慢靠近小腿再放回，真实双脚不动。'
            add(tid+'_CUE','本轮任务提示',5.,cue,trial_id=tid,phase_role='cue',cycle=b,center_text='静息' if label=='rest' else foot+'背屈想象')
            add(tid+'_'+suffix,'任务采集',9.,'注视加号，执行刚才的任务；身体保持不动。',
                trial_id=tid,phase_role='task',cycle=b,model_label=label,analyze=True,side=cfg['side'])
            add(tid+'_RECOVERY','恢复',3.,'本轮结束，停止刚才的任务，自然放松。',trial_id=tid,phase_role='recovery',cycle=b,center_text='放松')
            trials.append(dict(trial_id=tid,block=b,label=label,phase_code=tid+'_'+suffix,baseline_code=tid+'_BASELINE',side=cfg['side']))
    add('MI_END','本轮结束',5 if fast_mode else 10,'采集结束。请逐轮记录任务遵循、实际动作和信号问题；不确定时填写未知。')
    return p,dict(schema='ankle_mi_run_v2',protocol_revision='v2_precue_baseline',seed=seed,side=cfg['side'],
        fast_mode=bool(fast_mode),rehearsal_only=bool(fast_mode),settings=cfg,protocol=p,trials=trials,labels=LABELS,
        task_definition=dict(action='ankle_dorsiflexion',side=cfg['side'],strategy='first_person_kinesthetic',
            instruction=instruction_text(cfg['side']),posture='seated',actual_feet='both_relaxed_stationary'),
        wiring_confirmation=cfg.get('wiring_confirmation'),instruction_acknowledgement=cfg.get('instruction_acknowledgement'),
        analysis_config=ANALYSIS,analysis_config_sha256=config_hash(),duration_s=sum(x['duration_s'] for x in p),
        duration_excludes='manual instruction confirmation, cap fitting and post-session review',
        split='blocks1and2_train_block3_test',instruction_ground_truth_only=True)

def build_protocol(fast_mode=False):
    global RUN
    RUN={};cfg=_ask_side({**settings(),'_rehearsal':bool(fast_mode)})
    p,RUN=make_protocol(cfg,fast_mode);return p

def blank_review(trials):
    return [dict(trial_id=t['trial_id'],decision='unreviewed',task_compliance='unknown',
        actual_movement='unknown',signal_issue='unknown',reviewer='',notes='') for t in trials]

def _paint_instruction_card(win):
    import math
    if not win.exists():return
    c=win.canvas;phase=win.phase
    w=max(500,c.winfo_width());h=max(330,c.winfo_height())
    c.delete('all');c.create_rectangle(0,0,w,h,fill='#101924',outline='',tags='ankle_background')
    def fitted(tag,text,top,bottom,size,color,bold=False):
        item=c.create_text(w*.5,top,text=text,anchor='n',justify='center',width=w*.84,
            fill=color,tags=tag,font=('Microsoft YaHei',-size,'bold' if bold else 'normal'))
        while size>10 and c.bbox(item)[3]>bottom:
            size-=1;c.itemconfigure(item,font=('Microsoft YaHei',-size,'bold' if bold else 'normal'))
        return item
    fitted('ankle_title',phase.get('name','任务提示'),h*.10,h*.20,max(18,min(64,int(h*.06))),'#d5e5f6',True)
    label=str(phase.get('center_text',''))
    if label=='+':label='请放松，等待下一阶段'
    fitted('ankle_label',label,h*.25,h*.36,max(18,min(66,int(h*.06))),'#93d5ff',True)
    fitted('ankle_detail',phase.get('instruction',''),h*.42,h*.79,max(14,min(48,int(h*.042))),'#e5edf8')
    remain=win._seconds_remaining()
    footer='准备就绪后等待提示' if remain is None else f'{max(1,math.ceil(remain))} 秒后进入下一阶段'
    fitted('ankle_footer',footer,h*.88,h*.97,max(13,min(36,int(h*.033))),'#8ebedb')


def _fix_baseline_display(ctx):
    # Participant rendering only. Baseline stays analyze=False for host 8-second QC.
    # The host remains unmodified, and other plugins/phases keep their own paint.
    app=getattr(ctx,'app',None)
    if app is None:return
    if not getattr(app,'_ankle_marker_guard',False):
        original_marker=app.plugin_add_marker
        def marker(event,note='',payload=None):
            if event=='subject_countdown' and str(getattr(app,'plugin_state',{}).get('code','')).endswith('_BASELINE'):
                return original_marker('baseline_fixation_tick','no visual countdown',{'displayed':'fixed_plus_only','host_countdown_suppressed':True})
            return original_marker(event,note,payload)
        app.plugin_add_marker=marker;app._ankle_marker_guard=True
    win=getattr(app,'participant_window',None)
    if win is None or not win.exists():
        app.open_participant_window();win=getattr(app,'participant_window',None)
    if win is None or getattr(win,'_ankle_baseline_paint',False):return
    original=win.paint
    def paint():
        phase=win.phase
        if str(phase.get('code','')).endswith('_BASELINE') and getattr(app,'plugin_selected',{}).get('info',{}).get('id')=='ankle_mi_v1':
            win.phase={**phase,'analyze':True}
            try:return original()
            finally:win.phase=phase
        if getattr(win,'active',False) and not phase.get('analyze') and getattr(app,'plugin_selected',{}).get('info',{}).get('id')=='ankle_mi_v1':
            return _paint_instruction_card(win)
        return original()
    win.paint=paint;win._ankle_baseline_paint=True

def on_phase_start(ctx,phase):
    folder=Path(ctx.session_dir)
    if phase['code']=='MI_SETUP':
        if list(ctx.channel_names)!=CHANNELS:raise ValueError('平台布局不是实际广域接法，已阻止任务；返回选择广域脑电')
        _json(folder/'mi_run.json',RUN);_json(folder/'neural_analysis_config.json',ANALYSIS)
        _json(folder/'task_definition.json',RUN['task_definition'])
        _json(folder/'physical_wiring.json',dict(layout='广域脑电',channels=wiring_rows(),confirmation=RUN.get('wiring_confirmation')))
        _csv(folder/'mi_trial_review.csv',blank_review(RUN['trials']),REVIEW_FIELDS)
        _fix_baseline_display(ctx)
    ctx.add_marker('mi_phase_start',phase['code'],dict(trial_id=phase.get('trial_id'),phase_role=phase.get('phase_role'),
        instruction_label=phase.get('model_label','exclude'),side=RUN.get('side'),simulated=ctx.is_simulation))

def on_phase_end(ctx,phase):
    ctx.add_marker('mi_phase_end',phase['code'],dict(trial_id=phase.get('trial_id'),phase_role=phase.get('phase_role')))

def feedback_spec():
    return dict(title='踝背屈任务反馈',intro='逐轮复核请使用随包工具。未观察到动作不等于已排除肌电。',fields=[
        dict(id='compliance',label='本次任务遵循情况',kind='choice',choices=['按要求完成','存在问题','未知'],required=True),
        dict(id='movement',label='真实双脚动作或用力',kind='choice',choices=['未观察到','有','未知'],required=True),
        dict(id='notes',label='有问题的块及轮次',kind='text')])

def _band(f,p,lo,hi):
    mask=(f>=lo)&(f<hi)
    return float(trapezoid(p[mask],f[mask]))

def band_powers(phase,fs,window):
    x=signal.detrend(np.asarray(phase,dtype=float),type='linear')
    b,a=signal.iirnotch(50.,30.,fs=fs);x=signal.filtfilt(b,a,x)
    x=signal.sosfiltfilt(signal.butter(4,[1.,40.],fs=fs,btype='bandpass',output='sos'),x)
    seg=x[round(window[0]*fs):round(window[1]*fs)]
    f,p=signal.welch(seg,fs=fs,window='hann',nperseg=round(fs),noverlap=round(fs/2),detrend=False,scaling='density')
    return {band:_band(f,p,*limits) for band,limits in ANALYSIS['bands_hz'].items()}

def qc_channel(x,fs):
    x=np.asarray(x,dtype=float);reasons=[];measures={}
    if len(x)<round(fs*2):return ['short_phase'],measures
    if not np.isfinite(x).all():return ['nonfinite'],measures
    q=ANALYSIS['qc']
    measures['rail_fraction']=float(np.mean(np.abs(x)>=q['rail_abs']))
    measures['flat_fraction']=float(np.mean(np.diff(x)==0))
    if measures['rail_fraction']>=q['rail_fraction']:reasons.append('adc_rail')
    if measures['flat_fraction']>=q['flat_identical_fraction']:reasons.append('flatline')
    for key,arr,limit in [('transient_z',x,q['transient_robust_z']),('derivative_z',np.diff(x),q['derivative_robust_z'])]:
        med=np.median(arr);scale=max(1.,1.4826*np.median(np.abs(arr-med)))
        measures[key]=float(np.max(np.abs(arr-med))/scale)
        if measures[key]>limit:reasons.append(key)
    f,p=signal.welch(signal.detrend(x),fs=fs,nperseg=round(fs),noverlap=round(fs/2))
    measures['high_frequency_ratio']=_band(f,p,30,45)/max(_band(f,p,8,30),1e-20)
    measures['line_noise_ratio']=_band(f,p,48,53)/max(_band(f,p,1,45),1e-20)
    if measures['high_frequency_ratio']>q['high_frequency_ratio_max']:reasons.append('high_frequency_suspect')
    if measures['line_noise_ratio']>q['line_noise_ratio_max']:reasons.append('line_noise_suspect')
    return reasons,measures

def manual_status(row):
    reasons=[];pending=[]
    values={'decision':{'unreviewed','keep','exclude'},'task_compliance':{'unknown','yes','no'},
        'actual_movement':{'unknown','not_observed','yes'},'signal_issue':{'unknown','no_concern','concern'}}
    defaults=dict(decision='unreviewed',task_compliance='unknown',actual_movement='unknown',signal_issue='unknown')
    for k,allowed in values.items():
        if row.get(k,defaults[k]) not in allowed:raise ValueError('复核字段无效：'+k)
    if row.get('decision')=='exclude':reasons.append('manual_exclude')
    for k,bad in [('task_compliance','no'),('actual_movement','yes'),('signal_issue','concern')]:
        if row.get(k)==bad:reasons.append(k+':'+bad)
    for k,ok in [('decision','keep'),('task_compliance','yes'),('actual_movement','not_observed'),('signal_issue','no_concern')]:
        if row.get(k)!=ok:pending.append(k+':'+row.get(k,defaults[k]))
    if not row.get('reviewer','').strip():pending.append('reviewer:unknown')
    return reasons,pending

def load_review(path):
    if not Path(path).exists():return {}
    with Path(path).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    if len(set(r['trial_id'] for r in rows))!=len(rows):raise ValueError('复核表试次编号重复')
    for row in rows:manual_status(row)
    return {r['trial_id']:r for r in rows}

def _bounds(e,n):
    try:
        a=int(e['start_frame']);b=int(e['end_frame'])
        if not 0<=a<b<=n:return None
        return a,b
    except (KeyError,ValueError,TypeError):return None

def mapping_record(meta,reported_names,run,correction=False):
    old=meta.get('actual_channel_names') or meta.get('physical_channels') or meta.get('channels') or list(reported_names)
    return dict(schema='physical_mapping_correction_v2',analysis_version=ANALYSIS_VERSION,
        source='repository data/channel_map.json wide16_v1; RC8 TASKS and transport verified',actual_layout='广域脑电',
        reason=('用户确认所有历史会话实际均为广域接法；软件运动意图选项为错误元数据。按原始硬件列重新提取，未重排或修改原始采样。'
            if correction or old!=CHANNELS else '本次会话逐项确认广域实际接线。'),
        original_metadata_channels=old,analyzer_received_names=list(reported_names),corrected_channel_names=CHANNELS,
        channels=[{**r,'original_electrode':old[r['raw_column_index']] if len(old)==16 else 'unknown'} for r in wiring_rows()],
        reference=run.get('wiring_confirmation') or dict(ref_site='unknown',rld_site='unknown',
            platform_expected_ref='左耳垂/乳突附近；不能作为历史实际接法的已确认事实',reference_method='acquisition_REF; actual site not documented'),
        raw_samples_modified=False,correction_applied=bool(correction or old!=CHANNELS))

def fit_classifier(X,y):
    mean=X.mean(0);scale=X.std(0);scale=np.where(scale<1e-8,1,scale);z=(X-mean)/scale
    m0=z[y==0].mean(0);m1=z[y==1].mean(0)
    centered=np.vstack((z[y==0]-m0,z[y==1]-m1));cov=centered.T@centered/max(len(y)-2,1)
    cov=.8*cov+.2*np.eye(X.shape[1])*max(float(np.trace(cov))/X.shape[1],1e-6)
    w=np.linalg.solve(cov,m1-m0)
    return dict(mean=mean.tolist(),scale=scale.tolist(),weights=w.tolist(),bias=-.5*float((m0+m1)@w),
        threshold=0.,algorithm='fixed_shrinkage_LDA_log_mu_beta_power',probability_calibrated=False)

def analyze_session(folder,data,events,fs,channel_names,run,meta,review,source_gate=None,correction=False):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);raw=np.asarray(data)
    if fs!=250 or raw.ndim!=2 or raw.shape[1]!=16:raise ValueError('需要250Hz、原始N×16硬件顺序数据')
    if run.get('schema') not in ('ankle_mi_run_v1','ankle_mi_run_v2'):raise ValueError('不是已知的踝背屈任务，不将其他任务重新命名')
    modern=run.get('schema')=='ankle_mi_run_v2'
    if modern and (run.get('analysis_config')!=ANALYSIS or run.get('analysis_config_sha256')!=config_hash()):
        raise ValueError('本会话冻结的分析配置与当前版本不同；请使用对应版本分析，不自动更改窗口')
    if modern and (run.get('task_definition',{}).get('action')!='ankle_dorsiflexion' or run.get('side') not in ('left','right')):
        raise ValueError('任务内容或侧别不匹配；不得把其他任务改名为踝背屈')
    source=meta.get('verified_source_mode',meta.get('source','UNKNOWN'))
    mapping=mapping_record(meta,channel_names,run,correction)
    _json(folder/'channel_mapping_corrected.json',mapping);_csv(folder/'channel_mapping_corrected.csv',mapping['channels'],list(mapping['channels'][0]))
    _json(folder/'analysis_config.json',ANALYSIS)
    _json(folder/'task_definition.json',run.get('task_definition') or dict(action='ankle_dorsiflexion',side=run.get('side','unknown'),historical=True))
    _json(folder/'metadata_corrected.json',{**meta,'channels':CHANNELS,'actual_channel_names':CHANNELS,'physical_channels':CHANNELS,
        'physical_layout':'广域脑电','analysis_version':ANALYSIS_VERSION,'raw_column_order_unchanged':True,
        'metadata_correction_reason':mapping['reason'],'original_metadata_retained':True})
    gate=list(source_gate or [])
    if source!='HUMAN_VALIDATION':gate.append('source:'+str(source))
    if run.get('rehearsal_only') or run.get('fast_mode'):gate.append('rehearsal_only')
    if modern and not (run.get('wiring_confirmation') or {}).get('confirmed',False):gate.append('wiring_unconfirmed')
    if run.get('side') not in ('left','right'):gate.append('side_unknown')
    by_code={};duplicates=set()
    for e in events:
        code=str(e.get('code',''))
        if code in by_code:duplicates.add(code)
        by_code[code]=e
    rows=[];class_rows=[];feature_vectors=[];feature_ids=[];ys=[];blocks=[];epochs=[]
    for trial in run['trials']:
        tid=trial['trial_id'];label=trial['label'];block=int(trial['block'])
        if label not in LABELS or trial.get('side',run.get('side'))!=run.get('side'):raise ValueError('试次标签或侧别冲突')
        if tid in [x['trial_id'] for x in rows]:raise ValueError('计划中的试次编号重复')
        task_code=trial['phase_code'];ev=by_code.get(task_code,{});bounds=_bounds(ev,len(raw));reasons=[]
        expected=tid+('_REST' if label=='rest' else '_MI')
        if task_code!=expected or ev.get('model_label')!=label:reasons.append('task_instruction_label_mismatch')
        if task_code in duplicates:reasons.append('duplicate_task_event')
        if any(e.get('transport_excluded') for code,e in by_code.items() if code.startswith(tid+'_')):
            reasons.append('rc8_transport_trial_excluded')
        if not bounds or bounds[1]-bounds[0]<round(8*fs):reasons.append('missing_or_short_task')
        manual=review.get(tid,{})
        mr,mp=manual_status(manual)
        row=dict(subject_id=meta.get('subject_id','unknown'),session_id=meta.get('session_id',meta.get('started_at','unknown')),
            trial_id=tid,block=block,instruction_label=label,prediction_label='',side=run.get('side','unknown'),
            electrode='Cz',hardware_channel='CH15',raw_column_index=15,reference_site=mapping['reference'].get('ref_site','unknown'),
            analysis_kind='precue_baseline_corrected' if modern else 'exploratory_task_power_no_baseline',
            manual_review=manual.get('decision','unreviewed'),task_compliance=manual.get('task_compliance','unknown'),
            actual_movement=manual.get('actual_movement','unknown'),signal_issue=manual.get('signal_issue','unknown'),
            reviewer=manual.get('reviewer',''),review_notes=manual.get('notes',manual.get('reason','')),
            baseline_start_frame=None,baseline_stop_frame=None,task_start_frame=None,task_stop_frame=None,
            baseline_beta_power=None,task_beta_power=None,beta_change_db=None,
            baseline_mu_power=None,task_mu_power=None,mu_change_db=None,task_beta_log10_db=None,task_mu_log10_db=None)
        task=None;baseline=None;task_power=None;baseline_power=None;qm={}
        if bounds and bounds[1]-bounds[0]>=round(8*fs) and not source_gate and 'rc8_transport_trial_excluded' not in reasons:
            a,b=bounds;task=raw[a:b];row.update(task_start_frame=a+250,task_stop_frame=a+1750)
            qr,qm=qc_channel(task[:,15],fs);reasons.extend('task:'+r for r in qr)
            if not qr:
                task_power=band_powers(task[:,15],fs,ANALYSIS['task_window_s'])
                if any(v<=0 or not np.isfinite(v) for v in task_power.values()):reasons.append('invalid_task_power');task_power=None
        if modern:
            be=by_code.get(tid+'_BASELINE',{});ce=by_code.get(tid+'_CUE',{});bb=_bounds(be,len(raw));cb=_bounds(ce,len(raw))
            if tid+'_BASELINE' in duplicates or tid+'_CUE' in duplicates:reasons.append('duplicate_baseline_or_cue')
            if not bb or not cb or not bounds or not (bb[1]<=cb[0]<cb[1]<=bounds[0]):reasons.append('missing_or_invalid_precue_baseline')
            elif bb[1]-bb[0]<round(2.9*fs):reasons.append('short_baseline')
            elif be.get('model_label','exclude')!='exclude':reasons.append('baseline_label_leak')
            elif not source_gate and 'rc8_transport_trial_excluded' not in reasons:
                a,b=bb;baseline=raw[a:b];row.update(baseline_start_frame=a+125,baseline_stop_frame=a+625)
                qr,bm=qc_channel(baseline[:,15],fs);qm.update({'baseline_'+k:v for k,v in bm.items()});reasons.extend('baseline:'+r for r in qr)
                if not qr:
                    baseline_power=band_powers(baseline[:,15],fs,ANALYSIS['baseline_window_s'])
                    if any(v<=0 or not np.isfinite(v) for v in baseline_power.values()):reasons.append('invalid_baseline_power');baseline_power=None
        for band in ('beta','mu'):
            if task_power:
                row['task_'+band+'_power']=task_power[band];row['task_'+band+'_log10_db']=float(10*np.log10(task_power[band]))
            if baseline_power:row['baseline_'+band+'_power']=baseline_power[band]
            if task_power and baseline_power:row[band+'_change_db']=float(10*np.log10(task_power[band]/baseline_power[band]))
        hard=reasons+mr+gate
        state='excluded' if hard else 'pending_review' if mp else 'included'
        row.update(inclusion_status=state,included=int(state=='included'),exclusion_reason=';'.join(hard),
            pending_reason=';'.join(mp),automatic_qc='FLAGGED' if reasons else 'SCREEN_PASS_NOT_ARTIFACT_FREE',qc_measures=json.dumps(qm),
            baseline_available=bool(baseline_power),analysis_version=ANALYSIS_VERSION)
        rows.append(row)
        # Classification is separate: complete trials, one vector each, block holdout.
        cr=dict(trial_id=tid,block=block,instruction_label=label,included=0,reason='')
        c_reasons=list(hard)+mp
        if task is not None:
            for ch in (3,11):
                qr,_=qc_channel(task[:,ch],fs);c_reasons.extend(f'CH{ch}:'+q for q in qr)
        else:c_reasons.append('missing_task')
        if not c_reasons:
            powers=[band_powers(task[:,ch],fs,ANALYSIS['task_window_s']) for ch in (3,15,11)]
            fv=[float(np.log(max(power[band],1e-20))) for band in ('mu','beta') for power in powers]
            feature_vectors.append(fv);feature_ids.append(tid);ys.append(LABELS.index(label));blocks.append(block)
            epochs.append(task[250:1750].T.astype(np.float32));cr['included']=1
        cr['reason']=';'.join(c_reasons);class_rows.append(cr)
    _csv(folder/'neural_trials.csv',rows,list(rows[0]) if rows else ['trial_id','inclusion_status'])
    _csv(folder/'classification_trials.csv',class_rows,['trial_id','block','instruction_label','included','reason'])
    np.savez_compressed(folder/'corrected_task_epochs.npz',X=np.stack(epochs) if epochs else np.empty((0,16,1500)),
        ch_names=np.array(CHANNELS),hardware_index=np.arange(16),trial_id=np.array(feature_ids,dtype=str),
        instruction_label=np.array([LABELS[y] for y in ys],dtype=str),block=np.array(blocks),fs=fs,unit='ADC_count',
        side=run.get('side','unknown'),task='ankle_dorsiflexion',classification_review_qualified_only=True)
    summaries=[]
    for band in ('beta','mu'):
        metric=band+'_change_db' if modern else 'task_'+band+'_log10_db'
        for label in LABELS:
            selected=[r for r in rows if r['instruction_label']==label]
            vals=[r[metric] for r in selected if r['included'] and r[metric] is not None]
            summaries.append(dict(subject_id=meta.get('subject_id','unknown'),side=run.get('side','unknown'),condition=label,
                electrode='Cz',band=band,metric=metric,n_total=len(selected),n_included=len(vals),
                n_pending=sum(r['inclusion_status']=='pending_review' for r in selected),n_excluded=sum(r['inclusion_status']=='excluded' for r in selected),
                mean=float(np.mean(vals)) if vals else None,median=float(np.median(vals)) if vals else None,
                sd=float(np.std(vals,ddof=1)) if len(vals)>1 else None))
    contrasts={}
    for band in ('beta','mu'):
        a,b=[s for s in summaries if s['band']==band]
        contrasts[band]=None if a['mean'] is None or b['mean'] is None else b['mean']-a['mean']
    _csv(folder/'neural_subject_summary.csv',summaries,list(summaries[0]))
    result=dict(analysis_version=ANALYSIS_VERSION,analysis_config_sha256=config_hash(),source=source,
        analysis_kind='precue_baseline_corrected' if modern else 'exploratory_task_power_no_baseline',
        trial_count=len(rows),included=sum(r['included'] for r in rows),pending=sum(r['inclusion_status']=='pending_review' for r in rows),
        session_exclusion_reasons=gate,power_computed_trials=sum(r['task_beta_power'] is not None for r in rows),
        subject_id=meta.get('subject_id','unknown'),side=run.get('side','unknown'),primary='Cz beta 13–30 Hz',
        supplementary='Cz mu 8–13 Hz',condition_summaries=summaries,mi_minus_rest_db=contrasts,
        significance='NOT_TESTED',clinical_interpretation=False,real_time_closed_loop=False,
        limitations=['任务提示标签并非直接测得的自然运动意图。','信号筛查与人工复核不能证明没有EMG；本任务未新增EMG。',
            '历史无提示前基线时只比较任务功率，不能解释为ERD。','ADC计数未换算成微伏；绝对功率不用于跨硬件/参考比较。',
            '主机事件不是光电测量的实际屏幕起始；两类按相同固定窗口比较。',
            '单试次对数比可受基线估计方差影响；必须比较静息与想象，不单看负值。',
            '健康志愿者踝背屈想象，不用于帕金森冻结诊断、疗效或实时闭环结论。'])
    _json(folder/'neural_summary.json',result)
    X=np.asarray(feature_vectors);y=np.asarray(ys);block=np.asarray(blocks);train=block<3;test=block==3
    classifier=dict(analysis_version=ANALYSIS_VERSION,evaluation='NOT_EVALUATED',balanced_accuracy=None,
        train_blocks=[1,2],test_blocks=[3],one_feature_vector_per_trial=True,
        labels=LABELS,label_basis='task_instruction',prediction_is_separate=True,
        reason='需完成逐轮复核且前两块每类至少8轮、第3块每类至少4轮；模拟/未通过质控不报真人成绩。')
    if not gate and all(np.sum(train&(y==c))>=8 and np.sum(test&(y==c))>=4 for c in (0,1)):
        model=fit_classifier(X[train],y[train]);score=((X[test]-model['mean'])/model['scale'])@np.array(model['weights'])+model['bias'];pred=(score>=0).astype(int)
        cm=np.zeros((2,2),int)
        for truth,guess in zip(y[test],pred):cm[truth,guess]+=1
        classifier.update(evaluation='SAME_SUBJECT_BLOCK_HOLDOUT',balanced_accuracy=float(np.mean(np.diag(cm)/cm.sum(axis=1))),confusion_matrix=cm.tolist(),reason='')
        model.update(channel_names=CHANNELS,feature_electrodes=['C3','Cz','C4'],hardware_indices=[3,15,11],
            train_trial_ids=np.array(feature_ids)[train].tolist(),test_trial_ids=np.array(feature_ids)[test].tolist())
        _json(folder/'classification_model.json',model)
        _csv(folder/'classification_predictions.csv',[dict(trial_id=tid,instruction_label=LABELS[int(truth)],prediction_label=LABELS[int(pr)],score=float(sc))
            for tid,truth,pr,sc in zip(np.array(feature_ids)[test],y[test],pred,score)],['trial_id','instruction_label','prediction_label','score'])
    _json(folder/'classification_summary.json',classifier)
    result['summary_cn']=f"神经指标：纳入{result['included']}/{len(rows)}轮，待复核{result['pending']}轮；"+(
        '时序或完整性质控未通过，仅修正映射与审计，未计算频带功率。' if source_gate else
        '提示前基线校正。' if modern else '历史任务功率探索，非ERD。')
    _json(folder/'neural_summary.json',result)
    body='<h1>踝背屈想象神经指标</h1><p>'+html.escape(result['summary_cn'])+'</p><p>Beta为主，Mu为补充；负值为相对基线功率下降。应比较想象与静息的变化。未预设ERD或显著性。</p>'
    body+='<p>动作、任务遵循或信号复核未知的轮次不纳入汇总。筛查通过不等于无肌电。模拟数据不报真人结论。</p>'
    for label,payload in [('神经指标',result),('独立分类结果',classifier)]:body+='<h2>'+label+'</h2><pre>'+html.escape(json.dumps(payload,ensure_ascii=False,indent=2))+'</pre>'
    (folder/'神经指标报告.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font-family:Microsoft YaHei,sans-serif;max-width:1000px;margin:35px auto;line-height:1.7}pre{white-space:pre-wrap}</style>'+body,encoding='utf-8')
    _json(folder/'analysis_provenance.json',dict(version=ANALYSIS_VERSION,implementation_version=VERSION,plugin_sha256=digest(__file__),
        config_sha256=config_hash(),created_at=datetime.now().astimezone().isoformat(),source_gates=gate,
        review_sha256=digest(folder/'review_snapshot.csv') if (folder/'review_snapshot.csv').exists() else None,
        raw_samples_modified=False))
    return result

def analyze(ctx,data,events,fs,channel_names):
    source=Path(ctx.session_dir);run=json.loads((source/'mi_run.json').read_text(encoding='utf-8'))
    meta=json.loads((source/'metadata.json').read_text(encoding='utf-8'))
    if ctx.is_simulation:meta['verified_source_mode']='SIMULATED'
    dest=source/'neural_initial_v2';dest.mkdir(exist_ok=False)
    review=load_review(source/'mi_trial_review.csv')
    _csv(dest/'review_snapshot.csv',list(review.values()),REVIEW_FIELDS)
    # Host only dispatches this callback after its timing/engineering gates passed.
    return analyze_session(dest,data,events,fs,channel_names,run,meta,review)
