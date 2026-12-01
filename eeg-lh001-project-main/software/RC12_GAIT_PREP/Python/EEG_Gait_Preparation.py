"""RC12 gait preparation: real device clock, manual gates, immutable raw capture.

The participant task is preparation to execute one step, not foot imagery or
freezing diagnosis. There is no actuator control or simulated-EEG fallback.
"""
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
from collections import deque
import csv
import hashlib
import json
import os
import queue
import secrets
import shutil
import threading
import time
import traceback
import zipfile

from EEG_Timing_Test import Receiver, save
from EEG_RLD_Suite import archive
from EEG_Alpha_Fixed import guard_state, guard_frame
from eeg_http import request, HTTP_EVENTS
from eeg_timing_control import REVISION, validate, apply_profile, same_config
from eeg_rld_control import apply_command
from eeg_timing_analysis import read_raw
from eeg_gaitprep_protocol import (VERSION, MAPPINGS, BASELINE_ID, REVIEW_FIELDS,
    validate_settings, make_plan, planned_duration_seconds, instruction_text, blank_reviews, SUPPORTED_PROTOCOLS, duration_summary)

ROOT = Path(__file__).resolve().parent
UI_VERSION = '1.4.0'
from eeg_gaitprep_ui import (INSTRUCTION_REVISION, STEP_KEYS, step_geometry,
    load_preferences, save_preferences, FreshPressGate, teaching_pages, screen_fonts)
TIMING_NOTICE = ('事件为屏幕刷新软件确认和HTTP设备时标包围，不是光电触发；'
    '保留全部8槽时标，按实际采样率分析。不能据此声称毫秒级脑—足领先或实时闭环有效。')


def write_reviews(path, rows):
    """Atomic review update; a previous completed review remains recoverable."""
    path = Path(path)
    if path.exists():
        history = path.parent / 'review_history'; history.mkdir(exist_ok=True)
        shutil.copy2(path, history / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + secrets.token_hex(4) + '.csv'))
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_FIELDS, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)
    temp.replace(path)


def qc_for_mapping(result, channels):
    """The underlying QC computes by hardware column; only labels are changed."""
    result['channels'] = [dict(row, electrode=channels[row['channel']]) for row in result['channels']]
    for epoch in result.get('epochs', []):
        epoch['channels'] = [dict(row,electrode=channels[row['channel']]) for row in epoch.get('channels', [])]
    result['gait_primary'] = 'Cz'
    result['gait_ready'] = bool(not result.get('live_only') and not result.get('issues') and
        any(r['electrode'] == 'Cz' and r['usable'] for r in result['channels']))
    result['support_ready'] = {name: any(r['electrode'] == name and r['usable']
        for r in result['channels']) for name in ('C3', 'C4')}
    result.pop('mi_ready', None); result.pop('alpha_ready', None)
    result['required_mi_channels'] = []
    result['required_alpha_channels'] = []
    result['recommendation'] = '本项目Cz为预定主通道；C3/C4单独报告。通过为操作性筛查，不证明神经来源。'
    return result


def source_snapshot(folder):
    dest = folder / 'source_snapshot'; dest.mkdir()
    files = ['EEG_Gait_Preparation.py', 'eeg_gaitprep_protocol.py', 'eeg_gaitprep_analysis.py',
             'eeg_gaitprep_longitudinal.py', 'EEG_Timing_Test.py', 'eeg_timing_analysis.py',
             'eeg_timing_control.py', 'EEG_Alpha_Fixed.py', 'eeg_bridge_qc.py',
             'EEG_PLATFORM_V20_CAPTURE.py', 'EEG_PLATFORM_V19_1_RESEARCH.py',
             'eeg_managed_plugins.py', 'PLUGIN_RELEASE_MANIFEST.json',
             'eeg_gaitprep_ui.py', 'eeg_alpha_analysis.py', 'eeg_rld_control.py', 'eeg_http.py',
             'eeg_plugins/PLUGIN_GaitPreparation_RC12.py']
    hashes = {}
    for name in files:
        src = ROOT / name
        if src.exists():
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / name); hashes[name] = hashlib.sha256(src.read_bytes()).hexdigest()
    save(folder / 'source_sha256.json', hashes)


def run_capture(kind, settings, parent, stop, emit, display, gate, *, metrics=None,
                marker_queue=None, prechecks=None, host='192.168.4.1', port=9001, status_port=80):
    """display(name, seconds, trial)->ack; gate(name, trial, monitor)->ack.

    A gate callback must call monitor periodically while awaiting the operator.
    No gate occurs inside a baseline/preparation analysis window.
    """
    if kind not in ('QC', 'GAIT'): raise ValueError('未知任务')
    settings = validate_settings(settings)
    settings.update(plugin_ui_version=UI_VERSION, instruction_revision=INSTRUCTION_REVISION,
        step_geometry=step_geometry(settings), execution_screen_policy='identical_GO_both_conditions',
        recovery_screen_policy='condition_specific_after_analysis_windows')
    from eeg_gaitprep_analysis import ANALYSIS_CONFIG, config_hash
    from eeg_gaitprep_longitudinal import MODEL_CONFIG, config_hash as model_config_hash
    folder = Path(parent) / (kind + '_' + settings['subject_id'] + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True, exist_ok=False)
    capture = folder / 'capture'; capture.mkdir()
    channels = list(MAPPINGS[settings['mapping_id']]['channels'])
    seed = secrets.randbits(32)
    trials = make_plan(seed, settings['mode'], settings['purpose']) if kind == 'GAIT' else []
    protocol = dict(settings, version=VERSION, task=kind, source='HUMAN_VALIDATION',
        date=datetime.now().astimezone().date().isoformat(), created_at=datetime.now().astimezone().isoformat(),
        baseline_id=BASELINE_ID, gain=12, expected_profile=2, channels=channels,
        reference=dict(reference_location=settings['reference_site'], rld_location='AFz/GND', rld_active=False),
        channel_map=[dict(channel=i, hardware_number=i+1, electrode=n, slot=i % 8) for i,n in enumerate(channels)],
        mapping_confirmation='operator physical wiring confirmation; no automatic task-based remapping',
        seed=seed, trials=trials, complete=False, error='', cues=[], gates=[], status_samples=[],
        operator_observations=[], analysis_config=ANALYSIS_CONFIG, analysis_config_sha256=config_hash(),
        longitudinal_model_config=MODEL_CONFIG, longitudinal_model_config_sha256=model_config_hash(),
        planned_minimum_seconds=35 if kind == 'QC' else planned_duration_seconds(trials, rest_every_trials=settings['rest_every_trials']),
        timing_limitation=TIMING_NOTICE, prechecks=prechecks or {},
        feet_recorded=False, emg_recorded=False, classifier_output_available=False,
        cue_actuator_control=False, raw_samples_modified=False)
    source_snapshot(folder)
    if trials: write_reviews(folder / 'trial_reviews.csv', blank_reviews(trials))
    def persist(): save(folder / 'protocol.json', protocol)
    persist()
    rx = None; initial = base = result = None
    began = time.monotonic(); current = dict(phase='', index=None)
    samples = deque(maxlen=4000); lock = threading.Lock(); last_metric = [0.]
    device = SimpleNamespace(host=host, status_port=status_port, recording_status=lambda: dict(active=False))
    def drain_marks():
        if marker_queue is None: return
        while True:
            try: item = marker_queue.get_nowait()
            except queue.Empty: break
            item = dict(item, phase=current['phase'], trial_index=current['index'])
            protocol['operator_observations'].append(item)
            if current['index'] is not None:
                trials[current['index']].setdefault('operator_marks', []).append(item)
            persist()
    def check_frame(frame):
        guard_frame(frame)
        with lock: samples.append(frame)
    def monitor():
        drain_marks()
        if stop.is_set(): raise InterruptedError('操作者停止；保留已收到的原始数据。')
        if rx:
            frame, error = rx.snapshot()
            if error: raise RuntimeError(error)
            if frame: guard_frame(frame)
            return frame
    def state(position):
        value = guard_state(request(host, status_port), base)
        if value.get('afe_pga_gain') != 12: raise ValueError('实际设备增益必须为12。')
        protocol['status_samples'].append(dict(phase=current['phase'], trial_index=current['index'], position=position, status=value))
        return value
    def wait_target(target, seconds):
        deadline = time.monotonic() + seconds + 15
        last = None
        while True:
            frame = monitor()
            if frame and frame[2] >= target: return
            if frame:
                remain = max(0, int((target-frame[2])/1e6)+1)
                if remain != last:
                    emit(f"{current['phase']}：约{remain}秒"); last = remain
            if kind == 'QC' and metrics and time.monotonic()-last_metric[0] >= 2:
                from eeg_bridge_qc import live_metrics
                with lock: rows = list(samples)
                if rows: metrics(qc_for_mapping(live_metrics(rows, gain=base['afe_pga_gain']), channels))
                last_metric[0] = time.monotonic()
            if time.monotonic() > deadline: raise TimeoutError('设备有效时长不足，保存并停止。')
            stop.wait(.04)
    def phase(name, seconds, trial=None):
        drain_marks(); current.update(phase=name, index=trial['index'] if trial else None)
        before = state('before')
        ack = display(name, seconds, trial)
        if not isinstance(ack, dict) or not ack.get('host_render_ack_ns'):
            raise RuntimeError('没有屏幕软件刷新确认；本段无有效刺激起点。')
        after = state('after_display'); frame = monitor()
        if not frame: raise RuntimeError('没有有效脑电帧。')
        start = max(int(after['uptime_us']), int(frame[2])); end = start + round(seconds*1e6)
        protocol['cues'].append(dict(name=name, trial_index=current['index'], seconds=seconds,
            device_before_us=int(before['uptime_us']), device_after_us=int(after['uptime_us']),
            analysis_start_us=start, analysis_end_us=end, display_ack=ack))
        persist(); wait_target(end, seconds); state('end'); persist()
        return start, end
    def manual_gate(name, trial=None):
        current.update(phase=name, index=trial['index'] if trial else None)
        start = time.perf_counter_ns()
        ack = gate(name, trial, monitor)
        monitor(); state('gate_end')
        protocol['gates'].append(dict(name=name, trial_index=current['index'], host_start_ns=start,
            host_end_ns=time.perf_counter_ns(), ack=ack)); persist()
    try:
        monitor()
        if kind == 'GAIT':
            q = (prechecks or {}).get('qc_result', {})
            if (prechecks or {}).get('gait_ready') is not True or q.get('gait_ready') is not True or q.get('gain') != 12:
                raise ValueError('缺少本次佩戴的合格Cz质控；请先运行35秒质控。')
        initial = request(host, status_port); protocol['device_before_control'] = initial; persist()
        if initial.get('fw_revision') != REVISION: raise ValueError('本程序要求RC12固件，当前设备不匹配。')
        if initial.get('afe_pga_gain') != 12: raise ValueError('设备未报告12倍增益；不自动修改或猜测增益。')
        off = apply_command(device, 'off'); validate(off)
        base = apply_profile(host, 2, status_port)
        if not same_config(off, base) or base.get('reverse_scan') or base.get('discard_first'):
            raise ValueError('采集固定配置发生变化，或非正向扫描/保留首转换。')
        guard_state(base, base); protocol['device_initial'] = base; persist()
        rx = Receiver(host, port, capture, emit, frame_guard=check_frame)
        rx.thread.start()
        if not rx.ready.wait(6): raise TimeoutError('未收到数据；请连接脑电板热点并关闭其他采集窗口。')
        monitor()
        if kind == 'QC':
            phase('QC_READY', 5)
            start, end = phase('QC', 30)
            protocol.update(analysis_start_us=start, analysis_end_us=end)
        else:
            for trial in trials:
                if trial['index'] % settings['rest_every_trials'] == 0:
                    if trial['index']: phase('SEATED_REST', 60)
                    manual_gate('STAND_READY', trial)
                else: manual_gate('RESET_READY', trial)
                current.update(phase='TRIAL_START', index=trial['index'])
                trial['device_before'] = state('trial_before')
                emit(f"第{trial['index']+1}/{len(trials)}轮；块{trial['block']}；{trial['role']}")
                phase('SETTLE', 2, trial)
                start, end = phase('BASELINE', 3, trial)
                trial.update(baseline_start_us=start, baseline_end_us=end); persist()
                phase('CUE', 2, trial)
                start, end = phase('PREPARATION', trial['prepare_seconds'], trial)
                trial.update(preparation_start_us=start, preparation_end_us=end); persist()
                start, end = phase('GO', 3, trial)
                trial.update(go_start_us=start, go_end_us=end); persist()
                phase('RECOVERY', 5, trial)
                trial['device_after'] = state('trial_after'); trial['complete'] = True; persist()
            # Final return has the same manual check as all intermediate trials.
            manual_gate('END_SAFE', trials[-1])
        drain_marks(); protocol['complete'] = True
    except Exception as ex:
        protocol.update(complete=False, error=type(ex).__name__ + ': ' + str(ex), traceback=traceback.format_exc())
        emit('停止并保留：' + str(ex))
    finally:
        if rx:
            try: rx.close(); protocol['transport'] = rx.report
            except Exception as ex: protocol['complete'] = False; protocol['error'] += ';关闭接收：' + str(ex)
            if rx.report.get('error'): protocol['complete'] = False; protocol['error'] += ';' + rx.report['error']
        if base:
            try: protocol['last_capture_status'] = guard_state(request(host,status_port), base)
            except Exception as ex: protocol['complete'] = False; protocol['error'] += ';末状态：' + str(ex)
        if initial and initial.get('fw_revision') == REVISION:
            try:
                final = apply_command(device, 'off'); protocol['device_final'] = final
                if base: guard_state(final, base, closing=True)
                protocol['off_confirmed'] = final.get('rld_drive_enabled') is False and final.get('rld_head_readback',-1)&15 == 1
            except Exception as ex: protocol['complete'] = False; protocol['error'] += ';RLD关闭确认：' + str(ex)
        protocol.update(actual_wall_seconds=time.monotonic()-began, ended_at=datetime.now().astimezone().isoformat(),
            http_events=[dict(x) for x in HTTP_EVENTS if x['monotonic'] >= began])
        persist()
        with (folder/'events.csv').open('w',encoding='utf-8-sig',newline='') as f:
            fields=['name','trial_index','seconds','device_before_us','device_after_us','analysis_start_us','analysis_end_us']
            writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(protocol['cues'])
        try:
            if kind == 'QC' and protocol.get('analysis_start_us') and base:
                from eeg_bridge_qc import summarize
                result = qc_for_mapping(summarize(read_raw(capture/'raw_eg23.bin'),
                    protocol['analysis_start_us'],protocol['analysis_end_us'],gain=base['afe_pga_gain']), channels)
                result['protocol_complete'] = protocol['complete']
                if not protocol['complete']: result['gait_ready'] = False
                save(folder/'qc_summary.json', result)
                if metrics: metrics(result)
            elif kind == 'GAIT':
                from eeg_gaitprep_analysis import analyze
                result = analyze(folder)
        except Exception:
            protocol['analysis_error'] = traceback.format_exc(); persist()
            emit('分析未完成，原始数据已保留，请查看protocol.json。')
        try:
            dest = archive(folder); emit('数据已保存：'+str(dest))
        except Exception as ex:
            dest = None; protocol['archive_error'] = str(ex); persist()
            emit('原始文件夹已保存，但ZIP打包失败：'+str(folder)+'；'+str(ex))
    return dict(folder=str(folder),zip=str(dest) if dest else None,protocol=protocol,result=result)


def export_review_bundle(folder):
    """New snapshot ZIP; never replace original acquisition ZIP or its manifest."""
    folder=Path(folder)
    if not (folder/'protocol.json').is_file():raise ValueError('请选择会话根目录。')
    dest=folder.parent/(folder.name+'_REVIEWED_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+secrets.token_hex(4)+'.zip')
    files=sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix not in ('.zip','.tmp','.pyc') and '__pycache__' not in p.parts)
    manifest={p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,folder.name+'/'+p.relative_to(folder).as_posix())
        z.writestr(folder.name+'/review_export_manifest.json',json.dumps(dict(files=manifest,raw_modified=False,
            note='本清单对应当前复核导出；manifest.json保留采集结束时的原始快照。'),ensure_ascii=False,indent=2))
    return dest


def participant_text(name, trial, side):
    """Baseline, preparation and GO remain identical between conditions."""
    if name in ('BASELINE','PREPARATION','SETTLE','QC'): return '+', ''
    foot = '右脚' if side == 'right' else '左脚'
    label=(trial or {}).get('label')
    if name=='GUIDE_PAGE':return trial['title'],trial['text']
    if name == 'CUE':
        return ('准备迈步', f'现在不动。等「执行」出现，再用{foot}迈到目标脚印。') if label=='prepare_step' else ('继续静站','整轮不迈步。出现「执行」也继续站立。')
    if name == 'RECOVERY':
        return ('返回起点',f'把{foot}放回起始脚印，另一脚留在原位。\n站稳后等待下一轮。') if label=='prepare_step' else ('放松静站','本轮不需要返回。双脚留在起始脚印，正常呼吸。')
    return {
        'GO': ('执行',''),
        'SEATED_REST': ('坐下休息','至少60秒；结束后由操作者协助重新站稳。'),
        'QC_READY': ('准备质控','安静站稳，看加号；不调电极、不说话、不咬牙。'),
        'STAND_READY': ('准备开始','双脚放在起始脚印，面向前方。\n操作者确认站稳后继续。'),
        'RESET_READY': ('下一轮准备','双脚在起始脚印，放松、站稳。\n操作者确认后继续。'),
        'END_SAFE': ('任务结束','请安全坐下，操作者确认后保存。'),
    }.get(name,(name,''))


def create_panel(parent, host_context=None, *, on_acquire=None, on_release=None,
                 on_busy=None, get_host_context=None):
    """Embed the full experiment in one existing Tk application.

    Host callbacks run on the Tk thread. on_acquire releases the host receiver;
    on_release restores it only after capture and saving have returned. The host
    must honor can_close() before navigating away or destroying this panel.
    A missing ear-side location can be supplied here because older platforms
    did not save it; existing host identity/mapping/reference stay read-only.
    """
    import tkinter as tk
    from tkinter import ttk, messagebox, filedialog
    app=parent.winfo_toplevel()
    embedded=host_context is not None
    inherited=json.loads(json.dumps(host_context or {},ensure_ascii=False,allow_nan=False))
    if embedded:
        if not isinstance(inherited.get('subject_id',''),str):
            raise ValueError('统一平台受试者编号必须是文字；未设置时可留空。')
        for key in ('host','mapping_id'):
            if not isinstance(inherited.get(key),str) or not inherited[key].strip():
                raise ValueError('统一平台未提供实际设置：'+key)
        if inherited['mapping_id'] not in MAPPINGS:
            raise ValueError('统一平台接线布局不受本实验支持，不能自动改名。')
        expected=MAPPINGS[inherited['mapping_id']]['channels']
        if 'channels' in inherited and inherited['channels']!=expected:
            raise ValueError('平台硬件通道表与布局ID不一致，请先修正真实接线记录。')
    panel=ttk.Frame(parent,style='Gait.TFrame')
    style=ttk.Style(panel)
    style.configure('Gait.TFrame',background='#ffffff')
    style.configure('Gait.TLabel',background='#ffffff',foreground='#25324b',font=('Microsoft YaHei',-16))
    style.configure('Gait.TButton',font=('Microsoft YaHei',-16),padding=(10,7))
    style.configure('Gait.TRadiobutton',background='#ffffff',font=('Microsoft YaHei',-16),padding=(4,4))
    style.configure('Gait.TCheckbutton',background='#ffffff',font=('Microsoft YaHei',-15),padding=(4,5))
    style.configure('Gait.TNotebook',background='#ffffff')
    style.configure('Gait.TNotebook.Tab',font=('Microsoft YaHei',-16),padding=(14,6))
    top=ttk.Frame(panel,padding=6,style='Gait.TFrame');top.pack(fill='both',expand=True)
    ttk.Label(top,text='起步准备  '+UI_VERSION+'    先看教学 → 质控 → 采集 → 复核',style='Gait.TLabel').pack(anchor='w',pady=(0,5))
    book=ttk.Notebook(top,style='Gait.TNotebook')
    config_page=ttk.Frame(book,padding=10,style='Gait.TFrame')
    details_page=ttk.Frame(book,style='Gait.TFrame')
    guide=ttk.Frame(book,padding=10,style='Gait.TFrame')
    quality=ttk.Frame(book,padding=8,style='Gait.TFrame')
    results_page=ttk.Frame(book,padding=8,style='Gait.TFrame')
    for frame,label in [(config_page,'采集设置'),(details_page,'地贴 / 设备'),(guide,'任务说明'),(quality,'质控'),(results_page,'结果 / 复核')]:book.add(frame,text=label)
    canvas=tk.Canvas(details_page,highlightthickness=0,bg='#ffffff')
    config_scroll=ttk.Scrollbar(details_page,command=canvas.yview);config_scroll.pack(side='right',fill='y')
    canvas.configure(yscrollcommand=config_scroll.set);canvas.pack(fill='both',expand=True)
    config=ttk.Frame(canvas,padding=10,style='Gait.TFrame');config_window=canvas.create_window((0,0),window=config,anchor='nw')
    config.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')))
    def resize_config(event):
        canvas.itemconfigure(config_window,width=event.width)
        for widget in config.winfo_children():
            if isinstance(widget,ttk.Label) and widget.grid_info().get('columnspan')==4:widget.configure(wraplength=max(300,event.width-30))
    canvas.bind('<Configure>',resize_config)
    defaults=dict(subject_id='P001',day_id=datetime.now().strftime('%Y-%m-%d'),host='192.168.4.1',reference_site='',
        mapping_id='wide16_v1',side='right',mode='short',purpose='development',note='',rest_every_trials='8',
        step_distance_cm='',stance_width_cm='',floor_mark_id='',footwear_note='')
    if embedded:
        for key in ('subject_id','host','mapping_id','reference_site'):defaults[key]=str(inherited.get(key,'')).strip()
    preference_path=ROOT/'gaitprep_task_preferences.json'
    remembered=load_preferences(preference_path,defaults);defaults.update(remembered)
    variables={k:tk.StringVar(master=panel,value=v) for k,v in defaults.items()}
    controls=[];inherited_controls=[];owned_windows=[]
    locked_keys={'subject_id','host','mapping_id'} if embedded else set()
    if embedded and defaults['reference_site']:locked_keys.add('reference_site')
    def entry(row,label,key,width=30):
        ttk.Label(config,text=label,style='Gait.TLabel').grid(row=row,column=0,sticky='w',pady=4)
        widget=ttk.Entry(config,textvariable=variables[key],width=width,font=('Microsoft YaHei',-16));widget.grid(row=row,column=1,columnspan=3,sticky='ew',pady=4);controls.append(widget)
        if key in locked_keys:inherited_controls.append(widget)
    entry(0,'脚跟向前位移（cm）','step_distance_cm');entry(1,'起始双脚跟间距（cm）','stance_width_cm')
    entry(2,'地贴编号（如A）','floor_mark_id');entry(3,'鞋 / 地面备注','footwear_note');entry(4,'环境 / 电极备注','note')
    ttk.Label(config,text='先试走舒适的小步，再贴起始和目标脚印。测的是地贴目标；未测量就留空，不能当作真实步长。',style='Gait.TLabel',wraplength=650).grid(row=5,column=0,columnspan=4,sticky='w',pady=6)
    entry(6,'研究日编号','day_id');entry(7,'匿名编号','subject_id');entry(8,'设备IP','host');entry(9,'实际REF耳位','reference_site')
    def options(parent,row,label,key,items):
        ttk.Label(parent,text=label,style='Gait.TLabel').grid(row=row,column=0,sticky='w',pady=2)
        for col,(value,text) in enumerate(items,1):
            widget=ttk.Radiobutton(parent,text=text,variable=variables[key],value=value,style='Gait.TRadiobutton');widget.grid(row=row,column=col,sticky='w',padx=5);controls.append(widget)
            if key in locked_keys:inherited_controls.append(widget)
    options(config,10,'真实接线','mapping_id',[(k,'广域16' if k=='wide16_v1' else '运动意图16') for k in MAPPINGS])
    maptext=tk.StringVar();ttk.Label(config,textvariable=maptext,wraplength=700,style='Gait.TLabel').grid(row=11,column=0,columnspan=4,sticky='w',pady=6)
    confirmed=tk.BooleanVar(master=panel,value=inherited.get('wiring_confirmed') is True if embedded else False);understood=tk.BooleanVar(master=panel)
    confirmation_text='已继承平台接线确认；变更接线请回平台修改并重新打开插件' if embedded else '已核对实际接线：耳夹REF，帽AFz/GND接RLD'
    check=ttk.Checkbutton(config,text=confirmation_text,variable=confirmed,style='Gait.TCheckbutton');check.grid(row=12,column=0,columnspan=4,sticky='w');controls.append(check)
    if embedded:inherited_controls.append(check)
    ttk.Label(config,text='12倍 · NOTIFY/profile2 · RLD OFF；设置中的旧数据不会被改写。\n仅记住同一编号的侧别与地贴；质控和人工复核不继承。',style='Gait.TLabel').grid(row=13,column=0,columnspan=4,sticky='w',pady=6)
    config.columnconfigure(1,weight=1)
    summary=tk.StringVar()
    ttk.Label(config_page,textvariable=summary,style='Gait.TLabel').grid(row=0,column=0,columnspan=3,sticky='w',pady=(0,5))
    if not defaults['reference_site']:
        options(config_page,1,'补充耳位','reference_site',[('左耳垂','左耳垂'),('右耳垂','右耳垂')])
    options(config_page,2,'先迈脚','side',[('right','右脚'),('left','左脚')])
    options(config_page,3,'任务长度','mode',[('short','短版 · 8轮熟悉'),('formal','长版 · 32轮')])
    options(config_page,4,'本次用途','purpose',[('development','开发 / 熟悉'),('validation','独立日期验证')])
    options(config_page,5,'坐休安排','rest_every_trials',[('8','每8轮（默认）'),('4','每4轮（易疲劳）')])
    duration_text=tk.StringVar()
    duration_label=ttk.Label(config_page,textvariable=duration_text,style='Gait.TLabel',foreground='#2563eb')
    duration_label.grid(row=6,column=0,columnspan=3,sticky='w',pady=6)
    check2=ttk.Checkbutton(config_page,text='已理解两类规则；地贴已核对；有人观察；电池无线、无充电连线。',variable=understood,style='Gait.TCheckbutton')
    check2.grid(row=7,column=0,columnspan=3,sticky='w',pady=3);controls.append(check2)
    config_page.columnconfigure(2,weight=1)
    def wheel_config(event):
        canvas.yview_scroll(-int(event.delta/120) if abs(event.delta)>=120 else (-1 if event.delta>0 else 1),'units');return 'break'
    canvas.bind('<MouseWheel>',wheel_config)
    for w in config.winfo_children():w.bind('<MouseWheel>',wheel_config,add='+')
    guide_index=[0];guide_head=tk.StringVar()
    guide_bar=ttk.Frame(guide,style='Gait.TFrame');guide_bar.pack(fill='x')
    ttk.Label(guide_bar,textvariable=guide_head,style='Gait.TLabel').pack(side='left')
    body=tk.Text(guide,wrap='word',font=('Microsoft YaHei',-18),padx=8,pady=8,bg='#ffffff',fg='#25324b',relief='flat',height=6)
    sc=ttk.Scrollbar(guide,command=body.yview);sc.pack(side='right',fill='y');body.configure(yscrollcommand=sc.set);body.pack(fill='both',expand=True)
    def redraw(*args):
        channels=MAPPINGS[variables['mapping_id'].get()]['channels']
        maptext.set('  |  '.join(f'CH{i}={n}' for i,n in enumerate(channels)))
        ear=variables['reference_site'].get() or '请选耳位'
        summary.set(variables['subject_id'].get()+'  ·  '+('运动意图16' if variables['mapping_id'].get()=='motor16_gaitprep_v1' else '广域16')+'  ·  REF '+ear+'    地贴详见下一页')
        cadence=int(variables['rest_every_trials'].get())
        mode=variables['mode'].get();plan=make_plan(0,mode,'development')
        d=duration_summary(plan,cadence);n=d['seated_break_count'];sec=int(d['planned_minimum_duration_s'])
        duration_text.set(f'任务计时 {sec//60}分{sec%60:02d}秒 · 中途坐休{n}次×60秒\n另加35秒质控、自由阅读和站稳确认；不适立即停止。')
        pages=teaching_pages(variables['side'].get(),cadence);title,text=pages[guide_index[0]]
        guide_head.set(f'{guide_index[0]+1}/4  '+title)
        body.configure(state='normal');body.delete('1.0','end');body.insert('1.0',text);body.configure(state='disabled')
    def guide_move(delta):guide_index[0]=(guide_index[0]+delta)%4;redraw()
    ttk.Button(guide_bar,text='下一页 →',command=lambda:guide_move(1),style='Gait.TButton').pack(side='right')
    ttk.Button(guide_bar,text='← 上一页',command=lambda:guide_move(-1),style='Gait.TButton').pack(side='right')
    variables['mapping_id'].trace_add('write',lambda *a:((confirmed.set(False) if not embedded else None),redraw()))
    for key in ('side','mode','rest_every_trials','reference_site'):variables[key].trace_add('write',redraw)
    redraw()
    columns=('channel','range','rms','step','quality')
    tree=ttk.Treeview(quality,columns=columns,show='headings',height=7)
    for key,title in zip(columns,['电极 / 通道','量程峰值%','RMS µV','跳变µV','自动筛查']):tree.heading(key,text=title);tree.column(key,width=140,minwidth=90,anchor='center')
    qs=ttk.Scrollbar(quality,command=tree.yview);qs.pack(side='right',fill='y');tree.configure(yscrollcommand=qs.set);tree.pack(fill='both',expand=True)
    for i in range(16):tree.insert('','end',iid=str(i),values=(i,'—','—','—','等待'))
    tree.tag_configure('bad',foreground='#b42318');tree.tag_configure('good',foreground='#137442')
    ttk.Label(quality,text='Cz须≥5/7窗合格且无近轨；通过自动筛查仍需人工复核。',style='Gait.TLabel').pack(anchor='w',pady=4)
    status=tk.StringVar(value='先看任务教学，核对地贴，再完成质控。短版仅作熟悉和流程检查。')
    status_label=tk.Label(top,textvariable=status,anchor='w',font=('Microsoft YaHei',-13),bg='#eef5ff',fg='#25324b',height=1)
    log=tk.Text(results_page,height=5,wrap='word',font=('Microsoft YaHei',-15),bg='#ffffff',fg='#25324b')
    bar=ttk.Frame(top,style='Gait.TFrame');bar2=ttk.Frame(results_page,style='Gait.TFrame')

    events=queue.Queue();marks=queue.Queue();stop=threading.Event()
    state=dict(busy=False,qc=None,identity=None,checked_at=0,folder=None,gate=None,screen=None,
        transport_owned=False,closed=False,pump_id=None)
    def emit(text): events.put(('log',text))
    def values(): return {k:v.get().strip() for k,v in variables.items()}
    def identity(): return tuple(values().get(k) for k in ('subject_id','day_id','host','reference_site','mapping_id','side','note',*STEP_KEYS))
    def check_host_context():
        if not embedded:return
        current=get_host_context() if get_host_context else inherited
        if not isinstance(current,dict):raise ValueError('无法读取统一平台当前设置。')
        for key in ('subject_id','host','mapping_id','channels','reference_site','wear_key'):
            if key in inherited and current.get(key)!=inherited.get(key):
                raise ValueError('平台受试者/实际接线设置已变化，请关闭后重新打开插件：'+key)
        if current.get('wiring_confirmed') is not True:
            raise ValueError('请先在统一平台完成佩戴与REF/RLD确认。')
        if current.get('simulated') is True or current.get('is_simulated') is True:
            raise ValueError('实际采集只接受真实设备；软件演练请用单独画面演练按钮。')
        for key in locked_keys:
            if variables[key].get().strip()!=str(inherited.get(key,'')).strip():
                raise ValueError('继承的平台设置不可在插件内改写：'+key)
    def set_busy(busy):
        if busy and not state['busy'] and on_busy:on_busy(True)
        state['busy']=busy
        for c in controls: c.configure(state='disabled' if busy or c in inherited_controls else 'normal')
        if not busy and on_busy:
            try:on_busy(False)
            except Exception:emit('平台忙碌状态恢复失败，请保留结果并重新启动平台：'+traceback.format_exc())
    def release_transport():
        if not state['transport_owned']:return
        state['transport_owned']=False
        if on_release:
            try:on_release()
            except Exception:emit('实验已保存，但平台监测接收器恢复失败：'+traceback.format_exc())
    key_gate=FreshPressGate()
    def ensure_screen():
        if state['screen'] and state['screen'].winfo_exists():return
        screen=tk.Toplevel(app);screen.title('受试者画面｜空格/回车确认；F11全屏；Ctrl+退格停止保存')
        screen.geometry(f'{min(1000,app.winfo_screenwidth()-60)}x{min(680,app.winfo_screenheight()-80)}')
        screen.minsize(640,420);screen.configure(bg='#101924')
        title=tk.Label(screen,bg='#101924',fg='#d5e5f6',font=('Microsoft YaHei',-50,'bold'),text='+')
        title.pack(side='top',fill='x',padx=24,pady=(30,12))
        footer=tk.Frame(screen,bg='#101924');footer.pack(side='bottom',fill='x',padx=20,pady=14)
        hint=tk.Label(footer,bg='#101924',fg='#93d5ff',font=('Microsoft YaHei',-18),text='')
        hint.pack(fill='x')
        actions=tk.Frame(footer,bg='#101924');actions.pack()
        gate_button=tk.Button(actions,text='已站稳，继续',font=('Microsoft YaHei',-24,'bold'),padx=24,pady=10,
            bg='#2563eb',fg='#ffffff',activebackground='#1d4ed8',activeforeground='#ffffff',relief='flat',
            command=lambda:approve_gate('mouse'),state='disabled')
        gate_button.pack(side='left',padx=8)
        tk.Button(actions,text='停止并保存',font=('Microsoft YaHei',-18),command=stop.set,padx=12,pady=8).pack(side='left',padx=8)
        content=tk.Frame(screen,bg='#101924');content.pack(fill='both',expand=True,padx=28,pady=8)
        sub=tk.Label(content,bg='#101924',fg='#e5edf8',font=('Microsoft YaHei',-24),justify='center',text='',wraplength=850)
        sub.pack(fill='both',expand=True)
        def screen_layout(center_only=False,show_footer=True):
            title.place_forget();title.pack_forget();content.pack_forget();footer.pack_forget()
            if center_only:
                title.place(relx=.5,rely=.5,anchor='center',relwidth=.92)
            else:
                title.pack(side='top',fill='x',padx=24,pady=(24,8))
                if show_footer:footer.pack(side='bottom',fill='x',padx=20,pady=10)
                content.pack(fill='both',expand=True,padx=28,pady=8)
        def resize(event):
            if event.widget!=screen:return
            a,b=screen_fonts(screen.winfo_width(),screen.winfo_height())
            title.configure(font=('Microsoft YaHei',-a,'bold'),wraplength=max(300,screen.winfo_width()-60))
            sub.configure(font=('Microsoft YaHei',-b),wraplength=max(300,screen.winfo_width()-65))
        screen.bind('<Configure>',resize)
        screen.bind('<F11>',lambda e:screen.attributes('-fullscreen',not screen.attributes('-fullscreen')))
        screen.bind('<Escape>',lambda e:screen.attributes('-fullscreen',False))
        pending_release={}
        def press(event):
            if event.keysym in pending_release:
                screen.after_cancel(pending_release.pop(event.keysym))
            key_gate.press(event.keysym);return 'break'
        def release(event):
            key=event.keysym
            def finish():
                pending_release.pop(key,None)
                if key_gate.release(key):approve_gate('keyboard_'+key)
            pending_release[key]=screen.after_idle(finish)
            return 'break'
        for key in ('space','Return','KP_Enter'):
            screen.bind('<KeyPress-'+key+'>',press)
            screen.bind('<KeyRelease-'+key+'>',release)
            # Button class defaults must not bypass the fresh-release gate.
            for child in actions.winfo_children():
                child.bind('<KeyPress-'+key+'>',press)
                child.bind('<KeyRelease-'+key+'>',release)
        screen.bind('<FocusOut>',lambda e:key_gate.lose_focus())
        screen.bind('<F8>',lambda e:mark())
        screen.bind('<Control-BackSpace>',lambda e:stop.set())
        def close_screen():
            if state['busy']:stop.set();status.set('已请求停止，保存完成后可关闭。')
            else:screen.destroy()
        screen.protocol('WM_DELETE_WINDOW',close_screen)
        state.update(screen=screen,title=title,sub=sub,footer=footer,hint=hint,gate_button=gate_button,
            key_press=press,key_release=release,screen_layout=screen_layout)
        owned_windows.append(screen)
    def display(name,seconds,trial):
        ack=threading.Event();payload=dict(name=name,seconds=seconds,trial=trial,event=ack,result={})
        events.put(('display',payload))
        if not ack.wait(5):raise TimeoutError('受试者画面没有刷新确认。')
        return payload['result']
    def gate(name,trial,monitor):
        ack=threading.Event();payload=dict(name=name,trial=trial,event=ack,result={})
        events.put(('gate',payload))
        while not ack.wait(.1):monitor()
        return payload['result']
    def approve_gate(method='mouse'):
        payload=state['gate']
        if payload:
            payload['result'].update(operator_confirmed=True,host_confirm_ns=time.perf_counter_ns(),confirmation_method=method)
            key_gate.disarm()
            state['gate_button'].configure(state='disabled')
            state['hint'].configure(text='已确认，请松开按键。')
            payload['event'].set();state['gate']=None;continue_button.configure(state='disabled')
    def start(kind):
        if state['busy'] or state['closed']:return
        try:
            check_host_context()
            setting=validate_settings(values())
            setting['step_geometry']=step_geometry(setting)
            if embedded:
                setting.update(host_context_snapshot=inherited,plugin_ui_version=UI_VERSION,
                    platform_confirmation_inherited=True,
                    ear_site_source='platform' if 'reference_site' in locked_keys else 'supplemented_in_plugin')
            if not confirmed.get() or not understood.get():raise ValueError('请先阅读任务说明并确认实际接线与场地。')
            if kind=='GAIT':
                if state['identity']!=identity() or time.monotonic()-state['checked_at']>1800 or not state['qc']:
                    raise ValueError('请先完成本次佩戴的35秒质控；重新戴帽、调电极或修改设置后重做。')
                if not (state['qc'].get('result') or {}).get('gait_ready'):raise ValueError('Cz尚未通过本项目预检；先定位接触问题，不通过放宽阈值继续。')
            ensure_screen();stop.clear();set_busy(True)
            try:save_preferences(preference_path,setting)
            except OSError as ex:emit('任务设置未记住，但可继续采集：'+str(ex))
            if on_acquire:
                state['transport_owned']=True
                on_acquire()
            while not marks.empty():marks.get_nowait()
            ident=identity();prechecks={}
            if kind=='GAIT':
                qc=state['qc'];prechecks=dict(qc_folder=qc['folder'],qc_zip_sha256=hashlib.sha256(Path(qc['zip']).read_bytes()).hexdigest() if qc.get('zip') else None,
                    gait_ready=True,qc_result=qc['result'],physical_wiring_confirmed=True)
            else:state.update(qc=None,identity=None);book.select(quality)
            def worker():
                try:
                    out=run_capture(kind,setting,ROOT/'起步准备结果',stop,emit,display,gate,
                        metrics=lambda x:events.put(('metrics',x)),marker_queue=marks,prechecks=prechecks,host=setting['host'])
                    events.put(('done',(kind,out,ident)))
                except Exception:emit(traceback.format_exc());events.put(('done',(kind,None,ident)))
            threading.Thread(target=worker,daemon=True).start()
        except Exception as ex:
            release_transport()
            if state['busy']:set_busy(False)
            messagebox.showerror('启动前检查',str(ex),parent=app)
    def rehearsal():
        if state['busy']:return
        ensure_screen();stop.clear();set_busy(True)
        def monitor():
            if stop.is_set():raise InterruptedError('演练停止')
        def worker():
            try:
                emit('任务教学：自由阅读后按键翻页；两类真实时长示范。不连接设备、不生成脑电。')
                for title,text in teaching_pages(variables['side'].get(),int(variables['rest_every_trials'].get())):
                    gate('GUIDE_PAGE',dict(title=title,text=text),monitor)
                for label in ('prepare_step','quiet_stand'):
                    trial=dict(index=0,label=label)
                    gate('STAND_READY',trial,monitor)
                    for name,seconds in [('SETTLE',2),('BASELINE',3),('CUE',2),('PREPARATION',5),('GO',3),('RECOVERY',5)]:
                        display(name,seconds,trial)
                        if stop.wait(seconds):raise InterruptedError('演练停止')
                gate('END_SAFE',trial,monitor)
            except InterruptedError:pass
            finally:events.put(('done',('REHEARSAL',None,None)))
        threading.Thread(target=worker,daemon=True).start()
    def select_folder():
        return filedialog.askdirectory(title='选择包含protocol.json的起步准备会话文件夹',initialdir=str(ROOT/'起步准备结果'))
    def review():
        if state['busy']:return
        folder=select_folder()
        if folder:
            win=open_review(app,Path(folder))
            if win:owned_windows.append(win)
    def analyze():
        if state['busy']:return
        folder=select_folder()
        if not folder:return
        set_busy(True)
        def worker():
            try:
                from eeg_gaitprep_analysis import analyze as analyze_folder
                out=analyze_folder(folder);emit('新分析已另存：'+out['output_dir']);state['folder']=out['output_dir']
            except Exception:emit(traceback.format_exc())
            finally:events.put(('analysis_done',None))
        threading.Thread(target=worker,daemon=True).start()
    def export_current():
        if state['busy']:return
        folder=select_folder()
        if not folder:return
        set_busy(True)
        def worker():
            try:emit('当前复核与分析已另存，不覆盖原包：'+str(export_review_bundle(folder)))
            except Exception:emit(traceback.format_exc())
            finally:events.put(('analysis_done',None))
        threading.Thread(target=worker,daemon=True).start()
    def longitudinal():
        if state['busy']:return
        win=tk.Toplevel(app);win.title('跨日比较：添加全部预定日期，不挑选表现好的日期');win.geometry('900x460')
        owned_windows.append(win)
        win.transient(app);win.grab_set();picked=[]
        ttk.Label(win,text='同一人、同一侧别和接线：2个开发日＋后续验证日。\n选择结果总目录可一次列出全部正式GAIT会话；缺日期保留为阶段性结果。',wraplength=850).pack(anchor='w',padx=15,pady=10)
        listing=tk.Listbox(win,selectmode='extended',width=100,height=12);listing.pack(fill='both',expand=True,padx=15)
        def add(path):
            path=Path(path).resolve()
            if path in picked:return
            try:
                p=json.loads((path/'protocol.json').read_text(encoding='utf-8-sig'))
                if p.get('task')!='GAIT' or p.get('mode')!='formal':return
                picked.append(path);listing.insert('end',f"{p.get('subject_id')} | {p.get('date')} | {p.get('purpose')} | {path.name}")
            except Exception as ex:messagebox.showerror('无法读取',str(ex),parent=win)
        def add_folder(all_sessions=False):
            name=filedialog.askdirectory(parent=win,title='选择结果总目录' if all_sessions else '选择会话文件夹',initialdir=str(ROOT/'起步准备结果'))
            if not name:return
            if all_sessions:
                for p in sorted(Path(name).rglob('protocol.json')):add(p.parent)
            else:add(name)
        def remove():
            for i in reversed(listing.curselection()):del picked[i];listing.delete(i)
        def begin():
            if not picked:messagebox.showinfo('先添加会话','请添加正式会话文件夹。',parent=win);return
            selected=list(picked);win.destroy();set_busy(True)
            def worker():
                try:
                    from eeg_gaitprep_longitudinal import evaluate
                    out=evaluate(selected,ROOT/'跨日分析结果')
                    emit('跨日分析已另存：'+out['output_dir']);state['folder']=out['output_dir']
                except Exception:emit(traceback.format_exc())
                finally:events.put(('analysis_done',None))
            threading.Thread(target=worker,daemon=True).start()
        buttons=ttk.Frame(win);buttons.pack(fill='x',padx=15,pady=10)
        for text,callback in [('添加单个会话',add_folder),('读取结果总目录',lambda:add_folder(True)),('移除选中',remove),('开始比较',begin)]:
            ttk.Button(buttons,text=text,command=callback).pack(side='left',padx=5)
    for text,func in [('1. 35秒质控',lambda:start('QC')),('2. 开始任务',lambda:start('GAIT')),('全屏任务教学（不采集）',rehearsal)]:
        button=ttk.Button(bar,text=text,command=func,style='Gait.TButton');controls.append(button);button.pack(side='left',padx=4)
    ttk.Button(bar,text='停止并保存',command=stop.set,style='Gait.TButton').pack(side='right',padx=4)
    result_actions=ttk.Frame(results_page,style='Gait.TFrame');result_actions.pack(fill='x')
    for i,(text,func) in enumerate([('3. 逐轮复核',review),('4. 重新分析',analyze),('导出最新复核包',export_current),('5. 跨日模型比较',longitudinal)]):
        button=ttk.Button(result_actions,text=text,command=func,style='Gait.TButton');button.grid(row=i//2,column=i%2,sticky='ew',padx=3,pady=3);controls.append(button)
    for i in range(2):result_actions.columnconfigure(i,weight=1)
    bar2.pack(fill='x',pady=5)
    continue_button=ttk.Button(bar2,text='已站稳，继续（或全屏空格）',command=approve_gate,state='disabled');continue_button.pack(side='left',padx=3)
    def mark():
        if state['busy']:marks.put(dict(host_mark_ns=time.perf_counter_ns(),reason='观察员标记动作/明显干扰'))
    ttk.Button(bar2,text='标记干扰 / F8',command=mark).pack(side='left',padx=3)
    ttk.Button(bar2,text='打开最近结果',command=lambda:os.startfile(state['folder']) if state['folder'] else None).pack(side='left',padx=3)
    log.pack(fill='both',expand=True)
    def fmt(x):return '—' if x is None else f'{x:.2f}'
    def pump():
        try:
            while True:
                tag,data=events.get_nowait()
                if tag=='log':status.set(data);log.insert('end',data+'\n');log.see('end')
                elif tag in ('display','gate'):
                    ensure_screen();title,subtitle=participant_text(data['name'],data.get('trial'),variables['side'].get())
                    state['title'].configure(text=title);state['sub'].configure(text=subtitle)
                    scientific=tag=='display' and data['name'] in ('SETTLE','BASELINE','CUE','PREPARATION','GO','QC')
                    center_only=scientific and data['name']!='CUE'
                    state['screen_layout'](center_only,not scientific)
                    state['screen'].update_idletasks()
                    if tag=='display':
                        key_gate.disarm();state['gate_button'].configure(state='disabled')
                        state['hint'].configure(text='请等待，当前阶段不接受继续按键。')
                        data['result'].update(host_render_ack_ns=time.perf_counter_ns(),physical_screen_onset_measured=False);data['event'].set()
                    else:
                        state['gate']=data;key_gate.arm();continue_button.configure(state='normal')
                        state['gate_button'].configure(state='normal',text='下一页 / 继续' if data['name']=='GUIDE_PAGE' else ('确认结束并保存' if data['name']=='END_SAFE' else '已站稳，继续'))
                        state['hint'].configure(text='操作者按 空格 / 回车，或点击蓝色按钮；受试者不用操作。')
                        state['screen'].lift();state['screen'].focus_set()
                        status.set('全屏可按空格/回车继续；每轮仅一次站稳确认，不需退出全屏。')
                elif tag=='metrics':
                    for row in data['channels']:
                        good=row.get('usable',False);count=row.get('clean_windows',0)
                        text=f'{count}/{row.get("total_windows",1)}窗；'+('实时接触参考' if data.get('live_only') else ('可试采' if good else '需检查'))
                        tree.item(str(row['channel']),values=(f"{row['electrode']} / CH{row['channel']}",fmt(row.get('peak_percent')),
                            fmt(row.get('rms_uv')),fmt(row.get('step_uv')),text),tags=('good' if good else 'bad',))
                elif tag=='done':
                    kind,out,ident=data;release_transport();set_busy(False);state['gate']=None;key_gate.disarm();continue_button.configure(state='disabled')
                    if state.get('gate_button'):state['gate_button'].configure(state='disabled')
                    if out:
                        state['folder']=out['folder']
                        if kind=='QC':state.update(qc=out,identity=ident,checked_at=time.monotonic())
                        emit(('流程完整；' if out['protocol']['complete'] else '本次未完成；')+'原始数据已保存。流程完整不等于神经指标有效。')
                        if kind=='GAIT' and out['protocol']['complete'] and out.get('result'):
                            rows=out['result'].get('trial_metrics',[])
                            counts=[]
                            for ch in ('Cz','C3','C4'):
                                selected=[r for r in rows if r['electrode']==ch]
                                counts.append(ch+': '+str(sum(r['automatic_qc_pass'] for r in selected))+'/'+str(len(selected)))
                            emit('自动筛查：'+'；'.join(counts)+'。逐轮人工复核另做；短版是练习，不纳入正式研究。')
                    elif kind=='REHEARSAL':emit('画面演练结束；没有生成脑电或正式结果。')
                    if state['screen'] and state['screen'].winfo_exists():
                        state['screen_layout'](False,False)
                        state['title'].configure(text='已结束');state['sub'].configure(text='请安全坐下；结果由操作者复核。')
                elif tag=='analysis_done':set_busy(False)
        except queue.Empty:pass
        if not state['closed']:state['pump_id']=app.after(60,pump)
    def request_stop():
        stop.set()
        if state['busy']:status.set('已请求停止；当前记录保存并恢复平台接收器后才能离开。')
    def close_panel():
        if state['busy']:return False
        if state['closed']:return True
        state['closed']=True
        if state['pump_id'] is not None:
            app.after_cancel(state['pump_id']);state['pump_id']=None
        release_transport()
        for win in owned_windows:
            if win.winfo_exists():win.destroy()
        panel.destroy()
        return True
    bar.pack(side='bottom',fill='x',pady=(5,0))
    status_label.pack(side='bottom',fill='x',pady=(4,0))
    book.pack(fill='both',expand=True)
    panel.notebook=book
    panel.main_settings_page=config_page
    panel.essential_controls=[check2,duration_label]
    for c in inherited_controls:c.configure(state='disabled')
    state['pump_id']=app.after(60,pump)
    panel.rehearsal=rehearsal
    panel.approve_gate=approve_gate
    panel.key_gate=key_gate
    panel.start=lambda kind='GAIT':start(kind)
    panel.stop=request_stop
    panel.can_close=lambda:not state['busy']
    panel.close_panel=close_panel
    panel.settings_vars=variables
    panel.run_state=state
    panel.controls=controls
    panel.host_context_snapshot=inherited
    panel.confirmed_var=confirmed
    panel.understood_var=understood
    return panel


def create_app(hidden=False):
    """Backward-compatible dedicated launcher; unified host uses create_panel."""
    import tkinter as tk
    from tkinter import messagebox
    app=tk.Tk()
    if hidden:app.withdraw()
    app.title('起步准备脑电实验｜RC12 · 界面 '+UI_VERSION+' · 协议 '+VERSION)
    app.geometry(f'{min(1160,app.winfo_screenwidth()-60)}x{min(850,app.winfo_screenheight()-80)}')
    app.minsize(800,600)
    panel=create_panel(app)
    panel.pack(fill='both',expand=True)
    app.gait_panel=panel
    def close():
        if not panel.can_close():
            panel.stop();messagebox.showinfo('正在保存','已请求停止，待数据保存完成后再关闭。',parent=app)
        elif panel.close_panel():app.destroy()
    app.protocol('WM_DELETE_WINDOW',close)
    return app


def load_reviews_for_gui(protocol,path):
    trials=protocol.get('trials',[])
    if not trials:raise ValueError('此会话没有可复核试次。')
    if not path.exists():return blank_reviews(trials)
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if set(reader.fieldnames or [])!=set(REVIEW_FIELDS):raise ValueError('复核表字段不符。')
        rows=list(reader)
    indexed={}
    for row in rows:
        key=int(row['index'])
        if key in indexed:raise ValueError('复核表有重复轮次。')
        indexed[key]=row
    order=[t['index'] for t in trials]
    if set(indexed)!=set(order):raise ValueError('复核轮次与协议不一致。')
    return [indexed[i] for i in order]


def open_review(parent,folder):
    import tkinter as tk
    from tkinter import ttk,messagebox
    try:
        protocol=json.loads((folder/'protocol.json').read_text(encoding='utf-8-sig'))
        if protocol.get('task')!='GAIT' or protocol.get('version') not in SUPPORTED_PROTOCOLS:raise ValueError('请选择本版GAIT会话，旧数据不得改名套入。')
        path=folder/'trial_reviews.csv'
        rows=load_reviews_for_gui(protocol,path)
    except Exception as ex:messagebox.showerror('不能打开复核',str(ex));return
    win=tk.Toplevel(parent);win.title('逐轮复核｜未知不会自动算通过');win.geometry(f'{min(980,win.winfo_screenwidth()-60)}x{min(620,win.winfo_screenheight()-80)}')
    pad=ttk.Frame(win,padding=15);pad.pack(fill='both',expand=True)
    index=[0];heading=tk.StringVar();ttk.Label(pad,textvariable=heading,font=('',14,'bold')).pack(anchor='w')
    ttk.Label(pad,text='只复核基线/提示/准备期间的提前动作与干扰；GO后的正确迈步不算准备期伪迹。\n人工观察不能证明没有微小肌电；不清楚就保留unknown。',wraplength=760).pack(anchor='w',pady=10)
    form=ttk.Frame(pad);form.pack(fill='x')
    specs=[('decision','最终复核决定',['unreviewed','keep','exclude']),('task_compliance','是否遵循本轮任务',['unknown','yes','no']),
        ('early_movement','GO前动脚/移重心',['unknown','not_observed','observed']),('eye_head_jaw_motion','分析期明显眨眼/头动/咬牙',['unknown','not_observed','observed']),
        ('signal_issue','明显信号问题',['unknown','no_concern','concern'])]
    vars={k:tk.StringVar() for k in REVIEW_FIELDS if k!='index'}
    translations={'unreviewed':'未复核','keep':'建议保留','exclude':'排除','unknown':'未知','yes':'是','no':'否',
        'not_observed':'未观察到','observed':'观察到','no_concern':'未发现明显问题','concern':'发现问题'}
    for r,(key,label,opts) in enumerate(specs):
        ttk.Label(form,text=label).grid(row=r,column=0,sticky='w',pady=5)
        for c,opt in enumerate(opts,1):ttk.Radiobutton(form,text=translations[opt],variable=vars[key],value=opt).grid(row=r,column=c,sticky='w',padx=8)
    for r,key,label in [(5,'reviewer','复核者代号'),(6,'notes','备注')]:
        ttk.Label(form,text=label).grid(row=r,column=0,sticky='w');ttk.Entry(form,textvariable=vars[key],width=60).grid(row=r,column=1,columnspan=3,sticky='ew',pady=8)
    def load():
        row=rows[index[0]];trial=protocol['trials'][index[0]]
        label={'prepare_step':'准备迈步','quiet_stand':'继续静站'}[trial['label']]
        role={'practice':'练习','development':'开发','daily_calibration':'当天校准','locked_test':'独立测试'}[trial['role']]
        heading.set(f"第{index[0]+1}/{len(rows)}轮 · {label} · {role} · {'完整' if trial.get('complete') else '未完成'}")
        for k,var in vars.items():var.set(row.get(k,''))
    def retain():rows[index[0]].update({k:v.get().strip() for k,v in vars.items()})
    def move(delta):
        retain();reviewer=vars['reviewer'].get().strip()
        index[0]=max(0,min(len(rows)-1,index[0]+delta));load()
        if not vars['reviewer'].get():vars['reviewer'].set(reviewer)
    def store_review():retain();write_reviews(path,rows);messagebox.showinfo('已保存','复核已保存；旧复核已备份。点击主窗口“重新分析”生成新版结果。')
    bar=ttk.Frame(pad);bar.pack(fill='x',pady=15)
    for caption,cmd in [('上一轮',lambda:move(-1)),('下一轮',lambda:move(1)),('保存复核',store_review)]:ttk.Button(bar,text=caption,command=cmd).pack(side='left',padx=8)
    win.bind('<Control-Right>',lambda e:move(1));win.bind('<Control-Left>',lambda e:move(-1))
    win.bind('<Control-s>',lambda e:store_review())
    if rows:load()
    return win


def main(): create_app().mainloop()


if __name__=='__main__':main()
