# -*- coding: utf-8 -*-
"""V20 full six-plugin host. Start using START_WINDOWS.bat or this file."""
from __future__ import annotations
import copy
import csv
import hashlib
import json
from pathlib import Path
import queue
import sys
import threading
import time
import traceback
from types import SimpleNamespace
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import EEG_PLATFORM_V19_1_RESEARCH as base
from eeg_v20_transport import FS, CHANNELS, EEGStream, StatusCache
from eeg_v20_export import export_session, archive, write_json

ROOT=Path(__file__).resolve().parent
RELEASE='R20261022-V20-RC8'
if getattr(base,'CAPTURE_BASE_RELEASE',None)!=RELEASE:
    raise RuntimeError('平台混版：V20和V19.1底层模块必须来自同一RC8整包，请完整解压到新目录。')
_old_import=base.import_eeg_plugin

def verified_plugin(path):
    path=Path(path)
    manifest=json.loads((ROOT/'PLUGIN_RELEASE_MANIFEST.json').read_text(encoding='utf-8'))
    item=manifest['plugins'].get(path.name)
    if item is None:raise ValueError('不是本整包的插件，请勿混入旧版插件：'+path.name)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
        raise ValueError('源码与整包版本不一致：'+path.name+'。请从完整ZIP重新解压')
    p=_old_import(path)
    if p['info']['id']!=item['id'] or p['info'].get('layout') not in base.TASKS:
        raise ValueError('插件身份/通道布局冲突：'+path.name)
    if not set(p['info'].get('required_channels',[])).issubset(CHANNELS):
        raise ValueError('插件要求不存在的物理通道')
    return p

base.import_eeg_plugin=verified_plugin

class LegacyEEGPlatformV20(base.EEGPlatformV191Research):
    def __init__(self):
        self._busy=False;self._jobs=queue.Queue();self._pending_close=False
        self._bench_run=False;self._heartbeat=[];self._last_beat=time.monotonic()
        self._manual=False;self._validation_ack=None
        self._managed_confirmations=True;self._starting=False;self._error_counts={}
        self._job_stage='';self._job_started=0;self._job_thread=None;self._retry_job=None
        self._connecting=False;self._connect_results=queue.Queue();self._reconnect_after_save=False
        self._last_sim_key=None;self._feedback_force=False;self._health_last=0
        super().__init__()
        self.title('EEG V20 RC5｜目标250 Hz｜连接与保存分别显示 · RLD OFF')
        self.bench_var=tk.BooleanVar(value=False)
        self.after(20,self._beat);self.after(100,self._poll_jobs)

    def _notice(self,text):
        if hasattr(self,'plugin_status_var'):self.plugin_status_var.set(text)

    def report_callback_exception(self,exc,val,tb):
        log=''.join(traceback.format_exception(exc,val,tb))
        frames=traceback.extract_tb(tb);names={f.name for f in frames}
        key=(exc.__name__,str(val));self._error_counts[key]=self._error_counts.get(key,0)+1
        # Suppress repeated popups, not the evidence. Keep the first traceback and count.
        if self._error_counts[key] in (1,10,100):
            try:
                with (ROOT/'runtime_errors.log').open('a',encoding='utf-8') as f:f.write(base.datetime.now().isoformat()+' '+log+'\n')
                folder=getattr(self,'plugin_session_dir',None)
                if folder:
                    with (Path(folder)/'ui_errors.log').open('a',encoding='utf-8') as f:f.write(log+'\n')
            except OSError:pass
        harmless=issubclass(exc,tk.TclError) and bool(names & {'route_wheel','sync_scrollregion','sync_width','refresh_quality','refresh_environment','draw_montage'})
        self._notice(('界面控件已刷新；详情已记录。' if harmless else '运行异常：'+str(val)+'；详情已记录。'))
        if not harmless and getattr(self,'plugin_running',False):self.plugin_finish(True,'UI_CALLBACK_ERROR: '+str(val))

    def _beat(self):
        self.after(20,self._beat)
        now=time.monotonic();delta=now-self._last_beat;self._last_beat=now
        if self.plugin_running and delta>.1:
            self._heartbeat.append(dict(mono_ns=time.perf_counter_ns(),interval_ms=delta*1000,phase=self.plugin_state.get('code')))
        if now-self._health_last>=.25:
            self._health_last=now;self._health_tick()

    def _background(self,kind,fn):
        if self._busy:raise RuntimeError('已有后台保存任务，不可同时启动第二个写入任务')
        self._busy=True;self._job_started=time.monotonic();self._job_stage='准备保存'
        self._retry_job=(kind,fn);folder=str(getattr(self,'plugin_session_dir','') or ROOT)
        def run():
            try:self._jobs.put((kind,fn(),None,folder))
            except Exception:self._jobs.put((kind,None,traceback.format_exc(),folder))
        self._job_thread=threading.Thread(target=run,name='EEG_EXPORT',daemon=True);self._job_thread.start()

    def _progress(self,stage):self._job_stage=stage

    def _poll_jobs(self):
        self.after(100,self._poll_jobs)  # Completion/UI exceptions must not permanently stop this consumer.
        try:
            stream,error=self._connect_results.get_nowait();self._connecting=False
            if error:self._notice('重连未完成：'+error)
            else:
                self.stream=stream;self.poller=StatusCache();stream.start()
                self._notice('正在建立新的设备连接；上一轮数据不会拼入新记录。')
        except queue.Empty:pass
        try:
            kind,result,error,folder=self._jobs.get_nowait();self._busy=False
            if error:
                try:(Path(folder)/'export_error.txt').write_text(error,encoding='utf-8')
                except OSError:pass
                self._notice('保存失败，原始文件保留：'+folder+'；点击“重试保存”，详情见export_error.txt')
                return
            self._retry_job=None
            try:
                if kind=='export':self._export_complete(result)
                elif kind=='archive':self._notice('ZIP已更新：'+str(result)+'；可核对/修改最近一次实验反馈。')
            except Exception:
                (Path(folder)/'post_save_ui_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
                self._notice('数据已保存；结果界面更新异常，详见会话目录。')
            if self._reconnect_after_save and not self._busy:
                self._reconnect_after_save=False;self.connect_device()
        except queue.Empty:pass

    def retry_save(self):
        if self._busy:return self._notice('仍在保存：'+self._job_stage)
        if self._retry_job:
            kind,fn=self._retry_job;self._background(kind,fn)
        else:self._notice('没有失败的保存任务。')

    def _health_tick(self):
        if self._busy:
            elapsed=int(time.monotonic()-self._job_started)
            self.record_text.set(f'保存中：{self._job_stage}（{elapsed}秒）')
        snap=self.stream.snapshot();rec=self.stream.recording_status()
        if rec['active'] and snap['connected'] and snap.get('age_s',0)>=.75:
            self.conn_text.set(f"数据暂缓 {snap['age_s']:.1f} 秒，保持连接等待恢复")
            self._notice('暂时停流，程序正在等待；本段时序会记录并复核，不补造脑电。')
        if not self._busy and rec['active'] and (not snap['connected'] or snap.get('error')):
            reason=snap.get('error') or '采集数据连接已停止'
            if self.plugin_running:self.plugin_finish(True,reason)
            elif self.preflight_active:self.abort_preflight(reason)
            else:self.stop_and_export_session()
            self._notice('采集数据连接中断；正在封存已收到的数据。Wi-Fi连接状态不能代表数据连接正常。')
        if not self.plugin_running and not self.preflight_active and not self._busy and not self._connecting and snap.get('error'):
            self.conn_text.set('数据连接已断开｜记录已停止｜点击“重连设备”')

    def connect_device(self):
        if self._connecting:return self._notice('正在等待旧连接退出并重连，请稍候。')
        if self._busy:
            self._reconnect_after_save=True;return self._notice('已安排：当前记录保存完成后重连。')
        if self.plugin_running or self.preflight_active or self.stream.recording_status()['active']:
            if self.stream.snapshot()['connected']:
                return self._notice('正在采集；如需重连，请先点击“中止并保存”。')
            self._reconnect_after_save=True
            if self.plugin_running:self.plugin_finish(True,'LINK_LOST_BEFORE_RECONNECT')
            elif self.preflight_active:self.abort_preflight('LINK_LOST_BEFORE_RECONNECT')
            else:self.stop_and_export_session()
            return
        if self.stream.recording_status().get('finishing'):
            return self._notice('旧记录仍在收尾，请先重试保存。')
        old=self.stream;self._connecting=True;self._validation_ack=None
        self.conn_text.set('正在重连设备…')
        def reconnect():
            try:
                old.stop(wait=True);self._connect_results.put((EEGStream(),None))
            except Exception as exc:self._connect_results.put((None,str(exc)))
        threading.Thread(target=reconnect,name='EEG_RECONNECT',daemon=True).start()

    def _export_complete(self,result):
        s=result['summary'];folder=Path(result['folder'])
        self.plugin_result=s.get('plugin_result',{})
        self.plugin_stage_var.set('已保存：'+s['status'])
        self.record_text.set('采集已停止，ZIP已保存')
        self.plugin_status_var.set('已保存：'+result['zip']+'\n'+('250Hz时序未通过；原始数据已保留。' if s['transport']['decision']=='REJECT' else '时序检查完成。')+' ADC检查：'+s['adc_qc'])
        self.plugin_stream_var.set(f"{s['frames']:,} 帧｜目标250 Hz｜实际 {s['transport'].get('received_hz','模拟')} Hz")
        if hasattr(self,'plugin_combo') and self.plugin_combo.winfo_exists():self.plugin_combo.config(state='readonly')
        if self._manual:
            self._manual=False
        else:
            self._latest_feedback_folder=folder;self._latest_feedback_plugin=self.plugin_selected
            self._latest_feedback_simulation=s['data_source']=='SIMULATED'
            plan=self._v191_plan
            if plan:
                family=next((f for f in plan['task_order'] if s['plugin']['id'].startswith(f)),None)
                if family:
                    row=dict(session=folder.name,status=s['status'],transport=s['transport']['decision'],adc_qc=s['adc_qc'],data_source=s['data_source'])
                    plan.setdefault('attempts',{}).setdefault(family,[]).append(row)
                    if s['data_source']=='HUMAN_VALIDATION' and s['status'] not in ('ABORTED','RECORD_ERROR','ANALYSIS_FAILED'):
                        plan.setdefault('validation_recorded',{}).setdefault(family,[]).append(row)
                    if s['status']=='COMPLETED' and s['data_source']=='REAL_EEG':
                        plan.setdefault('completed',{}).setdefault(family,[]).append(row)
                    if self._v191_plan_file:write_json(self._v191_plan_file,plan)
                    self.v191_show_plan_text()
            self._v191_write_register(folder,s['plugin']['id'],s['status'],s['adc_qc'])
            if s['status'] not in ('ABORTED','RECORD_ERROR'):
                self._feedback_dialog(folder,self.plugin_selected)
        self._v191_active_snapshot=None
        if self._pending_close and not self._busy:self._close_now()

    def _archive_session(self,folder):
        # Called after feedback only. Task completion archives inside its worker.
        if self._busy:raise RuntimeError('另一个导出尚未结束')
        self.plugin_status_var.set('正在后台更新反馈ZIP…')
        self._background('archive',lambda:archive(folder))
        return str(folder)+'.zip'

    def on_step_clicked(self,idx):
        if self._busy:return messagebox.showinfo('正在保存','后台正在导出，请等待完成后切换任务。界面仍可移动。')
        return super().on_step_clicked(idx)

    def choose_task(self,name):
        if name!='广域脑电':return messagebox.showerror('布局已锁定','本包固定16路广域电极接线，不提供运动意图重映射。')
        return super().choose_task(name)

    def scan_plugin_files(self):
        if self._busy:return self.plugin_files
        return super().scan_plugin_files()

    def _install_plugins(self,paths):
        if self._busy:return messagebox.showwarning('正在保存','保存完成后才能操作插件。')
        return super()._install_plugins(paths)

    def open_plugin_manager(self):
        if self._busy:return
        return super().open_plugin_manager()

    def _update_v16_protocol_hint(self):
        label=getattr(self,'v16_protocol_label',None)
        if label is not None and label.winfo_exists():
            label.config(text='任务时长取当前配置；快速流程仅用于软件演练')

    def show_plugin_page(self):
        super().show_plugin_page()
        row=tk.Frame(self.plugin_combo.master.master,bg='#fff3d9',padx=8,pady=6)
        row.pack(fill='x',before=self.plugin_combo.master)
        ttk.Label(row,text='真人完整采集。软件演练另存，不计入正式任务。').pack(side='left',padx=5)
        ttk.Checkbutton(row,text='离体设备联调（全部电极离开人体；仍记录真实ADC）',variable=self.bench_var).pack(side='left')
        ttk.Button(row,text='重连设备',command=self.connect_device).pack(side='right',padx=4)
        ttk.Button(row,text='重试保存',command=self.retry_save).pack(side='right',padx=4)
        ttk.Button(row,text='打开会话目录',command=self.open_sessions).pack(side='right')
        ttk.Button(row,text='音频准备',command=self.prepare_audio_files).pack(side='right',padx=8)

    def open_sessions(self):
        import os,subprocess
        path=Path(base.SESSION_ROOT);path.mkdir(exist_ok=True)
        if sys.platform=='win32':os.startfile(path)
        elif sys.platform=='darwin':subprocess.Popen(['open',str(path)])
        else:subprocess.Popen(['xdg-open',str(path)])

    def _capture_source(self, simulated=False):
        return 'SIMULATED' if simulated else 'DEVICE_BENCH' if self._bench_run else 'HUMAN_VALIDATION'

    def _v191_check_device_human_mode(self):
        if not self.stream.snapshot()['connected']:
            messagebox.showerror('尚未连接','连接 EEG_BENCH_RLD_AUDIT 后，在信号质量页点击连接设备。');return False
        if self.bench_var.get():return True
        status,_=self.poller.get()
        if (status.get('fw_revision') not in ('20261019_RC4','20261019_RC6_CANDIDATE','20261020_RC7_CAPTURE','20261022_RC8_LINKFIX','20261027_RC8_RLD_CONTROL_V1','20261103_RC9_RATE_RLD_V1','20261104_RC10_JOINT_V1','20261107_RC11_RECOVERY_V1','20261108_RC12_TIMING_DIAG_V1') or
                status.get('human_validation_recording_supported') is not True):
            messagebox.showerror('固件不配套','请刷入本包RC11采集固件，请先在电极离体时刷入配套固件。');return False
        if status.get('rld_drive_enabled') is not False:
            messagebox.showerror('RLD配置变化','本版仅验证RLD关闭配置；不得未经核实同时开启两颗公共RLD驱动。');return False
        key=(id(self.stream),self.subject_id.get().strip(),bool(self.ref_confirm_var.get()),bool(self.rld_confirm_var.get()))
        if self._validation_ack is not None and self._validation_ack.get('connection_subject_key')==key:return True
        ok=messagebox.askyesno('真人验证：确认本轮连接条件',
            '本次连接保存为HUMAN_VALIDATION，允许记录完整任务，但不代表电气安全已获认证。\n\n'
            '操作人员已核实供电、人体输入限流/隔离及参考连接适合本次验证；'
            '采集板仅用独立电池供电，经Wi-Fi传输；人体连接期间不接USB、充电器、逻辑分析仪或示波器。\n'
            'RLD仍关闭。若尚未核实上述硬件条件，请选“否”，使用离体模式。\n'
            '确认条件已满足，开始本轮真人验证？')
        if ok:self._validation_ack=dict(operator_acknowledged=True,acknowledged_at=base.datetime.now().isoformat(),
            scope='same_connection_and_subject_validation',connection_subject_key=key,hardware_safety_verified_by_software=False,
            conditions='Independent battery/Wi-Fi; no wired instruments or charging; operator has checked input current limiting/isolation and reference.')
        return ok

    def prepare_audio_files(self):
        if self.plugin_running or self._busy:return
        config=ROOT/'eeg_plugins'/'sleep_music_files.json'
        d=json.loads(config.read_text(encoding='utf-8')) if config.exists() else {}
        for key,title in [('fixed','选择睡眠音乐：固定节律对照'),('project','选择睡眠音乐：项目音乐')]:
            fn=filedialog.askopenfilename(title=title,filetypes=[('音频','*.wav *.mp3 *.ogg *.flac')])
            if fn:d[key]=str(Path(fn).resolve())
        write_json(config,d)
        messagebox.showinfo('音频路径已保存','睡眠音乐文件已配置。音乐CPT的A/B音频在首次开始该任务时选择。\n本工程不附带研究音乐素材，请使用研究方案指定文件。')

    def _audio_ready(self,plugin):
        pid=plugin['info']['id']
        if not (pid.startswith('music_attention') or pid=='sleep_music'):return
        if self.plugin_sim_var.get() and pid=='sleep_music':return
        import pygame
        if not pygame.mixer.get_init():pygame.mixer.init(frequency=44100,size=-16,channels=2,buffer=512)
        pygame.mixer.music.stop()
        if pid=='sleep_music':
            ctx=SimpleNamespace(base_dir=ROOT)
            for key in ('fixed','project'):
                path=plugin['module']._music_path(ctx,key)
                if not path or not path.is_file():raise ValueError('缺少睡眠音乐文件，请先点击“音频准备”：'+str(path))
                pygame.mixer.music.load(str(path))

    def start_plugin_protocol(self):
        if self._busy:return self._notice('正在保存：'+self._job_stage+'；结束后可开始下一项。')
        if self._connecting:return self._notice('正在重连，请等待有效采样帧。')
        if self._starting:return
        if self.plugin_running:return
        if not self.plugin_sim_var.get() and not self._v191_check_device_human_mode():return
        p=self.plugin_selected
        if not p:return messagebox.showerror('插件不可用','请检查版本核验错误，重新解压整包。')
        if self._v191_plan is None:
            self.v191_prepare_plan()
            if self._v191_plan is None:return
        try:
            # Verify bytes without replacing the active module's configured state.
            item=json.loads((ROOT/'PLUGIN_RELEASE_MANIFEST.json').read_text(encoding='utf-8'))['plugins'][p['path'].name]
            if hashlib.sha256(p['path'].read_bytes()).hexdigest()!=item['sha256']:raise ValueError('插件源码已更改')
            self._audio_ready(p)
        except Exception as exc:return messagebox.showerror('启动准备失败',str(exc))
        self._bench_run=bool(self.bench_var.get() and not self.plugin_sim_var.get())
        if self._bench_run and not messagebox.askyesno('离体联调确认','请确认所有电极均已离开人体。此次记录会标为DEVICE_BENCH，不是人体研究数据。'):
            return
        self._heartbeat=[];self._manual=False
        self._starting=True
        try:out=super().start_plugin_protocol()
        finally:self._starting=False
        if self.plugin_running:
            folder=Path(self.plugin_session_dir)
            meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
            meta.update(platform='V20',release=RELEASE,source=self._capture_source(self.plugin_source=='SIMULATED'),
                frame_format='raw_eg23.bin: exact132-byte EG23; raw_eeg.bin: lossless ADC-only 52-byte compatibility view',
                actual_channel_names=list(base.TASKS[self.selected_task]["channels"]),fs_hz=FS,device_status=self.poller.get()[0],
                human_safety_clearance_from_software=False,validation_acknowledgement=copy.deepcopy(self._validation_ack),
                verified_source_mode=self._capture_source(self.plugin_source=='SIMULATED'),fs_hz_semantics='nominal_target_only; actual rate in transport_qc.json',
                stimulus_time_note='主机分发时间；未标定显示/声卡延迟或主机与设备时钟偏移')
            write_json(folder/'metadata.json',meta)
            write_json(folder/'protocol.json',self.plugin_protocol)
            # Freeze protocol-affecting settings with the run.
            write_json(folder/'settings_snapshot.json',{x.name:json.loads(x.read_text(encoding='utf-8-sig')) for x in (ROOT/'eeg_plugins').glob('*.json')})
            self._last_beat=time.monotonic()
        return out

    def start_offline_recording(self):
        if self._busy or self.plugin_running or self.preflight_active:return
        if not self._v191_check_device_human_mode():return
        self._bench_run=bool(self.bench_var.get());self._manual=True
        out=super().start_offline_recording()
        if self.stream.recording_status()['active']:
            folder=Path(self.session_dir);self.plugin_session_dir=folder
            meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
            meta.update(platform='V20',source=self._capture_source(),
                device_status=self.poller.get()[0],validation_acknowledgement=copy.deepcopy(self._validation_ack),frame_format='EG23 original + 52-byte ADC compatibility view')
            write_json(folder/'metadata.json',meta)
        return out

    def _export_auxiliary(self,events,aborted=False,reason='',kind='manual'):
        folder=Path(self.session_dir);self.plugin_session_dir=folder;self._manual=True
        job=dict(folder=str(folder),plugin={'info':{'id':kind,'name':kind,'version':'V20'},'module':SimpleNamespace()},
            events=copy.deepcopy(events),source=self._capture_source(),
            markers=[],presentation=[],recorder=self.stream,aborted=aborted,reason=reason,progress=self._progress)
        if (folder/'metadata.json').exists():
            meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
            meta.update(source=self._capture_source(),human_safety_clearance_from_software=False,validation_acknowledgement=copy.deepcopy(self._validation_ack))
            write_json(folder/'metadata.json',meta)
        write_json(folder/'events.json',events)
        self.record_text.set('正在后台保存…')
        frozen=None
        if kind=='preflight' and not aborted:
            frozen=SimpleNamespace(**{k:copy.deepcopy(getattr(self,k)) for k in
                ('selected_task','preflight_scene','preflight_rld_site','preflight_events',
                 'preflight_status_start','preflight_resync_start')},poller=self.poller,stream=self.stream)
        def run():
            result=export_session(job)
            if frozen is not None:
                import numpy as np
                dtype=np.dtype({'names':['start'],'formats':['<u8'],'offsets':[8],'itemsize':132})
                times=np.fromfile(folder/'raw_eg23.bin',dtype=dtype)['start'].astype(np.float64)/1e6
                rate=result['summary']['transport'].get('received_hz') or FS
                for ev in frozen.preflight_events:
                    a=max(0,int(ev.get('start_frame',0)));b=min(len(times),int(ev.get('end_frame') or len(times)))
                    duration=float(times[b-1]-times[a]+1/rate) if b>a else 0
                    ev['actual_duration_by_device_s']=duration
                    ev['actual_duration_by_frames_s']=duration
                    ev['duration_basis']='device timestamp; legacy field name retained'
                corrected=frozen.preflight_events
                write_json(folder/'events.json',corrected)
                state_file=folder/'preflight_state.json'
                if state_file.exists():
                    state=json.loads(state_file.read_text(encoding='utf-8'));state['events']=corrected;write_json(state_file,state)
                import csv
                if corrected:
                    keys=list(dict.fromkeys(k for e in corrected for k in e))
                    with (folder/'event_markers.csv').open('w',encoding='utf-8-sig',newline='') as fp:
                        writer=csv.DictWriter(fp,fieldnames=keys);writer.writeheader();writer.writerows(corrected)
                if result['summary']['transport']['decision']=='PASS':
                    report=base.EEGPlatform.analyze_preflight_result(frozen,str(folder/'raw_eeg.bin'),self.stream.recording_status())
                else:
                    report=dict(analysis_type='engineering_preflight',decision='NO_GO',decision_reasons=[],
                        events=frozen.preflight_events,action_responses={},
                        note='250Hz时序未通过，停用旧版按250Hz计算的生理频谱和帧数时长判断；ADC指标见session_qc_v191.json。')
                report['transport_qc']=result['summary']['transport']
                report['device_counter_delta_note']='HTTP状态为连接前缓存；旧计数差值不代表整段实测，时间轴以EG23审核为准。'
                if result['summary']['transport']['decision']!='PASS':
                    report['decision']='NO_GO'
                    report['decision_reasons'].append('EG23时间轴/传输审核未通过')
                write_json(folder/'preflight_report.json',report)
                result['zip']=archive(folder)
            return result
        self._background('export',run)

    def stop_and_export_session(self):
        if self._busy:return
        if self.plugin_running:return messagebox.showinfo('插件正在采集','请使用插件页的“中止并保存”。')
        if self.preflight_active:return self.abort_preflight('MANUAL_STOP')
        if not self.stream.recording_status()['active']:return messagebox.showinfo('没有待停止记录','已有会话不会重复覆盖。')
        n=self.stream.recording_status()['frames']
        self._export_auxiliary([dict(code='MANUAL',start_frame=0,end_frame=n,analyze=True)],
            aborted=bool(self.stream.snapshot()['error']),reason=self.stream.snapshot()['error'])

    def begin_preflight(self):
        if self._busy or self.plugin_running or self.stream.recording_status()['active']:return
        self._bench_run=bool(self.bench_var.get())
        self.selected_task='广域脑电'
        return super().begin_preflight()

    def finish_preflight(self):
        if not self.preflight_active:return
        self._end_preflight(False,'')

    def abort_preflight(self,reason='USER_ABORT'):
        if not self.preflight_active:return self.close_preflight_dialog()
        self._end_preflight(True,reason)

    def _end_preflight(self,aborted,reason):
        self.preflight_active=False
        if self.preflight_after_id:
            self.after_cancel(self.preflight_after_id);self.preflight_after_id=None
        if self.preflight_events and self.preflight_events[-1].get('end_frame') is None:
            self.preflight_events[-1]['end_frame']=self.stream.recording_status()['frames']
        self.write_preflight_events(aborted,reason)
        events=[dict(e,analyze=e.get('code') in ('REST_EYES_OPEN','REST_EYES_CLOSED','REST_RECOVERY')) for e in self.preflight_events]
        self.close_preflight_dialog()
        self._export_auxiliary(events,aborted,reason,'preflight')

    def plugin_tick(self):
        if self.plugin_running and self.plugin_selected and self.plugin_selected['info']['id'].startswith('music_attention'):
            mod=self.plugin_selected['module']
            if self.plugin_state.get('code')=='TRANS_MUSIC' and getattr(mod,'_AUDIO_STARTED',False):
                if not mod._AUDIO.mixer.music.get_busy() and time.perf_counter_ns() < (self.plugin_phase_end_ns or 0)-500_000_000:return self.plugin_fail('音乐在计划阶段结束前停止，请检查音频时长/声卡')
        out=super().plugin_tick()
        if self.plugin_running and self.plugin_source!='SIMULATED':
            self.plugin_stream_var.set(self.plugin_stream_var.get().replace('REAL_EEG',self._capture_source()))
        return out

    def plugin_finish(self,aborted=False,reason=''):
        if not self.plugin_running:return
        # Stop scheduling first; cleanup current phase for normal END and abort.
        self.plugin_running=False
        for attr in ('plugin_after_id','ball_after_id'):
            timer=getattr(self,attr,None)
            if timer:
                try:self.after_cancel(timer)
                except tk.TclError:pass
                setattr(self,attr,None)
        module=self.plugin_selected['module'];ctx=base.IntegratedPluginContext(self,self.plugin_selected)
        if self.plugin_events and self.plugin_events[-1].get('end_frame') is None:
            e=self.plugin_events[-1];e.update(end_frame=self.plugin_receiver.recording_status()['frames'],end_mono_ns=time.perf_counter_ns(),end_wall=base.datetime.now().isoformat())
            try:
                if hasattr(module,'on_phase_end'):module.on_phase_end(ctx,self.plugin_state)
            except Exception:aborted=True;reason+=' PHASE_END_ERROR'
        try:
            if hasattr(module,'cleanup'):module.cleanup(ctx)
        except Exception:aborted=True;reason+=' CLEANUP_ERROR'
        self._close_digit_input()
        win=getattr(self,'participant_window',None)
        if win and win.exists():win.render({},'正在保存',False)
        folder=Path(self.plugin_session_dir)
        self.plugin_save_events()
        if (ROOT/'runtime_errors.log').exists():
            (folder/'runtime_errors.log').write_bytes((ROOT/'runtime_errors.log').read_bytes())
        write_json(folder/'ui_timing.json',dict(interval_over_100ms=self._heartbeat,note='UI heartbeat; not optical onset'))
        write_json(folder/'ball_trajectory.json',getattr(self,'ball_trajectory',[]))
        write_json(folder/'field_quality_events.json',getattr(self,'_field_events',[]))
        write_json(folder/'behavior_runtime.json',{k:getattr(module,k) for k in ('RUN','_RUN_INFO','RESPONSE_LOG') if hasattr(module,k)})
        if self._v191_active_snapshot:
            snap=copy.deepcopy(self._v191_active_snapshot);snap['recording_mode']=self._capture_source(self.plugin_source=='SIMULATED')
            write_json(folder/'research_run_v191.json',snap)
        job=dict(folder=str(folder),plugin=self.plugin_selected,events=copy.deepcopy(self.plugin_events),
            markers=copy.deepcopy(self.extra_markers),presentation=copy.deepcopy(getattr(self,'presentation_log',[])),
            source=self._capture_source(self.plugin_source=='SIMULATED'),recorder=self.plugin_receiver,aborted=aborted,reason=reason,progress=self._progress)
        # Keep expected stimuli alongside phase boundaries for missed-presentation QC.
        for event,phase in zip(job['events'],self.plugin_protocol):
            event['timeline']=copy.deepcopy(phase.get('timeline',[]))
        self.plugin_stage_var.set('正在后台保存…');self.plugin_timer_var.set('')
        self._background('export',lambda:export_session(job))

    def _feedback_dialog(self,folder,plugin):
        folder=Path(folder);pid=plugin['info']['id']
        if self._feedback_force:return super()._feedback_dialog(folder,plugin)
        if (folder/'participant_feedback.json').exists():return
        payload=dict(schema_version='feedback_rc5',plugin_id=pid,feedback_status='DEFERRED',
            source='NOT_ENTERED',answers={},derived={},captured_at=base.datetime.now().isoformat())
        if pid.startswith('music_attention'):
            run=getattr(plugin['module'],'RUN',{});ratings={e['phase']:e['rating'] for e in run.get('rating_events',[])}
            names={'pleasantness':'TRANS_RATE_PLEASANT','familiarity':'TRANS_RATE_FAMILIAR','arousal':'TRANS_RATE_AROUSAL'}
            if all(k in ratings for k in names.values()):
                payload.update(feedback_status='COMPLETED',source='PARTICIPANT_IN_TASK_KEYS',
                    answers={k:ratings[v] for k,v in names.items()},
                    derived=dict(music_condition=run.get('condition'),session_number=run.get('session_number')))
        write_json(folder/'participant_feedback.json',payload)
        flat={k:payload[k] for k in ('plugin_id','feedback_status','source','captured_at')};flat.update(payload['answers'])
        with (folder/'participant_feedback.csv').open('w',encoding='utf-8-sig',newline='') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(flat));writer.writeheader();writer.writerow(flat)
        summary=json.loads((folder/'host_summary.json').read_text(encoding='utf-8'));summary['participant_feedback']=payload
        write_json(folder/'host_summary.json',summary)
        self._archive_session(folder)

    def reopen_last_feedback(self):
        if self._busy:return self._notice('请等待当前保存完成。')
        self._feedback_force=True
        try:return super().reopen_last_feedback()
        finally:self._feedback_force=False

    def disconnect_device(self):
        if self.plugin_running or self._busy:return messagebox.showwarning('任务运行中','先中止并保存，再断开。')
        self._validation_ack=None
        if self.preflight_active or self.stream.recording_status()['active']:
            return self._notice('请先停止并保存当前记录，再断开设备。')
        return super().disconnect_device()

    def on_close(self):
        if self._busy:return messagebox.showinfo('正在保存','请等待后台导出完成，避免产生不完整ZIP。')
        if self.plugin_running:
            if messagebox.askyesno('退出前保存','中止当前实验并保存？保存完成后可关闭。'):
                self.plugin_finish(True,'USER_CLOSE')
            return
        if self.preflight_active:
            self.abort_preflight('USER_CLOSE');return
        if self.stream.recording_status()['active']:
            self.stop_and_export_session();return
        self._close_now()

    def _close_now(self):
        return super().on_close()

from eeg_rc7_support import RC7Mixin

from eeg_rld_ui import RLDControlMixin
from eeg_managed_plugins import ManagedPluginMixin

class EEGPlatformV20(ManagedPluginMixin,RLDControlMixin,RC7Mixin,LegacyEEGPlatformV20):
    pass

def main():
    app=EEGPlatformV20();app.mainloop()

if __name__=='__main__':main()
