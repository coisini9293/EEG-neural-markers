"""Bounded RLD control and isolated snapshot comparison; no Tk in network workers."""
from __future__ import annotations
import csv
from datetime import datetime
import http.client
import json
from pathlib import Path
import queue
import threading
import time
import zipfile
import zlib
import secrets
from collections import deque
from eeg_http import HTTP_EVENTS,TRANSIENT_ERRORS,event,read_json,request
import numpy as np
from eeg_rld_analysis import spectral_metrics, compare_stages, write_report, save_json

REVISION='20261107_RC11_RECOVERY_V1'
SUPPORTED_REVISIONS=('20261027_RC8_RLD_CONTROL_V1','20261103_RC9_RATE_RLD_V1','20261104_RC10_JOINT_V1',REVISION,'20261108_RC12_TIMING_DIAG_V1')
PROTOCOL='RLD_CONTROL_V1'
CONFIG_KEYS=('boot_id','fw_revision','afe_pga_gain','target_hz','mux_settle_us','spi_hz',
             'reverse_scan','discard_first','test_pattern','drdy_polling')
DEVICE_ERROR_KEYS=('scan_timeouts','edge_errors','ring_overflow','tcp_errors','send_fatal_count','send_timeout_count')


def supported(status):
    return status.get('fw_revision') in SUPPORTED_REVISIONS and status.get('rld_control_protocol')==PROTOCOL


def validate_status(status):
    if not supported(status):
        raise ValueError('当前固件不支持本开关；请刷入本包RC11固件；也兼容原RC8 RLD控制协议。')
    if not status.get('startup_config_ok') or not status.get('acquisition_enabled'):
        raise ValueError('设备启动检查或采集任务未通过。')
    if status.get('test_pattern')!=0:raise ValueError('内部测试输入模式不能用于本对照。')
    return status


def apply_command(stream,action,seconds=120,isolated=False,human_ack=False,hardware_ack=False):
    if action not in ('on','off','readback'):raise ValueError('未知RLD命令。')
    try:before=validate_status(request(stream.host,stream.status_port))
    except TRANSIENT_ERRORS:
        if action!='off':raise
        # OFF is still sent when the status endpoint is temporarily unavailable.
        # Success still requires a later register/command-ID readback.
        before={}
    token=secrets.randbelow(2147483646)+1
    token_supported=before.get('control_client_token_supported') is True
    if action=='on':
        if human_ack:
            if isolated or not hardware_ack or before.get('human_rld_joint_validation_supported') is not True:
                raise ValueError('真人联合验证需要新固件及硬件条件确认，不能同时声明离体。')
        elif not isolated:raise ValueError('请选择真实场景并确认对应条件。')
        if stream.recording_status().get('active'):raise ValueError('记录任务运行中，不能开启RLD。')
        if before.get('rld_fault'):raise ValueError('RLD读回故障已锁定；保持关闭，先断电检查。')
        if not 10<=int(seconds)<=180:raise ValueError('开启时间应为10～180秒。')
    scope='human_ack=1&hardware_ack=1' if human_ack else 'isolated=1'
    route=f'/rld/on?{scope}&seconds={int(seconds)}' if action=='on' else '/rld/'+action
    if token_supported:route+=('&' if '?' in route else '?')+f'client_token={token}'
    request_id=None
    try:
        response=request(stream.host,stream.status_port,route,'POST')
        request_id=response.get('request_id')
        if type(request_id) is not int or request_id<=0:raise ValueError('固件未返回命令编号，未确认执行。')
    except TRANSIENT_ERRORS:
        if not token_supported:raise
        event('POST_RESPONSE_LOST',action=action,client_token=token)
        # Reconcile by the exact token in RC11 status, not by observing ON alone.

    end=time.monotonic()+5
    while time.monotonic()<end:
        state=validate_status(request(stream.host,stream.status_port))
        if before and state.get('boot_id')!=before.get('boot_id'):raise ValueError('控制期间设备重启，状态未确认。')
        if request_id is None:
            if state.get('control_client_token')!=token:
                time.sleep(.08);continue
            request_id=state.get('control_client_request_id')
            if type(request_id) is not int or request_id<=0:raise ValueError('设备未提供可核对的命令编号。')
        if token_supported and (state.get('control_client_token')!=token or state.get('control_client_request_id')!=request_id):
            raise ValueError('本次命令被其他控制请求取代，状态不能归属于本次操作。')
        if state.get('control_applied_id')==request_id:
            if state.get('control_requested_id')!=request_id:raise ValueError('命令被其他请求或自动关闭取代，请刷新状态。')
            expected=action=='on' if action!='readback' else before.get('rld_drive_enabled') is True
            if state.get('rld_drive_enabled') is not expected or state.get('rld_head_readback',-1)&15!=(5 if expected else 1):
                raise ValueError('链首寄存器读回与请求不符，不能认定切换成功。')
            if action=='on' and state.get('rld_fault'):raise ValueError('开启后读回故障，设备已请求关闭。')
            return state
        time.sleep(.08)
    raise TimeoutError('等待扫描边界执行并读回超时；状态未知。')


class RldController:
    def __init__(self):
        self.lock=threading.RLock();self.jobs=queue.Queue();self.events=queue.Queue()
        self.stream=None;self.state={};self.error='';self.checked=0.;self.busy=False
        self.stop_event=threading.Event();self.thread=threading.Thread(target=self._worker,name='RLD_CONTROL',daemon=True)
        self.thread.start()
    def bind(self,stream):
        with self.lock:
            if stream is not self.stream:
                self.stream=stream;self.state={};self.error='';self.checked=0
    def snapshot(self):
        with self.lock:
            return dict(state=dict(self.state),error=self.error,age=time.monotonic()-self.checked if self.checked else float('inf'),busy=self.busy)
    def submit(self,action,**kwargs):
        with self.lock:
            if self.busy:raise RuntimeError('正在确认RLD操作，请稍候。')
            if self.stream is None or not self.stream.snapshot().get('connected'):raise ConnectionError('尚未连接真实设备。')
            self.busy=True;self.jobs.put((action,self.stream,kwargs))
    def _publish(self,stream,state):
        from eeg_v20_transport import StatusCache
        with self.lock:
            if stream is not self.stream:return
            self.state=dict(state);self.error='';self.checked=time.monotonic()
        with stream.lock:stream.status=dict(state)
        StatusCache.set(state)
    def _worker(self):
        last_poll=0
        while not self.stop_event.is_set():
            try:action,stream,kwargs=self.jobs.get(timeout=.15)
            except queue.Empty:
                with self.lock:stream=self.stream;busy=self.busy
                if stream is None or busy or not stream.snapshot().get('connected'):continue
                if not supported(stream.status) or stream.recording_status().get('active'):continue
                if time.monotonic()-last_poll<2:continue
                last_poll=time.monotonic()
                try:
                    state=validate_status(request(stream.host,stream.status_port));self._publish(stream,state)
                    self.events.put(('poll',state,None))
                except Exception as exc:
                    with self.lock:self.error=str(exc)
                    self.events.put(('poll',None,str(exc)))
                continue
            try:
                if stream is not self.stream:raise RuntimeError('连接已更换，取消旧连接的操作。')
                if action=='auto_run':
                    result=kwargs['function'](stream,lambda state:self._publish(stream,state))
                    if not result.get('off_confirmed'):
                        with self.lock:self.error='自动实验结束时未确认RLD关闭，当前状态未知。';self.checked=0
                elif action in ('capture','pair_baseline','pair_compare'):
                    # Capture checks a fresh status and associates it with a specific stream.
                    state=validate_status(request(stream.host,stream.status_port));self._publish(stream,state)
                    result=kwargs['function'](stream,state)
                else:
                    result=apply_command(stream,action,**kwargs);self._publish(stream,result)
                self.events.put((action,result,None))
            except Exception as exc:
                with self.lock:self.error=str(exc);self.checked=0
                self.events.put((action,None,str(exc)))
            finally:
                with self.lock:self.busy=False
    def stop(self):self.stop_event.set()
    def formal_allowed(self,stream):
        if not supported(stream.status):return True
        snap=self.snapshot();s=snap['state']
        return (self.stream is stream and not snap['busy'] and not snap['error'] and snap['age']<4
                and s.get('boot_id')==stream.status.get('boot_id') and not s.get('rld_fault')
                and s.get('rld_drive_enabled') is False and s.get('rld_requested_on') is False
                and s.get('rld_head_readback',-1)&15==1
                and s.get('control_requested_id')==s.get('control_applied_id'))


def eligible_window(entries,status,settle_seconds=5,min_span=4.8):
    validate_status(status)
    if status.get('rld_fault'):raise ValueError('设备有RLD读回故障，不能比较。')
    if status.get('control_requested_id')!=status.get('control_applied_id'):raise ValueError('设备仍在切换，等待读回。')
    on=status.get('rld_drive_enabled') is True
    if status.get('rld_head_readback',-1)&15!=(5 if on else 1):raise ValueError('寄存器与状态不一致。')
    cutoff=status.get('rld_applied_at_us',0)+settle_seconds*1e6
    tail=[]
    # Use a contiguous suffix only. Old/mixed-stage frames never enter a snapshot.
    for entry in reversed(entries):
        raw,f,arrival=entry
        if f[2]<cutoff or bool(f[4]&16)!=on or f[4]&32:break
        tail.append(entry)
    tail.reverse()
    if not tail:raise ValueError('等待切换稳定后的新数据；通常需约10秒。')
    end=tail[-1][1][2];tail=[x for x in tail if x[1][2]>=end-5_000_000]
    if len(tail)<1024 or (tail[-1][1][2]-tail[0][1][2])/1e6<min_span:
        raise ValueError('稳定等待5秒后还需约5秒窗口，通常切换后约10秒可保存。')
    previous=None
    for raw,f,arrival in tail:
        if zlib.crc32(raw[:128])&0xffffffff!=f[-1]:raise ValueError('窗口存在CRC错误。')
        if f[4]&8:raise ValueError('窗口包含转换失败标记。')
        if f[3]<f[2] or any(x>f[3]-f[2] for x in f[7:15]):raise ValueError('槽位时间戳越界。')
        if previous is not None and (((f[1]-previous[1])&0xffffffff)!=1 or f[2]<=previous[2]):
            raise ValueError('窗口存在缺帧或时标异常。')
        previous=f
    return tail


class SnapshotComparison:
    def __init__(self,root):
        self.root=Path(root);self.folder=None;self.stages={};self.connection=None
        self.config=None;self.mains=None;self.counters=None;self.device_counters=None
    def capture(self,label,stream,status,mains,source='DEVICE_BENCH'):
        if source not in ('DEVICE_BENCH','HUMAN_VALIDATION'):raise ValueError('请选择实际采集场景。')
        if self.stages and next(iter(self.stages.values())).get('source')!=source:raise ValueError('场景改变，请开始新对照。')
        order=['OFF1','ON','OFF2']
        if len(self.stages)>=3 or label!=order[len(self.stages)]:
            raise ValueError('请按 OFF1 → ON → OFF2 顺序保存，或开始新对照。')
        if status.get('rld_drive_enabled') is not (label=='ON'):raise ValueError('当前开关状态不符合所选阶段。')
        if stream.recording_status().get('active'):raise ValueError('先停止原平台任务记录，再保存RLD对照。')
        snap=stream.snapshot()
        if not snap.get('connected') or snap.get('age_s',999)>1:raise ValueError('没有新设备帧。')
        config={key:status.get(key) for key in CONFIG_KEYS}
        if self.config is not None and (config!=self.config or stream.connection_id!=self.connection):
            raise ValueError('设备配置、重启标识或连接已变化，请开始新对照。')
        if self.mains is not None and mains!=self.mains:raise ValueError('对照期间不能更改工频选择。')
        entries=eligible_window(stream.rld_window(),status)
        if self.stages and entries[0][1][2]<=list(self.stages.values())[-1]['device_last_us']:
            raise ValueError('窗口与上一阶段重叠，等待新数据后保存。')
        # Analyze before creating a stage directory, so a rejected window can be retried.
        frames=[x[1] for x in entries]
        analysis=spectral_metrics(frames,status['afe_pga_gain'],tone_hz=None)
        if self.folder is None:
            self.root.mkdir(parents=True,exist_ok=True)
            self.folder=self.root/('RLD_WINDOW_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            self.folder.mkdir();self.config=config;self.connection=stream.connection_id;self.mains=mains;self.counters=stream.counters()
            self.device_counters={k:status.get(k,0) for k in DEVICE_ERROR_KEYS}
        folder=self.folder/label;folder.mkdir(exist_ok=False)
        issues=[]
        current=stream.counters()
        if any(current[k]!=self.counters[k] for k in self.counters):issues.append('本次对照期间传输错误计数变化。')
        device_delta={k:status.get(k,0)-self.device_counters[k] for k in DEVICE_ERROR_KEYS}
        if any(device_delta.values()):issues.append('本次对照期间设备采集/传输错误计数变化。')
        with (folder/'raw_eg23.bin').open('wb') as fp:
            for raw,_,_ in entries:fp.write(raw)
        with (folder/'timestamps.csv').open('w',encoding='utf-8-sig',newline='') as fp:
            w=csv.writer(fp);w.writerow(['sequence','device_start_us','device_end_us','flags','host_monotonic_ns']+[f'offset{i}_us' for i in range(8)])
            for _,f,arrival in entries:w.writerow([f[1],f[2],f[3],f[4],arrival,*f[7:15]])
        item=dict(stage=label,frame_count=len(frames),device_span_s=(frames[-1][2]-frames[0][2])/1e6,
                  device_first_us=frames[0][2],device_last_us=frames[-1][2],issues=issues,
                  analysis=analysis,status_at_capture=status,
                  source=source,data_source=source+'_RLD_WINDOW',isolated_load_declared=source=='DEVICE_BENCH',
                  actual_physical_isolation_verified_by_software=False,counters=current,
                  device_error_counter_delta=device_delta)
        save_json(folder/'analysis.json',item);self.stages[label]=item
        report=dict(schema='RC8_RLD_WINDOW_REPORT_V1',stages=self.stages,mains_hz=self.mains,tone_hz=None,error='',
                    source=source,scope='operator_declared_source_broadcast_both_chips',window_preview_only=True,
                    complete=len(self.stages)==3,
                    notice='每阶段约5秒的快速窗口对照；不是120秒验收，不证明人体安全或信号保真。')
        if report['complete']:report['comparison']=compare_stages(self.stages,self.mains,tone_hz=None)
        write_report(self.folder,report)
        for filename in ('report.html','结果说明.txt'):
            path=self.folder/filename
            if path.suffix=='.html':
                text=path.read_text(encoding='utf-8').replace('<h1>','<p><b>每阶段约5秒：快速窗口预览，不是长期验收；无固定测试信号，不能证明信号保真。</b></p><h1>',1)
                path.write_text(text,encoding='utf-8')
            else:
                text=path.read_text(encoding='utf-8-sig');path.write_text('每阶段约5秒快速窗口，非长期验收。\n'+text,encoding='utf-8-sig')
        dest=self.folder.with_suffix('.zip')
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as archive:
            for path in self.folder.rglob('*'):
                if path.is_file():archive.write(path,path.relative_to(self.folder.parent))
        return dict(folder=str(self.folder),zip=str(dest),stage=label,complete=report['complete'],
                    verdict=report.get('comparison',{}).get('verdict','窗口已保存，继续下一阶段。'))


def live_metrics(entries,status,channel):
    from scipy.signal import welch
    selected=eligible_window(entries,status)
    frames=[x[1] for x in selected]
    times=np.array([f[2]+f[7+channel%8] for f in frames],dtype=float);times=(times-times[0])/1e6
    if np.any(np.diff(times)<=0):raise ValueError('当前通道时标异常。')
    fs=(len(times)-1)/(times[-1]-times[0])
    if np.max(np.diff(times))>2.5*np.median(np.diff(times)):raise ValueError('窗口含长采样间隔。')
    codes=np.array([f[15+channel] for f in frames],dtype=float)
    scale=2.5e6/(status['afe_pga_gain']*8388607)
    grid=np.arange(0,times[-1],1/fs);values=np.interp(grid,times,codes)*scale
    f,p=welch(values,fs=fs,nperseg=min(round(fs*4),len(values)),detrend='constant')
    width=f[1]-f[0]
    power=lambda center:float(np.sum(p[(f>=center-1)&(f<=center+1)])*width)
    return dict(fs=fs,p50=power(50),p60=power(60),near_pct=float(np.mean(np.abs(codes)>=7969177)*100),
                f=f,psd_db=10*np.log10(np.maximum(p,1e-20)),frames=len(frames))
