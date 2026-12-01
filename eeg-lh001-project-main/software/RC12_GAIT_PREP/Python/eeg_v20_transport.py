"""EG23 transport. Network, disk and Tk are independent; RLD preview polls outside task recording."""
from __future__ import annotations
import csv
import http.client
import json
from pathlib import Path
import queue
import socket
import struct
import threading
import time
import zlib
import uuid
from collections import deque
import numpy as np

STALL_WARN_S = 0.75
STALL_ABORT_S = 10.0
FS = 250
HOST = '192.168.4.1'
PORT = 9001
FRAME = struct.Struct('<4sIQQIHH8I16iI')
CHANNELS = ['Fp1','F3','F7','C3','T7','P3','O1','Fz','Fp2','F4','F8','C4','T8','P4','O2','Cz']

class StatusCache:
    lock = threading.Lock()
    status = {}
    error = ''
    def start(self): pass
    def stop(self): pass
    def get(self):
        with self.lock: return dict(self.status), self.error
    @classmethod
    def set(cls, status, error=''):
        with cls.lock: cls.status, cls.error = dict(status), error

def get_status(host=HOST, port=80, timeout=3):
    c = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        c.request('GET', '/status')
        r = c.getresponse()
        if r.status != 200: raise ConnectionError(f'状态HTTP {r.status}')
        from eeg_rld_control import read_json
        return read_json(r)
    finally: c.close()

def check_device(s):
    if s.get('fw_id') != 'EEG_LH001_V24_CAPTURE':
        raise ValueError('固件不匹配：请刷本包 V24；V22/V23 不用于 V20 正式时间轴')
    if s.get('fw_revision') not in ('20261019_RC4','20261019_RC6_CANDIDATE','20261020_RC7_CAPTURE','20261022_RC8_LINKFIX','20261027_RC8_RLD_CONTROL_V1','20261103_RC9_RATE_RLD_V1','20261104_RC10_JOINT_V1','20261107_RC11_RECOVERY_V1','20261108_RC12_TIMING_DIAG_V1'):
        raise ValueError('固件版本不匹配：请使用配套RC11固件')
    runtime_preview=(s.get('fw_revision') in ('20261027_RC8_RLD_CONTROL_V1','20261103_RC9_RATE_RLD_V1','20261104_RC10_JOINT_V1','20261107_RC11_RECOVERY_V1','20261108_RC12_TIMING_DIAG_V1') and s.get('rld_control_protocol')=='RLD_CONTROL_V1')
    if (s.get('bench_only') or s.get('rld_drive_enabled')) and not runtime_preview:
        raise ValueError('RLD离体固件只能使用专用记录器，不能进入真人实验平台')
    if not s.get('startup_config_ok') or not s.get('acquisition_enabled'):
        raise ValueError('设备寄存器自检或采集任务未通过')
    if s.get('target_hz') != FS:
        raise ValueError('本平台固定目标250 Hz；不能混用200 Hz或旧排障配置，请刷本包RC11')
    if s.get('afe_pga_gain') not in (12,24): raise ValueError('未知增益')
    return s

class Parser:
    def __init__(self):
        self.buffer=bytearray(); self.crc_errors=0; self.resync_bytes=0
    def feed(self, data):
        self.buffer.extend(data); out=[]
        while len(self.buffer)>=4:
            p=self.buffer.find(b'EG23')
            if p<0:
                n=max(0,len(self.buffer)-3)
                self.resync_bytes+=n; del self.buffer[:n]; break
            if p: self.resync_bytes+=p; del self.buffer[:p]
            if len(self.buffer)<132: break
            raw=bytes(self.buffer[:132])
            if zlib.crc32(raw[:128]) & 0xffffffff != struct.unpack_from('<I',raw,128)[0]:
                self.crc_errors+=1; self.resync_bytes+=1; del self.buffer[0]; continue
            fields=FRAME.unpack(raw)
            if fields[3]<fields[2] or any(v<-(1<<23) or v>=(1<<23) for v in fields[15:31]):
                raise ValueError('设备帧字段越界')
            out.append((raw,fields)); del self.buffer[:132]
        return out

def legacy_frame(values):
    return b'\xab\xcd'+b''.join((int(v)&0xffffff).to_bytes(3,'little') for v in values)+b'\xdc\xba'

class Recorder:
    """Bounded producer queue. Disk failure is fatal, never silent loss."""
    def __init__(self, path, status, baseline):
        self.path=str(path); self.started_at=time.time(); self.frames=0; self.written=0
        self.error=''; self.q=queue.Queue(4096); self.done=threading.Event()
        self.baseline=baseline; self.final_counters={}; self.status=dict(status)
        self.finish_lock=threading.Lock();self.finished_report=None;self.connection_info={}
        self.folder=Path(path).parent; self.folder.mkdir(parents=True,exist_ok=True)
        # Open synchronously so a permissions error is reported before task onset.
        self.raw=open(path,'wb',buffering=1024*1024)
        try: self.exact=open(self.folder/'raw_eg23.bin','wb',buffering=1024*1024)
        except Exception: self.raw.close(); raise
        self.thread=threading.Thread(target=self.worker,name='EEG_DISK',daemon=True)
        self.thread.start()
    def submit(self, raw, fields, arrival):
        if self.error: raise IOError(self.error)
        try: self.q.put_nowait((raw,fields,arrival))
        except queue.Full:
            self.error='磁盘写入队列已满；本次会话不完整，已停止接收'
            raise IOError(self.error)
        self.frames+=1
    def worker(self):
        try:
            with open(self.folder/'sample_timestamps.csv','w',encoding='utf-8',newline='') as fp:
                w=csv.writer(fp);w.writerow(['frame_index','sequence','device_start_us','device_end_us','host_arrival_mono_ns','flags']+[f'mux{i}_offset_us' for i in range(8)])
                last_flush=time.monotonic()
                while not self.done.is_set() or not self.q.empty():
                    try: item=self.q.get(timeout=.1)
                    except queue.Empty: continue
                    raw,f,arrival=item
                    self.exact.write(raw); self.raw.write(legacy_frame(f[15:31]))
                    w.writerow([self.written,f[1],f[2],f[3],arrival,f[4],*f[7:15]])
                    self.written+=1
                    if time.monotonic()-last_flush>1:
                        self.raw.flush();self.exact.flush();fp.flush();last_flush=time.monotonic()
        except Exception as exc: self.error=f'磁盘记录失败：{exc}'
        finally:
            for fp in (self.raw,self.exact):
                try: fp.close()
                except Exception as exc: self.error=str(exc)
    def finish(self):
        with self.finish_lock:
            if self.finished_report is not None:return self.finished_report
            self.finished_report=self._finish_once()
            return self.finished_report
    def _finish_once(self):
        self.done.set();self.thread.join(timeout=30)
        if self.thread.is_alive():
            raise TimeoutError('磁盘30秒未结束；不可归档正在写入的会话，请检查存储设备')
        report=self.info();report.update(status_before=self.status,connection_end=self.connection_info,
            counter_baseline=self.baseline,counter_end=self.final_counters,
            counter_delta={k:self.final_counters.get(k,0)-v for k,v in self.baseline.items()})
        (self.folder/'transport_record.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        return report
    def info(self):
        return dict(path=self.path,frames=self.frames,written_frames=self.written,started_at=self.started_at,error=self.error)

class EEGStream:
    def __init__(self, host=HOST, port=PORT, status_port=80):
        self.host=host;self.port=port;self.status_port=status_port
        self.lock=threading.RLock();self.stop_event=threading.Event();self.thread=None;self.sock=None
        self.connected=False;self.error='';self.total_frames=0;self.record=None;self.last_record=None
        self.buffers=[deque(maxlen=FS*5) for _ in range(16)]
        self.preview_frames=deque(maxlen=FS*5)
        self.rld_tap=None
        self.times=deque(maxlen=FS*2);self.arrival=0;self.last_seq=None;self.last_device=None
        self.parser=Parser();self.gaps=0;self.duplicates=0;self.backwards=0;self.status={}
        self.record_path='';self.record_started_at=None
        self.probe_thread=None;self.fault_snapshots=[];self.last_probe=0;self.stall_active=False
        self.finishing=None;self.connection_id=uuid.uuid4().hex;self.link_state='STOPPED';self.connection_events=[]
    def log_link(self,state,reason=''):
        with self.lock:
            self.link_state=state
            self.connection_events.append(dict(time=time.time(),mono_ns=time.perf_counter_ns(),state=state,reason=reason,total_frames=self.total_frames))
            self.connection_events=self.connection_events[-100:]
    def probe_status(self, reason):
        # Fault-only HTTP, separate from receive and Tk; no healthy-stream polling.
        if self.probe_thread and self.probe_thread.is_alive():return
        if time.monotonic()-self.last_probe<2:return
        self.last_probe=time.monotonic()
        def run():
            item=dict(reason=reason,request_wall=time.time(),request_mono_ns=time.perf_counter_ns())
            try:
                item['status']=get_status(self.host,self.status_port,timeout=1.5)
                old=self.status.get('boot_id');new=item['status'].get('boot_id')
                item['boot_changed']=old is not None and new is not None and old!=new
            except Exception as exc:item['error']=str(exc)
            item['response_mono_ns']=time.perf_counter_ns()
            with self.lock:self.fault_snapshots.append(item)
        self.probe_thread=threading.Thread(target=run,name='EEG_FAULT_STATUS',daemon=True)
        self.probe_thread.start()
    def check_stall(self):
        age=time.monotonic()-self.arrival
        if age>=STALL_WARN_S and not self.stall_active:
            self.stall_active=True;self.log_link('STALLED','暂时没有新帧，保持TCP等待恢复')
        if age>=3:self.probe_status('NO_VALID_FRAME')
        if age>=STALL_ABORT_S:raise TimeoutError('10秒未收到有效帧；已保存中断前数据')
    def counters(self):
        return dict(sequence_gaps=self.gaps,duplicates=self.duplicates,backwards=self.backwards,
                    crc_errors=self.parser.crc_errors,resync_bytes=self.parser.resync_bytes)
    def start(self):
        if self.thread and self.thread.is_alive(): return
        if self.record or self.finishing or self.rld_tap is not None:raise RuntimeError('请先保存当前记录，再重新连接；不能拼接断连前后的时间轴')
        self.stop_event.clear();self.error=''
        self.log_link('CONNECTING')
        self.thread=threading.Thread(target=self.worker,name='EEG_NET',daemon=True);self.thread.start()
    def stop(self,wait=False,timeout=4):
        self.stop_event.set()
        if self.sock:
            try:self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:pass
        if wait and self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout)
            if self.thread.is_alive():raise TimeoutError('旧连接尚未退出，请稍后重连')
    def clear(self):
        with self.lock:
            for b in self.buffers:b.clear()
            self.times.clear();self.preview_frames.clear()
    def rld_window(self):
        with self.lock:return list(self.preview_frames)
    def begin_rld_tap(self,tap):
        with self.lock:
            if self.record or self.finishing or self.rld_tap is not None:raise RuntimeError('已有记录任务，不能启动自动RLD对照。')
            if not self.connected:raise ConnectionError('设备数据连接未建立。')
            self.rld_tap=tap
    def end_rld_tap(self,tap):
        with self.lock:
            if self.rld_tap is tap:self.rld_tap=None
    def start_recording(self,path):
        with self.lock:
            if self.rld_tap is not None:raise RuntimeError('自动RLD对照正在记录，不能同时开始普通任务。')
            if self.record or self.finishing:raise RuntimeError('已有采集记录或写盘未结束，不可覆盖')
            if not self.connected:raise ConnectionError('采集链路未连接')
            if self.status.get('rld_drive_enabled') or self.status.get('rld_fault'):
                raise ValueError('RLD开启或故障状态不能开始普通任务记录。')
            self.record=Recorder(path,self.status,self.counters());self.last_record=self.record
            self.record_path=str(path);self.record_started_at=self.record.started_at
    def stop_recording(self):
        # Stop capturing before waiting for diagnostic HTTP. Do not hold the receive lock.
        with self.lock:
            r=self.record or self.finishing;self.record=None
            if r:
                self.finishing=r;r.final_counters=self.counters()
                r.connection_info=dict(connection_id=self.connection_id,state=self.link_state,error=self.error,events=list(self.connection_events))
        if r is None:return self.recording_status()
        if self.probe_thread and self.probe_thread.is_alive():self.probe_thread.join(1.8)
        with self.lock:
            r.connection_info['fault_status_snapshots']=list(self.fault_snapshots)
            r.connection_info['fault_probe_pending']=bool(self.probe_thread and self.probe_thread.is_alive())
        try:return r.finish()
        finally:
            with self.lock:
                if self.finishing is r and not r.thread.is_alive():self.finishing=None
    def recording_status(self):
        with self.lock:
            r=self.record or self.last_record
            d=r.info() if r else dict(path='',frames=0,started_at=None,error='')
            return dict(d,active=self.record is not None,finishing=self.finishing is not None)
    def snapshot(self):
        with self.lock:
            age=time.monotonic()-self.arrival if self.arrival else float('inf')
            fps=(len(self.times)-1)*1e6/(self.times[-1]-self.times[0]) if len(self.times)>1 and self.times[-1]>self.times[0] and age<2 else 0
            return dict(connected=self.connected,error=self.error,total_frames=self.total_frames,link_state=self.link_state,connection_id=self.connection_id,
                fps=round(fps,2),resync_bytes=self.parser.resync_bytes,data=[np.asarray(b,dtype=float) for b in self.buffers],
                device_last_us=self.last_device,age_s=age,**{k:v for k,v in self.counters().items() if k!='resync_bytes'})
    def accept(self,raw,f,arrival):
        with self.lock:
            if self.last_seq is not None:
                delta=(f[1]-self.last_seq)&0xffffffff
                if delta==0:self.duplicates+=1;raise ValueError('重复设备帧')
                if delta>0x80000000:self.backwards+=1;raise ValueError('序号倒退/设备重启')
                self.gaps+=delta-1
            if self.last_device is not None and f[2]<=self.last_device:
                self.backwards+=1;raise ValueError('设备时钟倒退')
            if self.stall_active:
                self.stall_active=False;self.log_link('RECOVERED','数据恢复；时序受影响阶段由导出审查')
            self.last_seq=f[1];self.last_device=f[2];self.times.append(f[2]);self.arrival=time.monotonic()
            self.total_frames+=1;self.preview_frames.append((raw,f,arrival))
            if self.rld_tap is not None:self.rld_tap.submit(raw,f,arrival)
            for b,v in zip(self.buffers,f[15:31]):b.append(v)
            if self.record:
                self.record.submit(raw,f,arrival)
                if self.status.get('rld_control_protocol')=='RLD_CONTROL_V1' and f[4]&48:
                    raise ValueError('任务记录中出现RLD开启/故障帧；已保留原始帧，停止任务。')
    def worker(self):
        try:
            self.status=check_device(get_status(self.host,self.status_port))
            StatusCache.set(self.status)
            self.parser=Parser();self.last_seq=None;self.last_device=None;self.times.clear();self.preview_frames.clear()
            self.sock=socket.create_connection((self.host,self.port),timeout=3)
            self.sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,1024*1024)
            self.sock.settimeout(.5);self.connected=True;self.arrival=time.monotonic();self.log_link('STREAMING')
            while not self.stop_event.is_set():
                try:chunk=self.sock.recv(65536)
                except socket.timeout:
                    self.check_stall()
                    continue
                if not chunk:raise ConnectionError('TCP连接已关闭；已保留数据，请重连后另开记录')
                for raw,f in self.parser.feed(chunk):self.accept(raw,f,time.perf_counter_ns())
                self.check_stall()
        except Exception as exc:
            if not self.stop_event.is_set():
                self.probe_status('CONNECTION_ENDED: '+str(exc));self.error=str(exc)
        finally:
            self.connected=False
            self.log_link('STOPPED' if self.stop_event.is_set() else 'DISCONNECTED',self.error)
            if self.sock:self.sock.close();self.sock=None
            # Recorder remains available to the main task's abort/export path.
