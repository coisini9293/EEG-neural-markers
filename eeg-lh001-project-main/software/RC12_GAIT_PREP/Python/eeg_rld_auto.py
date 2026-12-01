"""Isolated-load 21-segment RLD experiment. Never invoked automatically on import.

One controller worker owns all commands. Acquisition only enqueues immutable frames.
Real device timestamps define the 10 s settling and 20 s analysis windows.
"""
from __future__ import annotations
import csv
from datetime import datetime
import json
from pathlib import Path
import queue
import statistics
import threading
import time
import zipfile
import zlib
import traceback

from eeg_rld_analysis import compare_stages,save_json,spectral_metrics
from eeg_rld_control import CONFIG_KEYS,DEVICE_ERROR_KEYS,apply_command,request,validate_status,HTTP_EVENTS

SEGMENTS=21
SETTLE_SECONDS=10
ANALYSIS_SECONDS=20
NOMINAL_SECONDS=SEGMENTS*(SETTLE_SECONDS+ANALYSIS_SECONDS)


class ExperimentCancelled(Exception):pass


class RawTap:
    """No disk, network, or blocking waits on the acquisition thread."""
    def __init__(self):self.queue=queue.Queue(8192);self.error=''
    def submit(self,raw,fields,arrival):
        if self.error:return
        try:self.queue.put_nowait((raw,fields,arrival))
        except queue.Full:self.error='自动记录队列已满，存在数据丢失，实验必须中止。'


def summarize(segments,mains,complete):
    rounds=[]
    for i in range(1,len(segments)-1,2):
        a,b,c=segments[i-1:i+2]
        result=compare_stages({'OFF1':a,'ON':b,'OFF2':c},mains,tone_hz=None)
        rows=result['rows'];valid=result['comparable_channels']>=12 and not result['stage_issues']
        rounds.append(dict(round=len(rounds)+1,segments=[a['segment'],b['segment'],c['segment']],
                           valid=valid,improved=valid and result['improved_channels']>=12,
                           worsened=valid and sum(x['increased'] for x in rows)>=12,comparison=result))
    channels=[]
    for ch in range(16):
        rows=[r['comparison']['rows'][ch] for r in rounds if r['comparison']['rows'][ch]['comparable']]
        reductions=[min(r['reduction_vs_off1_db'],r['reduction_vs_off2_db']) for r in rows]
        ndown=sum(r['improved'] for r in rows);nup=sum(r['increased'] for r in rows)
        median=statistics.median(reductions) if reductions else None
        channels.append(dict(channel=ch,valid_rounds=len(rows),improved_rounds=ndown,worsened_rounds=nup,
                             median_conservative_reduction_db=median,
                             stable_improvement=len(rows)>=8 and ndown>=8,
                             stable_worsening=len(rows)>=8 and nup>=8))
    valid=sum(r['valid'] for r in rounds);down=sum(r['improved'] for r in rounds);up=sum(r['worsened'] for r in rounds)
    stable=sum(c['stable_improvement'] for c in channels);worse=sum(c['stable_worsening'] for c in channels)
    if not complete:decision='INCOMPLETE';verdict='实验未完整完成，不能给出默认开启或关闭的建议。'
    elif valid<8:decision='INCONCLUSIVE';verdict='有效对照不足8轮，数据质量或关闭基准稳定性不足，暂时无法判断。'
    elif worse:decision='WORSENING';verdict='存在反复恶化的通道，当前测试配置不支持默认开启RLD。'
    elif stable>=12 and down>=8:
        decision='BENEFIT_REPRODUCED';verdict='本次离体负载和环境下，至少12路在至少8轮中重复出现工频改善，支持开启具有降干扰收益。'
    else:
        decision='NO_CLEAR_BENEFIT';verdict='未观察到稳定且覆盖至少12路的明显工频收益，目前证据不足以建议改成默认开启。'
    reductions=[r['comparison']['median_reduction_db'] for r in rounds if r['valid'] and r['comparison']['median_reduction_db'] is not None]
    median=statistics.median(reductions) if reductions else None
    return dict(decision=decision,verdict=verdict,rounds=rounds,channels=channels,valid_rounds=valid,
                improved_rounds=down,worsened_rounds=up,stable_improvement_channels=stable,
                stable_worsening_channels=worse,median_round_reduction_db=median,
                thresholds=dict(change_db=3,off_baseline_drift_db=3,maximum_near_rail_fraction=.001,
                                required_channels=12,required_rounds=8,total_rounds=10),
                note='各轮共享相邻关闭段，并非10个独立样本；阈值为探索性工程筛查，不是厂家验收标准。')


def result_text(report):
    c=report['summary'];segments=report['segments']
    lines=['RLD自动重复对照：10轮／21段',
           f"状态：{report['status']}；已完成{len(segments)}/21段；实际用时{report['elapsed_s']:.1f}秒。",
           '结论：'+c['verdict'],
           f"有效{c['valid_rounds']}/10轮；明显改善{c['improved_rounds']}轮；明显恶化{c['worsened_rounds']}轮。",
           f"重复改善通道{c['stable_improvement_channels']}/16路；重复恶化通道{c['stable_worsening_channels']}/16路。"]
    db=c['median_round_reduction_db']
    if db is not None:
        pct=100*(1-10**(-db/10));direction='下降' if db>=0 else '上升'
        lines.append(f"开启相对前后两段关闭：{report['mains_hz']}Hz工频功率{direction}约{abs(pct):.1f}%（{abs(db):.2f}dB，有效轮次保守变化中位数）。")
    for on,label in ((False,'关闭'),(True,'开启')):
        items=[s for s in segments if s['rld_on']==on]
        if items:
            maximum=max(c['near_rail_fraction'] for s in items for c in s['analysis']['channels'])*100
            rates=[s['analysis']['device_hz'] for s in items]
            lines.append(f'{label}：最高近满量程占比{maximum:.2f}%；实际采样率{min(rates):.2f}～{max(rates):.2f}Hz。')
    if report.get('error'):lines.append('中止／异常原因：'+report['error'])
    lines.append('结束关闭：'+('已读回确认链首0x01。' if report['off_confirmed'] else '未确认，当前RLD状态未知；请断电。'))
    if report.get('off_error'):lines.append('关闭确认失败：'+report['off_error'])
    lines.extend(['每段前10秒为稳定期、后20秒为分析期；频谱按设备真实时间戳计算，无工频陷波。',
                  '未输入已知测试信号，不能证明脑电保真或人体电气安全；未见明显收益也不能单独证明关闭已满足应用要求。'])
    return '\n'.join(lines)


class AutomaticRldExperiment:
    """Fixed production protocol; injected clock/IO exist only for hardware-free tests."""
    def __init__(self,root,progress=None,*,clock=time,command=apply_command,status_reader=None):
        self.root=Path(root);self.progress=progress or (lambda event:None)
        self.clock=clock;self.command=command
        self.status_reader=status_reader or (lambda s:request(s.host,s.status_port))
        self.cancel=threading.Event();self.folder=None;self.tap=RawTap();self.frames=0
        self.raw=None;self.csvfile=None;self.writer=None;self.last_sequence=None;self.last_device=None

    def _state(self,stream,publish,expected,config,command_id=None):
        s=validate_status(self.status_reader(stream))
        if {k:s.get(k) for k in CONFIG_KEYS}!=config:raise ValueError('设备重启或采集配置变化，自动对照已中止。')
        if (s.get('rld_fault') or s.get('rld_drive_enabled') is not expected or s.get('rld_requested_on') is not expected
                or s.get('rld_head_readback',-1)&15!=(5 if expected else 1)):
            raise ValueError('RLD读回、开关目标或故障状态不符合当前段。')
        if s.get('control_requested_id')!=s.get('control_applied_id'):
            raise ValueError('出现尚未执行的RLD控制请求。')
        if command_id is not None and s.get('control_applied_id')!=command_id:
            raise ValueError('检测到其他控制请求或自动关闭，当前段不能继续。')
        publish(s);return s

    def _drain(self,index,expected,cutoff=None,end=None,selected=None,final=False):
        while True:
            try:raw,f,arrival=self.tap.queue.get_nowait()
            except queue.Empty:break
            phase='FINAL_DRAIN' if final else 'CONTROL'
            if cutoff is not None:
                phase=('CONTROL' if f[2]<cutoff-SETTLE_SECONDS*1_000_000 else
                       'SETTLE' if f[2]<cutoff else 'ANALYSIS' if f[2]<end else 'AFTER_WINDOW')
            self.raw.write(raw)
            self.writer.writerow([self.frames,f[1],f[2],f[3],f[4],arrival,index,phase,*f[7:15]])
            self.frames+=1
            # After a failure, keep every queued byte even if later frames are also bad.
            if final:continue
            if zlib.crc32(raw[:128])&0xffffffff!=f[-1]:raise ValueError('连续记录中出现CRC错误。')
            if self.last_sequence is not None and ((f[1]-self.last_sequence)&0xffffffff)!=1:
                raise ValueError('连续记录中出现缺帧、重复或序号异常。')
            if self.last_device is not None and f[2]<=self.last_device:raise ValueError('连续记录中设备时间戳倒退。')
            self.last_sequence=f[1];self.last_device=f[2]
            if f[3]<f[2] or any(t>f[3]-f[2] for t in f[7:15]):raise ValueError('槽位时间戳越界。')
            if f[4]&32:raise ValueError('记录中出现RLD故障标记。')
            if phase in ('SETTLE','ANALYSIS') and (bool(f[4]&16)!=expected or f[4]&8):
                raise ValueError('当前段包含错误RLD状态或转换失败帧。')
            if phase=='ANALYSIS' and selected is not None:selected.append((raw,f,arrival))

    def _connected(self,stream,connection):
        if stream.connection_id!=connection:raise ValueError('设备连接已更换。')
        snap=stream.snapshot()
        if not snap.get('connected') or snap.get('error') or snap.get('age_s',999)>10:
            raise ConnectionError('设备断连或超过10秒没有新数据，自动对照已中止。')
        if self.tap.error:raise IOError(self.tap.error)
        if stream.recording_status().get('active'):raise ValueError('出现普通任务记录，自动对照已中止。')

    def run(self,stream,publish,*,mains,isolated=False,human_ack=False,hardware_ack=False):
        if isolated and human_ack:raise ValueError('真人和离体场景不能同时选择。')
        if not isolated and not (human_ack and hardware_ack):raise ValueError('请选择真实场景并确认RLD硬件条件。')
        source='DEVICE_BENCH' if isolated else 'HUMAN_VALIDATION'
        command_options=dict(isolated=isolated)
        if human_ack:command_options.update(human_ack=True,hardware_ack=hardware_ack)
        http_started=time.monotonic();exception_trace=''
        if mains not in (50,60):raise ValueError('工频应为50或60Hz。')
        self._connected(stream,stream.connection_id)
        if stream.recording_status().get('finishing'):raise ValueError('请等待其他记录保存完成。')
        started=self.clock.monotonic();connection=stream.connection_id;segments=[];status='FAILED';error=''
        off_confirmed=False;off_error='';attached=False;current_index=0
        self.folder=self.root/('RLD_AUTO_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        try:
            self.folder.mkdir(parents=True,exist_ok=False)
            initial=validate_status(self.status_reader(stream))
            if initial.get('rld_fault'):raise ValueError('RLD故障已锁定，不能开始自动实验。')
            config={k:initial.get(k) for k in CONFIG_KEYS}
            baseline_counters=stream.counters();device_counters={k:initial.get(k,0) for k in DEVICE_ERROR_KEYS}
            plan=dict(schema='RLD_AUTO_21_PLAN_V1',segments=SEGMENTS,rounds=10,settle_s=SETTLE_SECONDS,
                      analysis_s=ANALYSIS_SECONDS,nominal_s=NOMINAL_SECONDS,
                      states=['ON' if i%2 else 'OFF' for i in range(SEGMENTS)],mains_hz=mains,
                      source=source,data_source=source+'_AUTO_RLD_21',operator_declared_isolated=isolated,
                      operator_hardware_ack=hardware_ack,
                      physical_connection_detected_by_software=False,config=config,connection_id=connection)
            save_json(self.folder/'plan.json',plan)
            self.raw=(self.folder/'raw_eg23.bin').open('wb')
            self.csvfile=(self.folder/'sample_timestamps.csv').open('w',encoding='utf-8-sig',newline='')
            self.writer=csv.writer(self.csvfile)
            self.writer.writerow(['frame_index','sequence','device_start_us','device_end_us','flags','host_monotonic_ns',
                                  'segment','phase']+[f'offset{i}_us' for i in range(8)])
            stream.begin_rld_tap(self.tap);attached=True
            for index in range(SEGMENTS):
                current_index=index+1;on=bool(index%2);selected=[]
                if self.cancel.is_set():raise ExperimentCancelled('用户中止，已保留已收到的数据。')
                self._connected(stream,connection)
                s=self.command(stream,'on' if on else 'off',seconds=60,**command_options)
                publish(s)
                if {k:s.get(k) for k in CONFIG_KEYS}!=config:raise ValueError('切换时设备重启或采集配置变化。')
                command_id=s['control_applied_id']
                cutoff=s['rld_applied_at_us']+SETTLE_SECONDS*1_000_000
                end=cutoff+ANALYSIS_SECONDS*1_000_000
                wall_start=self.clock.monotonic();last_status=wall_start;last_flush=wall_start;last_progress=-1
                save_json(self.folder/f'segment_{index+1:02d}_start.json',s)
                while True:
                    if self.cancel.is_set():raise ExperimentCancelled('用户中止，已保留已收到的数据。')
                    self._connected(stream,connection)
                    self._drain(index+1,on,cutoff,end,selected)
                    now=self.clock.monotonic();elapsed=now-wall_start
                    if now-last_status>=2:
                        s=self._state(stream,publish,on,config,command_id);last_status=now
                        if any(stream.counters()[k]!=v for k,v in baseline_counters.items()):raise ValueError('传输错误计数变化。')
                        if any(s.get(k,0)!=v for k,v in device_counters.items()):raise ValueError('设备采集或传输错误计数变化。')
                    if now-last_flush>=.5:self.raw.flush();self.csvfile.flush();last_flush=now
                    if now-last_progress>=.25:
                        self.progress(dict(segment=index+1,total=SEGMENTS,on=on,
                                           phase='稳定等待' if elapsed<SETTLE_SECONDS else '记录分析数据',
                                           elapsed_s=min(NOMINAL_SECONDS,index*30+elapsed),nominal_s=NOMINAL_SECONDS,
                                           remaining_s=max(0,NOMINAL_SECONDS-index*30-elapsed),frames=self.frames))
                        last_progress=now
                    if elapsed>=SETTLE_SECONDS+ANALYSIS_SECONDS:
                        if self.last_device is not None and self.last_device>=end:break
                        if elapsed>SETTLE_SECONDS+ANALYSIS_SECONDS+10:
                            raise ValueError('段末新帧未完整到达，不能截短20秒分析窗口。')
                    self.clock.sleep(.05)
                s=self._state(stream,publish,on,config,command_id)
                self._drain(index+1,on,cutoff,end,selected)
                if len(selected)<1024:raise ValueError('分析段有效帧不足，不能补造或复用5秒缓存。')
                first,last=selected[0][1][2],selected[-1][1][2]
                if first-cutoff>200000 or end-last>200000:raise ValueError('分析段未完整覆盖20秒窗口。')
                frames=[x[1] for x in selected]
                analysis=spectral_metrics(frames,s['afe_pga_gain'],tone_hz=None)
                issues=[]
                if any(stream.counters()[k]!=v for k,v in baseline_counters.items()):issues.append('传输错误计数变化。')
                if any(s.get(k,0)!=v for k,v in device_counters.items()):issues.append('设备错误计数变化。')
                if issues:raise ValueError('；'.join(issues))
                item=dict(segment=index+1,rld_on=on,frame_count=len(frames),device_span_s=(last-first)/1e6,
                          device_first_us=first,device_last_us=last,analysis=analysis,issues=issues,status_at_end=s)
                folder=self.folder/f'SEG_{index+1:02d}_{"ON" if on else "OFF"}';folder.mkdir()
                with (folder/'raw_eg23.bin').open('wb') as fp:
                    for raw,_,_ in selected:fp.write(raw)
                save_json(folder/'analysis.json',item);segments.append(item)
                save_json(self.folder/'progress.json',dict(completed_segments=len(segments),segments=segments))
            status='COMPLETED'
        except ExperimentCancelled as exc:status='CANCELLED';error=str(exc)
        except Exception as exc:error=type(exc).__name__+': '+str(exc);exception_trace=traceback.format_exc()
        finally:
            # OFF is attempted for every started run, including cancellation and disk/HTTP failure.
            try:
                final=self.command(stream,'off',**command_options);publish(final)
                off_confirmed=(final.get('rld_drive_enabled') is False and final.get('rld_head_readback',-1)&15==1
                               and final.get('control_requested_id')==final.get('control_applied_id'))
                if not off_confirmed:off_error='关闭读回不一致。'
                if final.get('rld_fault'):status='FAILED';error+='；结束时设备报告RLD故障锁定。'
            except Exception as exc:off_error=str(exc)
            if attached:stream.end_rld_tap(self.tap)
            try:
                if self.raw is not None:self._drain(current_index,False,final=True)
            except Exception as exc:
                status='FAILED';error+='；结束记录异常：'+str(exc)
            for fp in (self.raw,self.csvfile):
                if fp is not None:
                    try:fp.close()
                    except Exception as exc:status='FAILED';error+='；写盘失败：'+str(exc)
            if not off_confirmed:status='FAILED'
        complete=status=='COMPLETED' and len(segments)==SEGMENTS and off_confirmed
        report=dict(schema='RLD_AUTO_21_REPORT_V1',status=status,complete=complete,error=error,
                    off_confirmed=off_confirmed,off_error=off_error,elapsed_s=self.clock.monotonic()-started,
                    nominal_s=NOMINAL_SECONDS,recorded_frames=self.frames,mains_hz=mains,segments=segments,
                    source=source,data_source=source+'_AUTO_RLD_21',hardware_safety_verified=False,
                    operator_hardware_ack=hardware_ack,exception_trace=exception_trace,
                    http_events=[dict(x) for x in HTTP_EVENTS if x['monotonic']>=http_started],
                    summary=summarize(segments,mains,complete))
        text=result_text(report);report['text']=text;zip_path=''
        try:
            save_json(self.folder/'report.json',report)
            (self.folder/'结果说明.txt').write_text(text,encoding='utf-8-sig')
            with (self.folder/'round_comparison.csv').open('w',encoding='utf-8-sig',newline='') as fp:
                writer=csv.writer(fp);writer.writerow(['轮次','有效','明显改善','明显恶化','可比通道','改善通道','保守下降中位数dB'])
                for r in report['summary']['rounds']:
                    c=r['comparison'];writer.writerow([r['round'],r['valid'],r['improved'],r['worsened'],c['comparable_channels'],c['improved_channels'],c['median_reduction_db']])
            with (self.folder/'channel_summary.csv').open('w',encoding='utf-8-sig',newline='') as fp:
                writer=csv.DictWriter(fp,fieldnames=list(report['summary']['channels'][0]));writer.writeheader();writer.writerows(report['summary']['channels'])
            dest=self.folder.with_suffix('.zip')
            with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as archive:
                for path in self.folder.rglob('*'):
                    if path.is_file():archive.write(path,path.relative_to(self.folder.parent))
            zip_path=str(dest)
        except Exception as exc:
            report['complete']=False;report['status']='FAILED'
            report['error']+='；保存报告或归档失败：'+str(exc)
            report['summary']=summarize(segments,mains,False)
            text=result_text(report);report['text']=text
            try:
                save_json(self.folder/'report.json',report)
                (self.folder/'结果说明.txt').write_text(text,encoding='utf-8-sig')
            except OSError:pass  # The UI still receives the error if storage is unavailable.
        return dict(text=text,folder=str(self.folder),zip=zip_path,complete=report['complete'],
                    off_confirmed=off_confirmed,status=report['status'])
