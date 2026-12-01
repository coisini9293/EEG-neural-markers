"""RC12 guided, RLD-OFF timing experiment. No reconnect or fabricated EEG."""
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import csv,json,threading,queue,time,socket,zipfile,traceback,hashlib
from EEG_Link_Capture import Parser
from eeg_http import request,HTTP_EVENTS
from eeg_timing_control import validate,apply_profile,same_config,PROFILES,REVISION
from eeg_rld_control import apply_command
from eeg_timing_analysis import write_summary,CHANNELS

ROOT=Path(__file__).resolve().parent

def save(path,obj):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)

def plan(seconds=45):
    return [dict(name=name,profile=profile,seconds=seconds,settle=6) for name,profile in [('A1_128',0),('B_64',1),('C_NOTIFY',2),('A2_128',0)]]

class Receiver:
    def __init__(self,host,port,folder,emit,frame_guard=None):
        self.host=host;self.port=port;self.folder=Path(folder);self.emit=emit
        self.frame_guard=frame_guard
        self.stop=threading.Event();self.ready=threading.Event();self.lock=threading.Lock()
        self.latest=None;self.error='';self.report={};self.thread=threading.Thread(target=self.run,daemon=True)
    def snapshot(self):
        with self.lock:return self.latest,self.error
    def run(self):
        parser=Parser();n=gaps=duplicates=backwards=0;prev=None;sock=None;err='';started=time.monotonic();last=started;notice=started
        try:
            sock=socket.create_connection((self.host,self.port),timeout=3);sock.settimeout(.25)
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,1024*1024)
            with (self.folder/'raw_eg23.bin').open('wb') as raw,(self.folder/'wire_received.bin').open('wb') as wire,(self.folder/'frames.csv').open('w',encoding='utf-8-sig',newline='') as fp:
                writer=csv.writer(fp);writer.writerow(['frame_index','seq','device_start_us','device_end_us','host_mono_ns','flags','profile','after_yield'])
                while not self.stop.is_set():
                    try:chunk=sock.recv(65536)
                    except socket.timeout:
                        if time.monotonic()-last>8:raise TimeoutError('超过8秒没有有效帧，停止实验并保留数据')
                        continue
                    if not chunk:raise ConnectionError('设备数据连接已关闭')
                    wire.write(chunk);arrival=time.perf_counter_ns()
                    records=parser.feed(chunk)
                    for blob,f in records:
                        if prev is not None:
                            step=(f[1]-prev[1])&0xffffffff
                            if step==0:duplicates+=1
                            elif step>0x80000000:backwards+=1
                            else:gaps+=step-1
                            if f[2]<=prev[2]:backwards+=1
                        raw.write(blob);writer.writerow([n,f[1],f[2],f[3],arrival,f[4],(f[4]>>8)&3,int(bool(f[4]&1024))]);n+=1
                        prev=f;last=time.monotonic()
                        with self.lock:self.latest=f
                        if self.frame_guard:self.frame_guard(f)
                        self.ready.set()
                    if parser.crc or parser.invalid or parser.resync or gaps or duplicates or backwards:
                        raise ValueError('采集完整性异常：缺帧/CRC/无效帧/重启；已停止对照，原始数据保留')
                    if time.monotonic()-last>8:raise TimeoutError('收到字节但没有有效脑电帧')
                    if time.monotonic()-notice>=1:
                        raw.flush();wire.flush();fp.flush();notice=time.monotonic()
                        self.emit(f'记录 {n} 帧；设备模式 {PROFILES.get((prev[4]>>8)&3,"未知") if prev else "等待"}；缺帧 {gaps}。')
        except Exception as ex:
            err=type(ex).__name__+': '+str(ex)
            with self.lock:self.error=err
            self.ready.set();self.emit('记录停止：'+err)
        finally:
            if sock:sock.close()
            self.report=dict(frames=n,error=err,crc_errors=parser.crc,resync_bytes=parser.resync,invalid_frames=parser.invalid,
                sequence_gaps=gaps,duplicates=duplicates,backwards=backwards,trailing_bytes=len(parser.buf),
                wall_seconds=time.monotonic()-started,automatic_reconnection=False)
            save(self.folder/'transport.json',self.report)
    def close(self):
        self.stop.set();self.thread.join(5)
        if self.thread.is_alive():raise RuntimeError('采集写入线程未停止；请保留目录，不能宣告ZIP完整')

def wait_device(receiver,stop,target_us,timeout,profile=None,emit=None):
    deadline=time.monotonic()+timeout;last_display=None
    while True:
        if stop.is_set():raise InterruptedError('用户停止')
        frame,error=receiver.snapshot()
        if error:raise RuntimeError(error)
        if frame:
            if frame[4]&48:raise ValueError('逐帧RLD开启或故障，停止本次关闭模式对照')
            if frame[2]>=target_us:return frame
            if profile is not None and ((frame[4]>>8)&3)!=profile:
                raise ValueError('阶段内实际调度模式改变')
            remain=max(0,int((target_us-frame[2])/1e6)+1)
            if emit and remain!=last_display:emit(f'本段剩余约 {remain} 秒');last_display=remain
        if time.monotonic()>deadline:raise TimeoutError('设备有效时间未达到本段要求')
        stop.wait(.05)

def run(subject,host,source,note,stop,emit,seconds=45,output=None,port=9001,status_port=80,settle_override=None):
    if source not in ('DEVICE_BENCH','HUMAN_VALIDATION'):raise ValueError('请明确选择实际场景')
    if not subject or len(subject)>24 or not all(c.isascii() and (c.isalnum() or c in '_-') for c in subject):raise ValueError('编号仅使用字母、数字、下划线或短横线，最多24字符')
    folder=Path(output or ROOT/'调度测试结果')/('TIMING_'+subject+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True,exist_ok=False)
    protocol=plan(seconds)
    if settle_override is not None:
        for item in protocol:item['settle']=settle_override
    stages=[];rx=None;initial=None;outcome=dict(complete=False,restored=False,off_confirmed=False,error='',source=source)
    device=SimpleNamespace(host=host,status_port=status_port,recording_status=lambda:dict(active=False))
    begun=time.monotonic()
    save(folder/'protocol.json',dict(schema='RC12_TIMING_V1',subject_id=subject,source=source,note=note,
        channels=CHANNELS,task='广域脑电_采集调度对照',protocol=protocol,
        mode_source='operator declaration, not physical detection',RLD='OFF throughout',
        limitations='只作工程对照；不得把周期折叠指标或频谱峰直接解释为生理脑电'))
    try:
        initial=request(host,status_port)
        if initial.get('fw_revision')!=REVISION:raise ValueError('需先刷入本包RC12固件；RC11没有调度切换接口')
        save(folder/'initial_status.json',initial)
        # Explicit OFF only; this test has no ON route.
        off=apply_command(device,'off');validate(off);outcome['off_confirmed']=True
        rx=Receiver(host,port,folder,emit);rx.thread.start()
        if not rx.ready.wait(6):raise TimeoutError('未收到第一帧；检查热点并关闭其他采集程序')
        if rx.snapshot()[1]:raise RuntimeError(rx.snapshot()[1])
        for index,item in enumerate(protocol):
            if stop.is_set():raise InterruptedError('用户停止')
            emit(f"阶段 {index+1}/4：{item['name']}。保持输入与线束不动，等待稳定 {item['settle']} 秒。")
            changed=apply_profile(host,item['profile'],status_port)
            if not same_config(off,changed):raise ValueError('设备重启或固定采集配置改变')
            wait_device(rx,stop,changed['uptime_us']+item['settle']*1_000_000,item['settle']+10)
            before=validate(request(host,status_port))
            if before.get('timing_applied_id')!=changed.get('timing_applied_id') or not same_config(off,before):raise ValueError('稳定等待期间配置发生改变')
            stage=dict(item,before=before,start_us=before['uptime_us'],end_us=before['uptime_us']+int(item['seconds']*1_000_000))
            stages.append(stage);save(folder/'stages.json',stages)
            emit(f"阶段 {index+1}/4：{item['name']}，正式记录 {item['seconds']} 秒。")
            wait_device(rx,stop,stage['end_us'],item['seconds']+12,item['profile'],emit)
            stage['after']=validate(request(host,status_port));save(folder/'stages.json',stages)
            if not same_config(before,stage['after']) or stage['after'].get('timing_applied_id')!=before.get('timing_applied_id'):
                raise ValueError('阶段内设备重启或调度/固定配置变化')
        outcome['complete']=True
    except Exception as ex:
        outcome['error']=type(ex).__name__+': '+str(ex);outcome['traceback']=traceback.format_exc();emit('实验未完成：'+str(ex))
    finally:
        # Stop network file writes before analysis. Keep restoration independent of stop button.
        if rx:
            try:rx.close()
            except Exception as ex:outcome['complete']=False;outcome['error']+='; '+str(ex)
        if initial and initial.get('fw_revision')==REVISION:
            try:
                final_off=apply_command(device,'off');outcome['off_confirmed']=final_off.get('rld_drive_enabled') is False
                current=validate(request(host,status_port))
                if current.get('boot_id')!=initial.get('boot_id'):raise ValueError('设备已重启，不能把新启动恢复标为原实验成功')
                restored=apply_profile(host,initial['timing_profile'],status_port)
                outcome['restored']=restored.get('timing_profile')==initial['timing_profile'];save(folder/'final_status.json',restored)
            except Exception as ex:
                outcome['off_confirmed']=False;outcome['restore_error']=str(ex);emit('未完成结束状态确认：'+str(ex))
        outcome['http_events']=[dict(x) for x in HTTP_EVENTS if x['monotonic']>=begun]
        save(folder/'outcome.json',outcome)
        transport=rx.report if rx else dict(error='未开始数据连接')
        result=None
        try:result=write_summary(folder,stages,transport,outcome)
        except Exception:
            outcome['analysis_error']=traceback.format_exc();save(folder/'outcome.json',outcome)
            (folder/'分析异常.txt').write_text(outcome['analysis_error'],encoding='utf-8')
        manifest=[dict(name=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(folder.iterdir()) if p.is_file()]
        save(folder/'manifest.json',dict(files=manifest))
        dest=folder.with_suffix('.zip')
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
            for p in folder.iterdir():
                if p.is_file():z.write(p,p.relative_to(folder.parent))
        emit('完整结果已保存：'+str(dest))
    return dict(folder=str(folder),zip=str(dest),outcome=outcome,result=result)

def create_app():
    import tkinter as tk
    from tkinter import ttk,messagebox
    import os
    app=tk.Tk();app.title('脑电 RC12｜下一步：采样调度与周期干扰');app.geometry('940x690')
    panel=ttk.Frame(app,padding=16);panel.pack(fill='both',expand=True)
    ttk.Label(panel,text='一次开始，自动完成四段对照，约 3 分 30 秒',font=('',16,'bold')).pack(anchor='w')
    ttk.Label(panel,text='128帧 → 64帧 → 逐次中断等待 → 128帧复测。全程RLD关闭。\n先刷入本包RC12固件，连接脑电板热点，并关闭主平台及其他采集工具。',wraplength=890).pack(anchor='w',pady=8)
    row=ttk.Frame(panel);row.pack(fill='x',pady=5)
    subject=tk.StringVar(value='P001');host=tk.StringVar(value='192.168.4.1');scene=tk.StringVar(value='请选择实际场景')
    ttk.Label(row,text='编号').pack(side='left');ttk.Entry(row,textvariable=subject,width=12).pack(side='left',padx=4)
    ttk.Label(row,text='设备IP').pack(side='left');ttk.Entry(row,textvariable=host,width=18).pack(side='left',padx=4)
    ttk.Combobox(row,textvariable=scene,values=['离体固定输入（推荐）','真人佩戴静坐'],state='readonly',width=24).pack(side='left',padx=8)
    ttk.Label(panel,text='离体：用已有、已核验的固定输入或等效负载，不使用悬空导线作干扰基准。\n真人：保持睁眼、安静、不转头、不咬牙；沿用已经核实的人体采集连接条件。\n这次只比较调度，不需要重新选择运动意图任务；结果固定记录广域接线。',wraplength=890).pack(anchor='w',pady=6)
    note=tk.StringVar();ttk.Label(panel,text='本次输入/接线备注（用于比较，建议填写）').pack(anchor='w');ttk.Entry(panel,textvariable=note).pack(fill='x')
    status=tk.StringVar(value='准备完成后开始。程序不会自动判定已测到Alpha或运动意图。')
    ttk.Label(panel,textvariable=status,font=('',12),wraplength=890).pack(anchor='w',pady=10)
    log=tk.Text(panel,height=18,wrap='word');log.pack(fill='both',expand=True)
    bar=ttk.Frame(panel);bar.pack(fill='x',pady=10);events=queue.Queue();state=dict(thread=None,stop=None,path=None,closing=False)
    def emit(text):events.put(('text',text))
    def start():
        source={'离体固定输入（推荐）':'DEVICE_BENCH','真人佩戴静坐':'HUMAN_VALIDATION'}.get(scene.get())
        if not source:messagebox.showerror('选择实际场景','请选择离体固定输入或真人佩戴，不能根据设备状态自动推断。');return
        sid=subject.get().strip()
        if not sid or len(sid)>24 or not all(c.isascii() and (c.isalnum() or c in '_-') for c in sid):messagebox.showerror('编号','填写P001等简短字母数字编号。');return
        args=(sid,host.get().strip(),source,note.get().strip());state['stop']=threading.Event();button.config(state='disabled');status.set('正在检查设备，随后自动开始。')
        def work():
            try:events.put(('done',run(*args,state['stop'],emit)))
            except Exception:events.put(('error',traceback.format_exc()))
        state['thread']=threading.Thread(target=work,daemon=True);state['thread'].start()
    def stop():
        if state['stop']:state['stop'].set();status.set('正在停止、恢复起始模式并保存，请等待。')
    def close():
        if state['thread'] and state['thread'].is_alive():state['closing']=True;stop()
        else:app.destroy()
    def pump():
        try:
            while True:
                kind,v=events.get_nowait()
                if kind=='text':log.insert('end',v+'\n');log.see('end');status.set(v)
                else:
                    button.config(state='normal')
                    if kind=='done':
                        state['path']=v['folder'];good=bool(v['result'] and v['result']['complete'])
                        status.set(('四段已完成。' if good else '实验未完整完成，请查看报告原因。')+' 已保存ZIP；请发送整个ZIP供复核。')
                    else:log.insert('end',v);status.set('保存出现错误，请保留窗口中的信息。')
                    if state['closing']:app.destroy();return
        except queue.Empty:pass
        app.after(100,pump)
    button=ttk.Button(bar,text='开始四段自动对照',command=start);button.pack(side='left')
    ttk.Button(bar,text='停止并保存',command=stop).pack(side='left',padx=8)
    def open_folder():
        if state['path'] and os.name=='nt':os.startfile(state['path'])
    ttk.Button(bar,text='打开结果文件夹',command=open_folder).pack(side='left')
    app.protocol('WM_DELETE_WINDOW',close);app.after(100,pump)
    return app

def main():create_app().mainloop()
if __name__=='__main__':main()
