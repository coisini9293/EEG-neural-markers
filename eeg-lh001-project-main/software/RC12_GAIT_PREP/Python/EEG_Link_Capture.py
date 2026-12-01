"""RC4/RC6/RC7/RC8 EG23 engineering fault capture. Standard library only.
No firmware writes, no simulation, no automatic TCP reconnection.
"""
import argparse,csv,datetime,http.client,json,queue,socket,statistics,struct,threading,time,zipfile,zlib
from pathlib import Path
from eeg_rate_acceptance import evaluate, text_result

FRAME=struct.Struct('<4sIQQIHH8I16iI')

def read_status(host,port=80):
    from eeg_http import request
    return request(host,port)

class Parser:
    def __init__(self):self.buf=bytearray();self.crc=0;self.resync=0;self.invalid=0
    def feed(self,data):
        self.buf.extend(data);out=[]
        while len(self.buf)>=4:
            i=self.buf.find(b'EG23')
            if i<0:
                n=max(0,len(self.buf)-3);self.resync+=n;del self.buf[:n];break
            if i:self.resync+=i;del self.buf[:i]
            if len(self.buf)<132:break
            raw=bytes(self.buf[:132])
            if zlib.crc32(raw[:128])&0xffffffff!=struct.unpack_from('<I',raw,128)[0]:
                self.crc+=1;self.resync+=1;del self.buf[0];continue
            del self.buf[:132];f=FRAME.unpack(raw)
            if f[3]<f[2] or any(v<-(1<<23) or v>=(1<<23) for v in f[15:31]):
                self.invalid+=1;continue
            out.append((raw,f))
        return out

def percentile(values,q):
    a=sorted(values);return a[int((len(a)-1)*q)] if a else None

def interpret(statuses):
    good=[x for x in statuses if 'status'in x];messages=[]
    keys=('scan_attempts','complete_frames','scan_timeouts','edge_errors','ring_overflow','tcp_errors','net_frames_sent','send_retry_count','send_recovered_batches','send_timeout_count','send_fatal_count','ap_station_leave_count')
    intervals=[]
    for a,b in zip(good,good[1:]):
        sa,sb=a['status'],b['status'];delta={k:sb[k]-sa[k]for k in keys if isinstance(sa.get(k),(int,float))and isinstance(sb.get(k),(int,float))}
        dt=b['elapsed_s']-a['elapsed_s'];da=sa.get('uptime_us');db=sb.get('uptime_us')
        reboot=any(v<0 for v in delta.values()) or (isinstance(da,(int,float))and isinstance(db,(int,float))and (db<da or ((db-da)/1e6 < dt-5)))
        if sa.get('boot_id') is not None and sb.get('boot_id') is not None and sa['boot_id']!=sb['boot_id']:reboot=True
        intentional_close=b.get('label')=='AFTER_CLOSE'
        if reboot and sb.get('reset_reason'):messages.append('新启动报告的复位原因：'+str(sb['reset_reason']))
        if not reboot and not intentional_close and delta.get('ap_station_leave_count',0)>0:messages.append('AP记录电脑离开事件增加：存在无线关联断开证据，需核对是否人工断开。')
        if not reboot and not intentional_close and delta.get('send_recovered_batches',0)>0:messages.append('有发送阻塞被重试机制恢复，结合缺帧和缓冲溢出确认是否完整。')
        if not reboot and not intentional_close and delta.get('tcp_errors',0)>0 and 'last_tcp_close_reason' in sb:messages.append('固件TCP关闭分类='+str(sb['last_tcp_close_reason'])+'；errno='+str(sb.get('last_send_errno')))
        if reboot:messages.append('设备运行时间或累计计数不连续：疑似重启，需复位原因区分供电、看门狗或软件复位。')
        elif delta.get('edge_errors',0)>0 or delta.get('scan_timeouts',0)>0:
            messages.append('DRDY边沿异常或转换超时增加：优先查AFE/START/DRDY及相关供电、地线；不是仅凭Wi-Fi信号判断。')
        if not reboot and not intentional_close and delta.get('tcp_errors',0)>0:messages.append('设备TCP发送错误增加：检查发送关闭策略、主机停收或无线重传；此计数本身不等于AP断开。')
        if not reboot and delta.get('ring_overflow',0)>0:messages.append('设备环形缓存溢出：生产快于发送/接收，存在链路或主机处理积压。')
        if not reboot and dt>=2 and delta.get('complete_frames',-1)==0 and delta.get('scan_attempts',0)>0:
            messages.append('HTTP仍响应且扫描尝试增加，但完整帧不增加：设备扫描未成功，应优先查采集侧。')
        if not reboot and dt>=2 and delta.get('complete_frames',0)>0 and delta.get('net_frames_sent',-1)==0:
            messages.append('HTTP仍响应且设备继续完成扫描，但发送计数不增加：检查TCP连接/发送状态；也可能是TCP已被关闭后的结果。')
        intervals.append(dict(from_s=a['elapsed_s'],to_s=b['elapsed_s'],delta=delta,suspected_restart=bool(reboot)))
    if not good:messages.append('未取得设备HTTP状态，不能区分无线不可达、设备掉电/重启与HTTP任务异常。')
    if any('error'in x for x in statuses):messages.append('部分HTTP状态请求失败：结合同一时刻数据流与Wi-Fi现象判断，不能单凭HTTP失败认定AP断联。')
    if not messages:messages.append('状态计数没有给出明确故障归因；结合事件、原始数据及平台中断ZIP复核。')
    return list(dict.fromkeys(messages)),intervals

def capture(host='192.168.4.1',seconds=180,output=None,stop=None,markers=None,progress=print,port=9001,status_port=80,on_ready=None,acceptance_scope="single_configuration"):
    stop=stop or threading.Event();markers=markers or queue.Queue()
    folder=Path(output or Path(__file__).resolve().parent/'断流测试结果')/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();events=[];statuses=[];jobs=queue.Queue();status_done=threading.Event()
    def event(code,**fields):
        e=dict(elapsed_s=round(time.monotonic()-start,6),code=code,**fields);events.append(e)
        with (folder/'events.jsonl').open('a',encoding='utf-8')as fp:fp.write(json.dumps(e,ensure_ascii=False)+'\n')
    def snapshot(label):
        e=dict(elapsed_s=round(time.monotonic()-start,6),label=label)
        try:e['status']=read_status(host,status_port)
        except Exception as ex:e['error']=str(ex)
        e['request_duration_s']=time.monotonic()-start-e['elapsed_s'];statuses.append(e)
        with (folder/'status_snapshots.jsonl').open('a',encoding='utf-8')as fp:fp.write(json.dumps(e,ensure_ascii=False)+'\n')
    def status_worker():
        while not status_done.is_set():
            try:label=jobs.get(timeout=.1)
            except queue.Empty:continue
            snapshot(label)
    snapshot('BEFORE');worker=threading.Thread(target=status_worker,daemon=True);worker.start()
    parser=Parser();sock=None;socket_open=False;last_valid=time.monotonic();last_byte=last_valid
    stall_warned=False;first_fault=None;next_probe=0;last_notice=0;gaps=duplicates=backwards=0;n=0;segments=[];scans=[];intervals=[];near=[0]*16;exact=[0]*16
    seg=None;prev=None;error='';finish_reason='DURATION';rld_counts=dict(on=0,off=0,fault=0)
    def fault(code,detail=''):
        nonlocal first_fault,next_probe
        event(code,detail=detail)
        if first_fault is None:
            first_fault=time.monotonic();next_probe=first_fault
            progress('已捕获异常，保持设备原状；继续取证20秒后自动保存。')
    try:
        sock=socket.create_connection((host,port),timeout=3);sock.settimeout(.25);socket_open=True
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,1024*1024);last_valid=last_byte=time.monotonic();event('TCP_CONNECTED')
        with (folder/'wire_received.bin').open('wb')as wire,(folder/'raw_eg23.bin').open('wb')as raw,(folder/'frames.csv').open('w',newline='',encoding='utf-8-sig')as fp:
            w=csv.writer(fp);w.writerow(['index','segment','host_elapsed_s','seq','device_start_us','device_end_us','flags','near_rail_channels'])
            if on_ready:on_ready()
            while not stop.is_set():
                now=time.monotonic()
                if first_fault is not None and now-first_fault>=20:finish_reason='FAULT_CAPTURE_COMPLETE';break
                if first_fault is None and now-start>=seconds:break
                try:
                    while True:event('OPERATOR_MARK',label=markers.get_nowait())
                except queue.Empty:pass
                if first_fault is not None and now>=next_probe:
                    if jobs.empty():jobs.put('AFTER_FAULT')
                    next_probe=now+3
                chunk=b''
                if socket_open:
                    try:
                        chunk=sock.recv(65536)
                        if not chunk:socket_open=False;fault('TCP_EOF')
                    except socket.timeout:pass
                    except OSError as ex:socket_open=False;fault('TCP_SOCKET_ERROR',str(ex))
                else:stop.wait(.05)
                if chunk:
                    last_byte=time.monotonic();wire.write(chunk)
                    crc_before=parser.crc;invalid_before=parser.invalid
                    for record,f in parser.feed(chunk):
                        reset=False
                        if prev:
                            delta=(f[1]-prev[1])&0xffffffff
                            if delta==0:duplicates+=1;fault('DUPLICATE_SEQUENCE');reset=True
                            elif delta>0x80000000:backwards+=1;fault('SEQUENCE_BACKWARDS');reset=True
                            else:gaps+=delta-1
                            if f[2]<=prev[2]:backwards+=1;fault('DEVICE_CLOCK_BACKWARDS');reset=True
                            elif not reset:intervals.append(f[2]-prev[2])
                        if seg is None or reset:
                            seg=dict(first_us=f[2],last_us=f[2],frames=0);segments.append(seg)
                        seg['last_us']=f[2];seg['frames']+=1;prev=f;scans.append(f[3]-f[2]);n+=1
                        rld_counts['on' if f[4]&16 else 'off']+=1;rld_counts['fault']+=bool(f[4]&32)
                        count=0
                        for k,v in enumerate(f[15:31]):
                            near[k]+=abs(v)>=.95*8388607;exact[k]+=v in (-8388608,8388607);count+=abs(v)>=.95*8388607
                        raw.write(record);last_valid=time.monotonic()
                        if stall_warned:event('STREAM_RECOVERED');stall_warned=False
                        w.writerow([n-1,len(segments)-1,last_valid-start,f[1],f[2],f[3],f[4],count])
                    if parser.crc>crc_before:event('CRC_ERROR',total=parser.crc)
                    if parser.invalid>invalid_before:fault('INVALID_FRAME_FIELDS')
                now=time.monotonic()
                if now-last_valid>=3 and not stall_warned:
                    event('STREAM_DELAY_3S');stall_warned=True
                if now-last_valid>=10 and first_fault is None:
                    fault('NO_VALID_FRAME_10S','NO_BYTES' if now-last_byte>=10 else 'BYTES_BUT_NO_VALID_FRAMES')
                if now-last_notice>=1:
                    hz=(seg['frames']-1)*1e6/(seg['last_us']-seg['first_us'])if seg and seg['last_us']>seg['first_us']else 0
                    progress(f'{now-start:.0f}秒，{n}帧，有效帧{hz:.2f}Hz，最近有效帧距今{now-last_valid:.1f}秒，缺帧{gaps}，CRC错误{parser.crc}')
                    raw.flush();wire.flush();fp.flush();last_notice=now
        if stop.is_set():finish_reason='USER_STOP'
    except Exception as ex:
        error=str(ex);event('CAPTURE_ERROR',detail=error);progress('记录异常：'+error)
    finally:
        status_done.set();worker.join(7)
        if sock and socket_open:snapshot('END_BEFORE_CLOSE')
        if sock:sock.close()
        snapshot('AFTER_CLOSE')
    for s in segments:s['device_hz']=(s['frames']-1)*1e6/(s['last_us']-s['first_us'])if s['last_us']>s['first_us']else None
    messages,deltas=interpret(statuses)
    report=dict(source='ENGINEERING_FAULT_CAPTURE_NOT_FORMAL_EXPERIMENT',host=host,seconds=time.monotonic()-start,frames=n,finish_reason=finish_reason,error=error,
        segments=segments,scan_mean_us=statistics.mean(scans)if scans else None,scan_p99_us=percentile(scans,.99),interval_max_us=max(intervals,default=0),
        near_rail_counts=near,exact_rail_counts=exact,sequence_gaps=gaps,duplicates=duplicates,backwards=backwards,crc_errors=parser.crc,resync_bytes=parser.resync,
        invalid_frames=parser.invalid,trailing_bytes=len(parser.buf),interpretation=messages,status_intervals=deltas,
        notice='不自动重连，不拼接重启前后时间轴；满量程本身不触发断流。故障后HTTP取证可能轻微影响后续网络负载，首个故障发生前不轮询HTTP。')
    acceptance=evaluate(report,statuses,intervals,rld_counts,seconds)
    acceptance['applicable']=acceptance_scope=='single_configuration'
    acceptance_text=text_result(acceptance) if acceptance['applicable'] else '本文件为联合测试连续底层记录。主动RLD切换和结束不作单状态验收；请看上级联合结果。'
    report['rate_acceptance']=acceptance
    (folder/'rate_acceptance.json').write_text(json.dumps(acceptance,ensure_ascii=False,indent=2),encoding='utf-8')
    progress(acceptance_text)
    (folder/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['断流与采样率取证结果',f'完整帧数：{n}',f'结束类型：{finish_reason}',f'错误：{error}',f'扫描均值：{report["scan_mean_us"]}微秒；250Hz预算4000微秒',
           f'CRC错误{parser.crc}，缺帧{gaps}，重复{duplicates}，倒序{backwards}',*[f'连续段{i+1}按设备时标的收到帧率：{s["device_hz"]}Hz'for i,s in enumerate(segments)],'',*messages,
           '',report['notice'],'存在缺帧时，上述收到帧率不等于设备成功转换率。', '本工具延长取证观察，不表示允许把断流缺口当成有效正式数据；不修改平台本身的停流规则。']
    (folder/'结果说明.txt').write_text(acceptance_text+'\n\n'+'\n'.join(lines),encoding='utf-8-sig')
    dest=folder.with_suffix('.zip')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED)as z:
        for f in folder.iterdir():z.write(f,folder.name+'/'+f.name)
    progress('已保存ZIP：'+str(dest));return report,dest

def gui():
    import tkinter as tk
    from tkinter import ttk,messagebox
    app=tk.Tk();app.title('RC9 真实采样率与断流验收');app.geometry('880x600')
    ttk.Label(app,text='先关闭脑电主平台，只运行此工具。默认180秒；按设备时间戳验收250Hz。故障后保留20秒诊断。\n不显示波形，可用于区分主平台处理与设备停流。结果只用于工程诊断。',wraplength=840).pack(pady=12)
    line=ttk.Frame(app);line.pack();host=tk.StringVar(value='192.168.4.1');sec=tk.StringVar(value='180')
    for title,var in [('设备IP',host),('最长秒数',sec)]:ttk.Label(line,text=title).pack(side='left');ttk.Entry(line,textvariable=var,width=18).pack(side='left')
    q=queue.Queue();marks=queue.Queue();stop=threading.Event();running=[False]
    bar=ttk.Frame(app);bar.pack(pady=12)
    for title in ('安静开始','说话开始','轻咬牙开始','放松开始','线束动作','我看到断流'):
        ttk.Button(bar,text=title,command=lambda t=title:marks.put(t)if running[0]else None).pack(side='left',padx=2)
    box=tk.Text(app,wrap='word');box.pack(fill='both',expand=True,padx=12,pady=8)
    def start_run():
        if running[0]:return
        try:duration=int(sec.get());assert 10<=duration<=1800
        except Exception:messagebox.showerror('时长','请输入10至1800秒，建议先180秒。');return
        h=host.get().strip();stop.clear();running[0]=True;start_button.config(state='disabled')
        while not marks.empty():marks.get_nowait()
        def work():
            try:capture(h,duration,stop=stop,markers=marks,progress=q.put)
            except Exception as ex:q.put('未能完成保存：'+str(ex))
            finally:q.put(None)
        threading.Thread(target=work,daemon=True).start()
    start_button=ttk.Button(app,text='开始记录',command=start_run);start_button.pack(side='left',padx=15,pady=10)
    ttk.Button(app,text='结束并保存ZIP',command=stop.set).pack(side='left',padx=15)
    def pump():
        try:
            while True:
                text=q.get_nowait()
                if text is None:running[0]=False;start_button.config(state='normal')
                else:box.insert('end',text+'\n');box.see('end')
        except queue.Empty:pass
        app.after(100,pump)
    def close():
        if running[0]:stop.set();messagebox.showinfo('正在保存','等显示ZIP保存路径后再关闭。')
        else:app.destroy()
    app.protocol('WM_DELETE_WINDOW',close);pump();app.mainloop()

if __name__=='__main__':
    import sys
    if len(sys.argv)==1:gui()
    else:
        ap=argparse.ArgumentParser();ap.add_argument('--host',default='192.168.4.1');ap.add_argument('--seconds',type=int,default=180);ap.add_argument('--output')
        a=ap.parse_args();capture(a.host,a.seconds,a.output)
