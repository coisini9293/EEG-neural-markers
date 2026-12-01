"""One firmware, two engineering experiments; preserve original data on every exit."""
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import hashlib,json,queue,threading,time,traceback,zipfile
from EEG_Timing_Test import Receiver,save,run as run_timing
from eeg_http import request,HTTP_EVENTS
from eeg_timing_control import apply_profile,validate,same_config,REVISION,PROFILES
from eeg_rld_control import apply_command,validate_status,DEVICE_ERROR_KEYS
from eeg_timing_analysis import CHANNELS
from eeg_rld_suite_analysis import report as analyze

ROOT=Path(__file__).resolve().parent
PROFILES_TESTED=(0,2)


def archive(folder):
    files=sorted(p for p in folder.rglob('*') if p.is_file() and p!=folder/'manifest.json' and p.suffix!='.zip')
    save(folder/'manifest.json',dict(files=[dict(name=p.relative_to(folder).as_posix(),bytes=p.stat().st_size,
        sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]))
    dest=folder.with_suffix('.zip')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[folder/'manifest.json']:z.write(p,p.relative_to(folder.parent))
    return str(dest)


def check_state(s,base,profile,on,command):
    validate_status(s)
    if not same_config(base,s):raise ValueError('设备重启或固定采集配置变化')
    if (s.get('timing_profile')!=profile or s.get('timing_requested_profile')!=profile
            or s.get('timing_applied_id')!=base.get('timing_applied_id')
            or s.get('timing_requested_id')!=base.get('timing_applied_id')
            or s.get('timing_client_token')!=base.get('timing_client_token')):
        raise ValueError('RLD对照期间采样调度被改变')
    if (s.get('rld_fault') or s.get('rld_drive_enabled') is not on or s.get('rld_requested_on') is not on
            or s.get('rld_head_readback',-1)&15!=(5 if on else 1)):
        raise ValueError('RLD开关状态或寄存器读回不符')
    for key in ('control_applied_id','control_requested_id','control_client_token'):
        if key not in command or s.get(key)!=command[key]:raise ValueError('RLD命令被其他操作或自动关闭取代')
    if any(k not in s or k not in base or s[k]!=base[k] for k in DEVICE_ERROR_KEYS):
        raise ValueError('设备错误计数增加或必要字段缺失')
    return s


def wait_window(rx,stop,host,status_port,target_us,timeout,base,profile,on,command,emit,phase):
    end=time.monotonic()+timeout;last_status=0.;last_display=None
    while True:
        if stop.is_set():raise InterruptedError('用户停止；已收到的原始数据保留')
        f,error=rx.snapshot()
        if error:raise RuntimeError(error)
        now=time.monotonic()
        if now-last_status>=2:
            check_state(request(host,status_port),base,profile,on,command);last_status=time.monotonic()
        if f and f[2]>=command['uptime_us']:
            if ((f[4]>>8)&3)!=profile or bool(f[4]&16)!=on or f[4]&40:
                raise ValueError('逐帧调度/RLD状态不符，或设备故障/转换失败')
            if f[2]>=target_us:return f
            remain=max(0,int((target_us-f[2])/1e6)+1)
            if remain!=last_display:emit(f'{phase}，剩余约 {remain} 秒');last_display=remain
        if now>end:raise TimeoutError('设备有效时间未达到要求，停止并保留记录')
        stop.wait(.05)


def run_rld(subject,host,source,note,hardware_ack,stop,emit,output=None,port=9001,status_port=80,
            *,profiles=PROFILES_TESTED,seconds=20,settle=10,rest=30):
    # Non-default timing parameters exist only for automated simulated-device tests.
    if source not in ('DEVICE_BENCH','HUMAN_VALIDATION'):raise ValueError('请选择真实场景')
    if source=='HUMAN_VALIDATION' and not hardware_ack:raise ValueError('真人RLD对照需确认沿用已经核实的RLD硬件连接条件')
    if not subject or len(subject)>24 or not all(c.isascii() and (c.isalnum() or c in '_-') for c in subject):raise ValueError('编号使用P001等简短字母数字')
    if not profiles or any(type(p) is not int or p not in PROFILES for p in profiles) or len(set(profiles))!=len(profiles):raise ValueError('无效测试模式')
    if not 5<=seconds<=60 or not 0<=settle<=30:raise ValueError('段时长超出测试范围')
    folder=Path(output or ROOT/'双实验结果')/('RLD_'+subject+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True,exist_ok=False)
    outcome=dict(complete=False,restored=False,off_confirmed=False,error='',source=source)
    stages=[];rx=None;initial=None;started=time.monotonic();result=None
    device=SimpleNamespace(host=host,status_port=status_port,recording_status=lambda:dict(active=False))
    scope=dict(isolated=source=='DEVICE_BENCH',human_ack=source=='HUMAN_VALIDATION',hardware_ack=bool(hardware_ack))
    protocol=[dict(profile=p,segment=i+1,rld_on=bool(i%2),settle=settle,seconds=seconds) for p in profiles for i in range(21)]
    save(folder/'protocol.json',dict(schema='RC12_RLD_TWO_PROFILES_V1',subject_id=subject,source=source,note=note,
        operator_hardware_ack=bool(hardware_ack),hardware_conditions_detected_by_software=False,
        channels=CHANNELS,task='广域脑电_RLD重复对照',mains_hz=50,protocol=protocol,between_blocks_rest_s=rest,
        nominal_seconds=len(protocol)*(settle+seconds)+(len(profiles)-1)*rest,
        timing_profile_order=list(profiles),thresholds=dict(change_db=3,off_drift_db=3,required_channels=12,required_rounds=8)))
    try:
        initial=request(host,status_port);save(folder/'initial_status.json',initial)
        if initial.get('fw_revision')!=REVISION:raise ValueError('请先刷入本完整包的RC12固件')
        off=apply_command(device,'off');validate(off)
        rx=Receiver(host,port,folder,emit);rx.thread.start()
        if not rx.ready.wait(6):raise TimeoutError('未收到第一帧；关闭其他采集程序并检查设备热点')
        if rx.snapshot()[1]:raise RuntimeError(rx.snapshot()[1])
        for block,p in enumerate(profiles):
            if stop.is_set():raise InterruptedError('用户停止')
            # Only switch acquisition profile after confirmed OFF.
            off=apply_command(device,'off');validate(off)
            base=apply_profile(host,p,status_port)
            if not same_config(initial,base):raise ValueError('切换调度期间设备配置变化')
            if block and rest:
                emit('组间休息：RLD已关闭，可以轻微调整坐姿；倒计时结束后保持睁眼静坐。')
                wait_window(rx,stop,host,status_port,base['uptime_us']+int(rest*1e6),rest+12,
                    base,p,False,base,emit,'组间休息')
            for i in range(21):
                if stop.is_set():raise InterruptedError('用户停止')
                on=bool(i%2);label=f'RLD第{block+1}/{len(profiles)}组 {PROFILES[p]}，第{i+1}/21段 '+('开启' if on else '关闭')
                # 60-second lease covers 10+20 seconds and control overhead; no renewal while ON.
                cmd=apply_command(device,'on' if on else 'off',seconds=int(min(180,max(60,settle+seconds+25))),**scope)
                check_state(cmd,base,p,on,cmd)
                start_us=cmd['uptime_us']+int(settle*1e6);end_us=start_us+int(seconds*1e6)
                item=dict(profile=p,segment=i+1,rld_on=on,seconds=seconds,settle=settle,
                    start_us=start_us,end_us=end_us,before=cmd)
                stages.append(item);save(folder/'stages.json',stages)
                emit(label+'；保持睁眼、安静、不咬牙、不转头。')
                wait_window(rx,stop,host,status_port,start_us,settle+12,base,p,on,cmd,emit,label+' 稳定等待')
                emit(label+f' 正式记录 {seconds} 秒')
                wait_window(rx,stop,host,status_port,end_us,seconds+12,base,p,on,cmd,emit,label+' 分析窗口')
                item['after']=check_state(request(host,status_port),base,p,on,cmd);save(folder/'stages.json',stages)
        outcome['complete']=True
    except Exception as ex:
        outcome['error']=type(ex).__name__+': '+str(ex);outcome['traceback']=traceback.format_exc();emit('RLD测试未完成：'+str(ex))
    finally:
        # OFF does not depend on the user's stop flag, the data connection, or file analysis.
        if initial and initial.get('fw_revision')==REVISION:
            try:
                final=apply_command(device,'off');validate(final)
                outcome['off_confirmed']=bool(final.get('rld_head_readback',-1)&15==1)
                save(folder/'final_off_status.json',final)
            except Exception as ex:
                outcome['complete']=False;outcome['off_error']=str(ex);emit('未确认RLD关闭，请先断开设备供电：'+str(ex))
        if rx:
            try:rx.close()
            except Exception as ex:outcome['complete']=False;outcome['error']+='；停止写盘失败：'+str(ex)
        if outcome['off_confirmed']:
            try:
                current=validate(request(host,status_port))
                if current.get('boot_id')!=initial.get('boot_id'):raise ValueError('设备已重启，不能标记为恢复原实验状态')
                restored=apply_profile(host,initial['timing_profile'],status_port)
                outcome['restored']=restored['timing_profile']==initial['timing_profile'];save(folder/'final_status.json',restored)
            except Exception as ex:outcome['complete']=False;outcome['restore_error']=str(ex);emit('未恢复起始调度：'+str(ex))
        outcome['elapsed_wall_seconds']=time.monotonic()-started
        outcome['http_events']=[dict(x) for x in HTTP_EVENTS if x['monotonic']>=started]
        save(folder/'outcome.json',outcome)
        emit('采集已结束，正在校验原始帧并计算每轮结果；请等待保存完成。')
        transport=rx.report if rx else dict(error='未开始数据连接')
        try:result=analyze(folder,stages,transport,outcome,50,profiles)
        except Exception:
            outcome['analysis_error']=traceback.format_exc();save(folder/'outcome.json',outcome)
            (folder/'分析异常.txt').write_text(outcome['analysis_error'],encoding='utf-8')
        dest=archive(folder);emit('RLD结果已保存：'+dest)
    return dict(folder=str(folder),zip=dest,outcome=outcome,result=result)


def run_suite(subject,host,source,note,hardware_ack,stop,emit,output=None,only_rld=False):
    if not subject or len(subject)>24 or not all(c.isascii() and (c.isalnum() or c in '_-') for c in subject):raise ValueError('编号使用P001等简短字母数字')
    folder=Path(output or ROOT/'双实验结果')/('SCREENING_'+subject+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True,exist_ok=False);results={};error=''
    try:
        if source=='HUMAN_VALIDATION' and not hardware_ack:raise ValueError('请确认已核实的真人RLD硬件连接条件')
        if not only_rld:
            emit('实验一：采样调度对照，约3分30秒；全程RLD关闭。')
            results['timing']=run_timing(subject,host,source,note,stop,emit,output=folder)
            r=results['timing']
            if not (r.get('result') or {}).get('complete') or not r['outcome'].get('off_confirmed'):
                raise ValueError('采样对照流程或关闭确认未完成，停止串联实验；已经保存第一项结果')
            emit('实验一已完成。未到250Hz不妨碍继续测RLD，两个结论分别报告。')
        if stop.is_set():raise InterruptedError('用户停止')
        emit('实验二：RLD两种调度各10轮，约21分30秒；开关由程序自动控制。')
        results['rld']=run_rld(subject,host,source,note,hardware_ack,stop,emit,output=folder)
    except Exception as ex:error=str(ex);emit('串联实验停止：'+error)
    complete=bool(results.get('rld',{}).get('result') and results['rld']['result']['complete'] and not error)
    summary=dict(schema='RC12_SCREENING_SUITE_V1',complete=complete,only_rld=only_rld,error=error,
        experiments={k:dict(folder=Path(v['folder']).name,zip=Path(v['zip']).name,
            complete=bool(v.get('result') and v['result']['complete'])) for k,v in results.items()},
        engineering_only=True,physiological_validation=False)
    save(folder/'双实验汇总.json',summary)
    lines=['屏蔽室双实验汇总',f'流程完整：{complete}；本次仅RLD：{only_rld}',error,
        '流程完成与信号质量分开判断：完整保存并不代表250Hz、工频抑制或生理脑电全部通过。']
    if 'timing' in results:
        a=results['timing'].get('result') or {}
        for s in a.get('stages',[]):lines.append(f"采样 {s['name']}：{s.get('device_hz')}Hz，速率链路通过={s.get('rate_pass',False)}；问题={s.get('issues',[])}")
    if 'rld' in results:
        a=results['rld'].get('result') or {}
        for b in a.get('blocks',[]):lines.append('RLD '+b['name']+'：'+b['summary']['verdict'])
        lines.append('结束RLD关闭确认：'+str(results['rld']['outcome']['off_confirmed']))
    lines.extend(['','离开前打开两个子目录内report.html和结果说明.txt，确认无中止、无缺帧/CRC、开关读回一致、原始文件非空。',
        '若只是实测未达250Hz，保留结果，不要反复重做来凑250；后续按真实时间轴解决。',
        '若只是工频峰已经很低，报告无法判断RLD收益属于有效结果；无需凭此在屏蔽室反复开关。',
        '若出现中止、连接断开或接线不稳，可先处理明确原因，再单独重跑失败的实验；不要把未完成记录当作通过。',
        '转入正式任务前，仍需按所选固定配置核对睁闭眼等已知生理响应和伪迹。当前程序不会自动宣布可直接做运动意图分类。',
        '请发送最外层SCREENING压缩包，包含两项原始数据、状态、逐轮报告。'])
    (folder/'先看双实验结果.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
    dest=archive(folder);emit('两项实验统一结果：'+dest)
    return dict(folder=str(folder),zip=dest,complete=complete)


def create_app(only_rld=False):
    import tkinter as tk
    from tkinter import ttk,messagebox
    import os
    app=tk.Tk();app.title('脑电 RC12｜采样 + RLD 屏蔽室完整测试');app.geometry('1000x760')
    panel=ttk.Frame(app,padding=16);panel.pack(fill='both',expand=True)
    ttk.Label(panel,text='一次准备，自动完成采样与RLD重复对照',font=('',17,'bold')).pack(anchor='w')
    ttk.Label(panel,text='完整两项约25分钟；RLD单独约21分30秒。沿用本包RC12固件，不需要中途重新烧录。\n保持实际广域接线：Fp1、F3、F7、C3…；不选择“运动意图”。关闭其他采集程序。',wraplength=940).pack(anchor='w',pady=8)
    row=ttk.Frame(panel);row.pack(fill='x')
    sid=tk.StringVar(value='P001');host=tk.StringVar(value='192.168.4.1');scene=tk.StringVar(value='请选择真实场景')
    for label,var,width in [('编号',sid,12),('设备IP',host,18)]:
        ttk.Label(row,text=label).pack(side='left');ttk.Entry(row,textvariable=var,width=width).pack(side='left',padx=5)
    ttk.Combobox(row,textvariable=scene,values=['真人佩戴静坐','离体固定输入'],state='readonly',width=22).pack(side='left',padx=8)
    mode=tk.StringVar(value='仅RLD完整对照' if only_rld else '采样 + RLD两项连做')
    ttk.Combobox(panel,textvariable=mode,values=['采样 + RLD两项连做','仅RLD完整对照'],state='readonly',width=32).pack(anchor='w',pady=8)
    ttk.Label(panel,text='RLD分两组：原128帧调度 / 逐次中断等待，各OFF–ON交替21段（10轮）；每段稳定10秒、分析20秒。\n组间RLD关闭并休息30秒。其余时间睁眼、安静，不咬牙、不转头；不要用手碰电极或线束。',wraplength=940).pack(anchor='w')
    ack=tk.BooleanVar(value=False)
    ttk.Checkbutton(panel,text='真人测试：我确认沿用已核实的RLD硬件连接条件（单路实际驱动、其他输出隔离；软件不能检测接线）。',variable=ack).pack(anchor='w',pady=8)
    note=tk.StringVar();ttk.Label(panel,text='输入/接线/环境备注（建议记录RLD位置及本次是否重新整理导线）').pack(anchor='w')
    ttk.Entry(panel,textvariable=note).pack(fill='x')
    status=tk.StringVar(value='准备好后开始。两项结果分别判断，未达250Hz仍可继续RLD对照。')
    ttk.Label(panel,textvariable=status,wraplength=940,font=('',11)).pack(anchor='w',pady=10)
    log=tk.Text(panel,height=18,wrap='word');log.pack(fill='both',expand=True)
    bar=ttk.Frame(panel);bar.pack(fill='x',pady=10);events=queue.Queue();state=dict(thread=None,stop=None,path=None,closing=False)
    def emit(message):events.put(('text',message))
    def start():
        source={'真人佩戴静坐':'HUMAN_VALIDATION','离体固定输入':'DEVICE_BENCH'}.get(scene.get())
        subject=sid.get().strip()
        if not source:messagebox.showerror('实际场景','请选择真人佩戴或离体输入。');return
        if not subject or len(subject)>24 or not all(c.isascii() and (c.isalnum() or c in '_-') for c in subject):messagebox.showerror('编号','使用P001等字母数字编号。');return
        if source=='HUMAN_VALIDATION' and not ack.get():messagebox.showerror('RLD连接条件','请先确认沿用已经核实的RLD硬件连接条件，再开始真人RLD对照。');return
        args=(subject,host.get().strip(),source,note.get().strip(),ack.get());only=mode.get()=='仅RLD完整对照'
        state['stop']=threading.Event();button.config(state='disabled');status.set('正在检查设备。')
        def work():
            try:events.put(('done',run_suite(*args,state['stop'],emit,only_rld=only)))
            except Exception:events.put(('error',traceback.format_exc()))
        state['thread']=threading.Thread(target=work,daemon=True);state['thread'].start()
    def stop():
        if state['stop']:state['stop'].set();status.set('正在停止、关闭RLD并保存数据，请等待。')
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
                        state['path']=v['folder'];status.set(('流程已完成。' if v['complete'] else '流程未完整完成，请先看汇总中的原因。')+' 已保存总ZIP。')
                    else:log.insert('end',v);status.set('运行或保存失败，请保留窗口信息和已有结果目录。')
                    if state['closing']:app.destroy();return
        except queue.Empty:pass
        app.after(100,pump)
    def open_folder():
        if state['path'] and os.name=='nt':os.startfile(state['path'])
    button=ttk.Button(bar,text='开始所选实验',command=start);button.pack(side='left')
    ttk.Button(bar,text='停止并保存',command=stop).pack(side='left',padx=8)
    ttk.Button(bar,text='打开结果文件夹',command=open_folder).pack(side='left')
    app.protocol('WM_DELETE_WINDOW',close);app.after(100,pump);return app


def main(only_rld=False):create_app(only_rld).mainloop()
if __name__=='__main__':main()
