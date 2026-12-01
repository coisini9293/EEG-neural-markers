"""RC11 continuous real-device joint verification. No simulation or auto reconnect."""
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime
import json,threading,time,queue,zipfile,traceback,statistics
from EEG_Link_Capture import capture,FRAME,read_status
from eeg_rld_control import apply_command,CONFIG_KEYS
from eeg_http import HTTP_EVENTS
from eeg_rld_analysis import spectral_metrics,compare_stages
from eeg_rate_acceptance import evaluate,text_result

ROOT=Path(__file__).resolve().parent
REVISION='20261107_RC11_RECOVERY_V1'

def save(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def plan(rld=True):
    stages=[dict(name=f'S{i+1}_{"ON" if i%2 and rld else "OFF"}',on=bool(i%2 and rld),settle=10,seconds=60,kind='REST',instruction='睁眼静坐，注视固定位置，不说话，不移动电极。') for i in range(7)]
    for state in (False,True):
        stages += [dict(name=('ON_' if state and rld else 'OFF_')+str(int(state)+1)+'_'+name,on=bool(state and rld),settle=0,seconds=20,kind='CHALLENGE',instruction=instruction) for name,instruction in [
        ('说话','自然说一句短句，随后保持安静；不移动或拔插电极。'),
        ('轻咬牙','舒适范围内轻咬牙约2秒，松开约8秒，重复一次；不适立即停止。'),
        ('运动想象','保持身体不动，想象脚踝背屈；本段仅用于链路复现，不作为正式运动意图任务。')]]
    stages.append(dict(name='结束恢复_OFF',on=False,settle=0,seconds=30,kind='RECOVERY',instruction='恢复安静，等待自动关闭确认及保存。'))
    return stages

def analyze_stage(path,item,rows):
    stage_rows=[f for f in rows if item['start_us']<=f[2]<item['end_us']]
    before,after=item['before'],item['after'];issues=[]
    if not stage_rows:return dict(name=item['name'],issues=['本段无完整帧'],rate_pass=False,kind=item['kind'])
    times=[f[2] for f in stage_rows];intervals=[b-a for a,b in zip(times,times[1:])]
    hz=(len(times)-1)*1e6/(times[-1]-times[0]) if times[-1]>times[0] else None
    gaps=sum(max(0,((b[1]-a[1])&0xffffffff)-1) for a,b in zip(stage_rows,stage_rows[1:]) if ((b[1]-a[1])&0xffffffff)<0x80000000)
    backwards=sum(b[2]<=a[2] or ((b[1]-a[1])&0xffffffff)>0x80000000 for a,b in zip(stage_rows,stage_rows[1:]))
    duplicates=sum(b[1]==a[1] for a,b in zip(stage_rows,stage_rows[1:]))
    near=[sum(abs(f[15+c])>=.95*8388607 for f in stage_rows) for c in range(16)]
    states=dict(on=sum(bool(f[4]&16) for f in stage_rows),off=sum(not f[4]&16 for f in stage_rows),fault=sum(bool(f[4]&32) for f in stage_rows))
    report=dict(finish_reason='DURATION',frames=len(stage_rows),near_rail_counts=near,sequence_gaps=gaps,backwards=backwards,duplicates=duplicates,
                segments=[dict(first_us=times[0],last_us=times[-1],device_hz=hz)])
    rate=evaluate(report,[dict(status=before),dict(status=after)],intervals,states,item['seconds'])
    if times[0]-item['start_us']>500000 or item['end_us']-times[-1]>500000:issues.append('段首或段尾有效数据覆盖不足')
    if gaps or backwards or duplicates:issues.append('本段有序号缺口、重复或时标倒退')
    if states['fault'] or (states['on'] if not item['on'] else states['off']):issues.append('帧中RLD状态与本段计划不一致')
    if any(before.get(k)!=after.get(k) for k in CONFIG_KEYS):issues.append('设备启动编号或采集配置变化')
    if any(v!=0 for v in rate['error_counter_deltas'].values()):issues.append('设备错误计数增加')
    if len(rate['error_counter_deltas'])<6:issues.append('设备必要错误计数缺失')
    result=dict(name=item['name'],kind=item['kind'],rld_on=item['on'],frames=len(stage_rows),issues=issues,rate_pass=rate['pass_rate_and_transport'] and not issues,rate=rate)
    # Do not analyze motion/EMG as RLD benefit. No cross-gap spectral analysis.
    if item['kind']=='REST' and not issues:
        try:result['analysis']=spectral_metrics(stage_rows,before['afe_pga_gain'])
        except Exception as ex:issues.append('频谱不可用：'+str(ex))
    save(path/(item['name']+'.json'),result)
    return result

def summarize(folder,stages,capture_report,complete,off_confirmed,source,rld_enabled):
    raw_files=list((folder/'capture').glob('*/raw_eg23.bin'));rows=[]
    if raw_files:
        with raw_files[0].open('rb') as fp:
            while True:
                b=fp.read(FRAME.size)
                if not b:break
                if len(b)!=FRAME.size:break
                rows.append(FRAME.unpack(b))
    reports=[];comparisons=[];summary_dir=folder/'分段结果';summary_dir.mkdir(exist_ok=True)
    transport_bad=any(capture_report.get(k,0) for k in ('crc_errors','resync_bytes','invalid_frames','sequence_gaps','duplicates','backwards')) or bool(capture_report.get('error'))
    for item in stages:
        if 'after' in item:reports.append(analyze_stage(summary_dir,item,rows))
    for index in (0,2,4):
        triplet=reports[index:index+3]
        if not rld_enabled or len(triplet)!=3 or not all('analysis' in x for x in triplet):continue
        d={name:dict(analysis=x['analysis'],issues=x['issues']+(['整次传输存在异常，效果暂不归因'] if transport_bad else [])) for name,x in zip(('OFF1','ON','OFF2'),triplet)}
        c=compare_stages(d);c['verdict']=c['verdict'].replace('本次离体条件下','本次'+('真人佩戴' if source=='HUMAN_VALIDATION' else '离体')+'条件下')
        c['round']=index//2+1;comparisons.append(c)
    passed=complete and off_confirmed and not transport_bad and len(reports)==len(plan(rld_enabled)) and all(x['rate_pass'] for x in reports)
    rest=[x for x in reports if x['kind']=='REST'];good_rld=sum(x.get('comparable_channels',0)>=12 and x.get('improved_channels',0)>=12 for x in comparisons)
    lines=['RC11 联合验证结果',f'场景：{source}；计划完整完成：{complete}；结束RLD关闭读回确认：{off_confirmed}',
           '采样率与传输：'+('通过本次工程标准' if passed else '未通过或证据不足'),
           '完整实验原始数据始终保留；本报告不代表专注模型、信号保真或人体电气安全验收。','']
    for x in reports:
        rate=x.get('rate',{});lines.append(f"{x['name']}：收到 {rate.get('received_device_hz')} Hz，设备扫描 {rate.get('produced_device_hz')} Hz；速率验收{'通过' if x['rate_pass'] else '未通过'}。")
        lines.extend(x['issues'])
        lines.extend(rate.get('reasons',[]))
    lines += ['',f'RLD可计算对照{len(comparisons)}/3轮，其中{good_rld}轮达到至少12通道改善3dB的探索性标准。' if rld_enabled else '本次为RLD关闭模式，不能评价RLD开关效果。']
    for c in comparisons:lines.append(f"第{c['round']}轮：{c['verdict']} 中位保守下降 {c.get('median_reduction_db')} dB。")
    if rld_enabled:lines.append('三轮共享相邻OFF基线，不是独立受试者。单次结果仅说明本次条件，不能证明历史问题已经彻底解决。')
    if rest:lines.append('静息段近满量程最大比例：'+str(max(max(x.get('rate',{}).get('near_rail_fraction',[0])) for x in rest)))
    lines += ['说话和咬牙段的幅度升高可能是肌电；只据此不能认定断联。满量程与传输故障分开统计。',
              '原始传输总计：'+str({k:capture_report.get(k) for k in ('frames','sequence_gaps','duplicates','backwards','crc_errors','finish_reason','error')}),
              '分段采样率均以设备时标计算；频谱只在完整静息段按实测速率处理，不修改原始采样率标签。']
    output=dict(schema='RC11_JOINT_V1',source=source,complete=complete,off_confirmed=off_confirmed,rate_transport_pass=passed,
                rld_enabled=rld_enabled,stages=reports,comparisons=comparisons,transport=capture_report)
    save(folder/'联合结果.json',output);(folder/'结果说明.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
    return output

def run(subject,host,source,rld_enabled,hardware_ack,stop,emit):
    if source not in ('HUMAN_VALIDATION','DEVICE_BENCH'):raise ValueError('未知场景')
    if source=='HUMAN_VALIDATION' and rld_enabled and not hardware_ack:raise ValueError('真人RLD开启需核实输出连接、人体输入限流与独立电池供电；未核实可取消RLD开关，只测速率/链路。')
    http_started=time.monotonic()
    initial=read_status(host)
    if initial.get('fw_revision') not in (REVISION,'20261108_RC12_TIMING_DIAG_V1'):raise ValueError('请先刷入本包RC11固件；旧版不能标记真人联合验证。')
    if initial.get('rld_fault'):raise ValueError('RLD故障锁定，请先检查设备。')
    folder=ROOT/'联合测试结果'/('JOINT_'+subject+'_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    folder.mkdir(parents=True,exist_ok=False)
    protocol=plan(rld_enabled);stages=[];outcome=dict(complete=False,off_confirmed=False,error='')
    save(folder/'计划.json',dict(subject_id=subject,source=source,operator_hardware_ack=hardware_ack,
        hardware_safety_verified_by_software=False,rld_enabled=rld_enabled,plan=protocol,initial_status=initial,
        note='人体/离体标签由操作者明确选择；不是软件检测。初始RLD日志历史误选与采样率实验版本分别评价。'))
    device=SimpleNamespace(host=host,status_port=80,recording_status=lambda:dict(active=False))
    def command(on):return apply_command(device,'on' if on else 'off',seconds=100,isolated=source=='DEVICE_BENCH',human_ack=source=='HUMAN_VALIDATION',hardware_ack=hardware_ack)
    def controller():
        try:
            for item in protocol:
                if stop.is_set():raise InterruptedError('用户停止或采集链路已结束')
                before=command(item['on']);x=dict(item,before=before)
                x['start_us']=before['uptime_us']+item['settle']*1000000;x['end_us']=x['start_us']+item['seconds']*1000000
                stages.append(x);save(folder/'阶段进度.json',stages)
                emit(f"阶段 {len(stages)}/{len(protocol)}：{item['name']}，RLD{'开' if item['on'] else '关'}。{item['instruction']}")
                deadline=time.monotonic()+item['settle']+item['seconds']+.2
                while time.monotonic()<deadline:
                    if stop.wait(.1):raise InterruptedError('用户停止或采集链路已结束')
                x['after']=read_status(host);save(folder/'阶段进度.json',stages)
                if x['after']['boot_id']!=initial['boot_id']:raise RuntimeError('设备重启，不能继续拼接实验')
                if x['after'].get('rld_fault'):raise RuntimeError('设备RLD故障')
                if x['after'].get('rld_drive_enabled') is not item['on']:raise RuntimeError('RLD提前变更或自动关闭，本次未完成')
            outcome['complete']=True
        except Exception as ex:
            outcome['error']=type(ex).__name__+': '+str(ex);outcome['traceback']=traceback.format_exc();emit('实验中止：'+str(ex))
        finally:
            try:
                s=command(False);outcome['off_confirmed']=s.get('rld_drive_enabled') is False;save(folder/'结束状态.json',s)
            except Exception as ex:outcome['off_error']=str(ex);emit('未确认RLD关闭，请断开人体电极并断电。')
            stop.set()
    thread=threading.Thread(target=controller,daemon=True);capture_report={}
    try:
        capture_report,_=capture(host,seconds=720,output=folder/'capture',stop=stop,progress=lambda s:emit(s),on_ready=thread.start,acceptance_scope="joint_protocol")
    except Exception as ex:
        outcome['error']=str(ex);emit('采集异常：'+str(ex))
    finally:
        stop.set()
        if thread.ident:thread.join(12)
        if thread.is_alive():outcome['complete']=False;outcome['off_confirmed']=False;outcome['error']='控制线程未结束；请断开人体电极并断电。'
        if not thread.ident:
            try:outcome['off_confirmed']=command(False)['rld_drive_enabled'] is False
            except Exception as ex:outcome['off_error']=str(ex)
        outcome['http_events']=[dict(x) for x in HTTP_EVENTS if x['monotonic']>=http_started]
        save(folder/'执行状态.json',outcome)
        try:
            result=summarize(folder,stages,capture_report,outcome['complete'],outcome['off_confirmed'],source,rld_enabled)
        except Exception:
            result=None;(folder/'分析异常.txt').write_text(traceback.format_exc(),encoding='utf-8')
        dest=folder.with_suffix('.zip')
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
            for p in folder.rglob('*'):
                if p.is_file() and p.suffix!='.zip':z.write(p,p.relative_to(folder.parent))
        emit('已保存：'+str(dest));return dict(zip=str(dest),outcome=outcome,result=result)

def main():
    import tkinter as tk
    from tkinter import ttk,messagebox
    import os
    app=tk.Tk();app.title('脑电 RC11 一次联合验证');app.geometry('920x650')
    panel=ttk.Frame(app,padding=12);panel.pack(fill='both',expand=True)
    ttk.Label(panel,text='约11分钟：7段静息RLD对照，再分别在关/开状态做说话、轻咬牙、运动想象，最后关闭恢复。\n先关闭主平台和其他采集工具；测试期间不移动或拔插电极。').pack(anchor='w')
    row=ttk.Frame(panel);row.pack(fill='x',pady=8)
    subject=tk.StringVar(value='');host=tk.StringVar(value='192.168.4.1');source=tk.StringVar(value='HUMAN_VALIDATION')
    ttk.Label(row,text='受试者编号').pack(side='left');ttk.Entry(row,textvariable=subject,width=10).pack(side='left')
    ttk.Label(row,text='  设备IP').pack(side='left');ttk.Entry(row,textvariable=host,width=18).pack(side='left')
    ttk.Combobox(row,textvariable=source,values=['HUMAN_VALIDATION','DEVICE_BENCH'],state='readonly',width=22).pack(side='left',padx=8)
    ttk.Label(panel,text='HUMAN_VALIDATION＝真人；DEVICE_BENCH＝离体。按实际接线选择。').pack(anchor='w')
    enable=tk.BooleanVar(value=True);ack=tk.BooleanVar(value=False)
    ttk.Checkbutton(panel,text='本次包含RLD自动开关对照（不勾选时全程关闭，仅验证速率和链路）',variable=enable).pack(anchor='w',pady=5)
    ttk.Checkbutton(panel,text='真人开启前：硬件负责人已核实公共电极仅接一路RLD、另一路输出已隔离，输入具有限流；独立电池/Wi-Fi，无USB、充电器或有线仪器连接。',variable=ack).pack(anchor='w')
    ttk.Label(panel,text='勾选只是操作者确认，不会使未知硬件自动变得安全。RLD保持上电关闭，每次开启最多100秒，结束自动关闭。',wraplength=880).pack(anchor='w',pady=5)
    status=tk.StringVar(value='准备好后开始，过程不需要反复确认。');ttk.Label(panel,textvariable=status,wraplength=880,font=('',12)).pack(anchor='w',pady=8)
    log=tk.Text(panel,height=19,wrap='word');log.pack(fill='both',expand=True)
    actions=ttk.Frame(panel);actions.pack(fill='x',pady=8);events=queue.Queue();state=dict(thread=None,stop=None,path=None,closing=False)
    def emit(x):events.put(('text',str(x)))
    def start():
        name=subject.get().strip()
        if not name or len(name)>24 or not all(c.isascii() and (c.isalnum() or c in '-_') for c in name):messagebox.showerror('编号','填写数字或P007这类编号，不填姓名。');return
        if source.get()=='HUMAN_VALIDATION' and enable.get() and not ack.get():messagebox.showerror('硬件条件','请核实真人RLD条件后确认；未核实可取消RLD自动开关，先完成速率和链路测试。');return
        args=(name,host.get().strip(),source.get(),enable.get(),ack.get());state['stop']=threading.Event()
        def work():
            try:events.put(('done',run(*args,state['stop'],emit)))
            except Exception:events.put(('error',traceback.format_exc()))
        state['thread']=threading.Thread(target=work,daemon=True);start_button.config(state='disabled');state['thread'].start()
    def stop():
        if state['stop']:state['stop'].set();status.set('正在停止、确认RLD关闭并保存，请等待。')
    def close():
        if state['thread'] and state['thread'].is_alive():state['closing']=True;stop()
        else:app.destroy()
    def poll():
        try:
            while True:
                kind,v=events.get_nowait()
                if kind=='text':
                    log.insert('end',v+'\n');log.see('end')
                    if v.startswith(('阶段','实验中止','未确认')):status.set(v)
                else:
                    start_button.config(state='normal')
                    if kind=='done':state['path']=v['zip'];status.set('已保存完整结果ZIP。'+(' 实验完成。' if v['outcome']['complete'] else ' 实验未完成，请查看结果原因。'))
                    else:log.insert('end',v+'\n');status.set('未能完成，请保留错误信息。')
                    if state['closing']:app.destroy();return
        except queue.Empty:pass
        app.after(100,poll)
    start_button=ttk.Button(actions,text='开始一次联合验证',command=start);start_button.pack(side='left')
    ttk.Button(actions,text='停止并保存 / 关闭RLD',command=stop).pack(side='left',padx=8)
    def open_result():
        if state['path'] and os.name=='nt':os.startfile(str(Path(state['path']).parent))
    ttk.Button(actions,text='打开结果文件夹',command=open_result).pack(side='left')
    app.protocol('WM_DELETE_WINDOW',close);app.after(100,poll);app.mainloop()

if __name__=='__main__':main()
