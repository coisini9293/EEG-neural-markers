"""Timestamp-aware eyes-open / eyes-closed acquisition; RC12 OFF + NOTIFY only."""
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import json, threading, queue, time, traceback, wave, os
from EEG_Timing_Test import Receiver, save
from EEG_RLD_Suite import archive
from eeg_http import request, HTTP_EVENTS
from eeg_rld_control import apply_command, DEVICE_ERROR_KEYS
from eeg_timing_control import validate, apply_profile, same_config, REVISION
from eeg_timing_analysis import CHANNELS

ROOT = Path(__file__).resolve().parent
STAGES = ('EO0', 'EC1', 'EO1', 'EC2', 'EO2', 'EC3', 'EO3')


def guard_state(s, base, *, closing=False):
    validate(s)
    if not same_config(base, s):
        raise ValueError('设备重启或固定采集配置改变；本次数据不能作为完整验证。')
    if s.get('timing_profile') != 2 or s.get('timing_requested_profile') != 2:
        raise ValueError('实际采样模式不再是逐次中断等待。')
    for key in ('timing_requested_id', 'timing_applied_id', 'timing_client_token'):
        if s.get(key) != base.get(key):
            raise ValueError('其他程序修改了调度命令：' + key)
    if s.get('rld_head_readback', -1) & 15 != 1:
        raise ValueError('RLD关闭寄存器读回不一致。')
    if not closing:
        for key in ('control_requested_id', 'control_applied_id', 'control_client_token'):
            if s.get(key) != base.get(key):
                raise ValueError('采集中出现了其他RLD控制命令：' + key)
    for key in DEVICE_ERROR_KEYS:
        if key not in s or key not in base or s[key] != base[key]:
            raise ValueError('设备错误计数发生变化或缺失：' + key)
    return s


def guard_frame(f):
    if (f[4] >> 8) & 3 != 2:
        raise ValueError('逐帧检查发现非NOTIFY采样模式；已保存异常帧。')
    if f[4] & 48:
        raise ValueError('逐帧检查发现RLD开启或故障；已保存异常帧。')
    if f[4] & 8:
        raise ValueError('逐帧检查发现ADC转换失败；已保存异常帧。')
    if f[4] & (2 | 4):
        raise ValueError('逐帧检查发现扫描顺序或丢弃配置不符。')
    if f[3] < f[2] or any(t > f[3] - f[2] for t in f[7:15]):
        raise ValueError('通道采样时间戳超出扫描范围。')


def wait_until(rx, stop, target_us, seconds, emit, label):
    deadline = time.monotonic() + seconds + 15
    last = None
    while True:
        if stop.is_set():
            raise InterruptedError('用户停止；作为试运行保留。')
        frame, error = rx.snapshot()
        if error:
            raise RuntimeError(error)
        if frame:
            guard_frame(frame)
            if frame[2] >= target_us:
                return frame
            remain = max(0, int((target_us - frame[2]) / 1e6) + 1)
            if remain != last:
                emit(f'{label}｜还剩约 {remain} 秒'); last = remain
        if time.monotonic() > deadline:
            raise TimeoutError('有效设备时间没有达到本段要求；已停止并保留数据。')
        stop.wait(.04)


def play_cue(condition):
    """Bundled offline Chinese WAV. No silent fallback and no runtime TTS dependency."""
    import winsound
    path = ROOT / 'alpha_audio' / (condition + '.wav')
    if not path.is_file():
        raise FileNotFoundError('缺少中文语音，请完整解压：' + str(path))
    winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)


def run_alpha(host, port, status_port, parent, subject, stop, emit, *,
              transition_seconds=5, segment_seconds=30, settle_seconds=15, cue=None, note=''):
    if not subject or len(subject) > 24 or not all(c.isascii() and (c.isalnum() or c in '_-') for c in subject):
        raise ValueError('编号使用P001等字母、数字、短横线或下划线，最多24字符。')
    if min(transition_seconds, segment_seconds, settle_seconds) < 0 or segment_seconds <= 0:
        raise ValueError('实验时长无效。')
    folder = Path(parent) / ('ALPHA_' + subject + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True, exist_ok=False)
    capture = folder / 'capture'; capture.mkdir()
    formal = (transition_seconds, segment_seconds, settle_seconds) == (5, 30, 15) and cue is not None
    protocol = dict(version='RC12_ALPHA_V1', subject_id=subject, source='HUMAN_VALIDATION', note=note,
        complete=False, stop_reason='', error='', formal_protocol=formal, run_kind='INCOMPLETE',
        expected_profile=2, gain=12, primary_channel='O2', secondary_channels=['P3', 'P4'],
        review_channels=['O1', 'T7'], channels=CHANNELS, rld='OFF', reference='unchanged physical reference; no common-average rereference',
        segment_seconds=segment_seconds, transition_seconds=transition_seconds, settle_seconds=settle_seconds,
        protocol_seconds=settle_seconds + 7 * (transition_seconds + segment_seconds),
        timing_semantics='Device microseconds, slot offsets retained. Software audio cues are not sample-accurate ERP triggers.',
        cue_method='callback_present' if cue else 'NONE_TEST_ONLY',
        stages=[], off_confirmed=False, profile_confirmed=False,
        created_at=datetime.now().astimezone().isoformat())
    def persist():
        save(folder / 'protocol.json', protocol)
        save(folder / 'outcome.json', protocol)
    persist()
    rx = None; base = None; initial = None; result = None; started = time.monotonic()
    device = SimpleNamespace(host=host, status_port=status_port, recording_status=lambda: dict(active=False))
    try:
        if stop.is_set(): raise InterruptedError('用户停止；未开始采集。')
        initial = request(host, status_port); protocol['device_before_control'] = initial
        if initial.get('fw_revision') != REVISION:
            raise ValueError('需要RC12固件。上一轮已刷RC12则无需重刷；请确认连接的是同一块板。')
        off = apply_command(device, 'off'); validate(off)
        base = apply_profile(host, 2, status_port)
        if not same_config(off, base): raise ValueError('配置期间设备重启或采集参数改变。')
        if base.get('afe_pga_gain') != 12 or base.get('reverse_scan') or base.get('discard_first'):
            raise ValueError('本次固定方案要求增益12、正向扫描、不丢弃首转换，请核对RC12配置。')
        guard_state(base, base)
        protocol.update(device_initial=base, off_confirmed=True, profile_confirmed=True)
        persist()
        emit('已确认：RLD关闭、逐次中断等待、增益12。开始记录全部16通道原始数据。')
        rx = Receiver(host, port, capture, emit, frame_guard=guard_frame)
        rx.thread.start()
        if not rx.ready.wait(6): raise TimeoutError('没有收到数据；请连接脑电板热点并关闭其他采集程序。')
        frame, error = rx.snapshot()
        if error: raise RuntimeError(error)
        if frame is None: raise RuntimeError('没有有效帧。')
        if cue: cue('START')
        start_state = guard_state(request(host, status_port), base)
        protocol['recording_data_start_us'] = int(frame[2]); persist()
        wait_until(rx, stop, start_state['uptime_us'] + int(settle_seconds * 1e6), settle_seconds, emit, '准备：坐稳，睁眼看加号')
        for index, name in enumerate(STAGES):
            if stop.is_set(): raise InterruptedError('用户停止；作为试运行保留。')
            guard_state(request(host, status_port), base)
            frame, error = rx.snapshot()
            if error: raise RuntimeError(error)
            condition = name[:2]
            label = '睁眼看加号，自然眨眼' if condition == 'EO' else '轻轻闭眼，保持清醒'
            emit(f'第 {index+1}/7 段｜{label}')
            item = dict(name=name, condition=condition, index=index, complete=False,
                cue_device_anchor_us=int(frame[2]), cue_wall_time=datetime.now().astimezone().isoformat(),
                cue_host_monotonic_ns=time.perf_counter_ns())
            if cue: cue(condition)
            item['cue_call_return_ns'] = time.perf_counter_ns()
            item['status_request_host_ns'] = time.perf_counter_ns()
            before = guard_state(request(host, status_port), base)
            item['status_response_host_ns'] = time.perf_counter_ns()
            observed, error = rx.snapshot()
            if error: raise RuntimeError(error)
            item['first_observed_after_cue_us'] = int(observed[2])
            # A post-cue device status prevents receiver backlog from relabelling old samples.
            anchor = max(int(before['uptime_us']), int(observed[2]))
            item.update(before=before, transition_anchor_us=anchor,
                analysis_start_us=anchor + int(transition_seconds * 1e6),
                analysis_end_us=anchor + int((transition_seconds + segment_seconds) * 1e6))
            protocol['stages'].append(item); persist()
            wait_until(rx, stop, item['analysis_start_us'], transition_seconds, emit, label + '｜过渡不计分析')
            wait_until(rx, stop, item['analysis_end_us'], segment_seconds, emit, label)
            item['after'] = guard_state(request(host, status_port), base)
            item['complete'] = True; persist()
        protocol['complete'] = True
    except Exception as ex:
        protocol.update(complete=False, stop_reason=str(ex), error=type(ex).__name__ + ': ' + str(ex), traceback=traceback.format_exc())
        emit('已停止，保留本次数据：' + str(ex))
    finally:
        if cue:
            try: cue('END')
            except Exception as ex: protocol['end_cue_error'] = str(ex)
        # Confirm counters while TCP is still open. Normal client closure may
        # increment firmware tcp_errors/send_fatal and must not invalidate a run.
        if base and rx:
            try:
                protocol['last_capture_status'] = guard_state(request(host, status_port), base)
            except Exception as ex:
                protocol['complete'] = False
                protocol['error'] += '; 记录末状态：' + str(ex)
        if initial and initial.get('fw_revision') == REVISION:
            try:
                final = apply_command(device, 'off')
                protocol['device_final'] = final
                protocol['off_confirmed'] = final.get('rld_drive_enabled') is False and final.get('rld_head_readback', -1) & 15 == 1
                if base: guard_state(final, base, closing=True)
                protocol['profile_confirmed'] = bool(base and final.get('timing_profile') == 2)
            except Exception as ex:
                protocol.update(complete=False, off_confirmed=False, profile_confirmed=False, cleanup_error=str(ex))
                protocol['error'] += '; 结束状态未确认：' + str(ex)
                emit('结束状态未确认，请保留结果：' + str(ex))
        if rx:
            try:
                rx.close()
                protocol['transport'] = rx.report
                if rx.report.get('error'):
                    raise RuntimeError(rx.report['error'])
            except Exception as ex:
                protocol['complete'] = False
                protocol['error'] += '; ' + str(ex)
                protocol['stop_reason'] = protocol['stop_reason'] or str(ex)
        protocol['run_kind'] = 'FORMAL_COMPLETED' if protocol['complete'] and formal else 'TRIAL_ONLY' if protocol['complete'] else 'INCOMPLETE'
        protocol['http_events'] = [dict(e) for e in HTTP_EVENTS if e['monotonic'] >= started]
        persist()
        try:
            from eeg_alpha_analysis import analyze
            result = analyze(folder)
        except Exception:
            protocol['analysis_error'] = traceback.format_exc(); persist()
            (folder / '分析错误.txt').write_text(protocol['analysis_error'], encoding='utf-8-sig')
            emit('原始数据已保留，但自动分析未完成；请发送结果ZIP。')
        dest = archive(folder)
        # archive() returns a Path in this release; the explicit sibling remains portable.
        zip_path = Path(dest) if dest else folder.with_suffix('.zip')
        emit('结果已保存：' + str(zip_path))
    return dict(folder=str(folder), zip=str(zip_path), protocol=protocol, outcome=protocol, result=result)


def create_app():
    import tkinter as tk
    from tkinter import ttk, messagebox
    app = tk.Tk(); app.title('脑电｜睁闭眼 Alpha 验证｜固定推荐配置'); app.geometry('990x790')
    panel = ttk.Frame(app, padding=18); panel.pack(fill='both', expand=True)
    ttk.Label(panel, text='先验证可重复的睁闭眼 Alpha 变化', font=('', 18, 'bold')).pack(anchor='w')
    ttk.Label(panel, text='RLD关闭 · 逐次中断等待 · 增益12 · 广域16通道 · 约4分20秒\n频率按设备真实时间戳分析（上次约228Hz）。O2为主要观察通道，P3/P4作支持；O1/T7保留并标记复核。', wraplength=930).pack(anchor='w', pady=8)
    row = ttk.Frame(panel); row.pack(fill='x', pady=5)
    subject = tk.StringVar(value='P001'); host = tk.StringVar(value='192.168.4.1'); note = tk.StringVar()
    ttk.Label(row, text='编号').pack(side='left'); ttk.Entry(row, textvariable=subject, width=14).pack(side='left', padx=6)
    ttk.Label(row, text='设备IP').pack(side='left'); ttk.Entry(row, textvariable=host, width=20).pack(side='left', padx=6)
    ttk.Label(panel, text='本次备注（如地点、帽子接触调整、清醒程度）').pack(anchor='w', pady=(8,0))
    ttk.Entry(panel, textvariable=note).pack(fill='x')
    ttk.Label(panel, text='沿用已确认的广域接线和参考电极。连接脑电板热点，关闭其他采集窗口。\n睁眼时看下方加号，自然眨眼；闭眼时保持清醒、放松下颌。听到语音再切换。每段前5秒不计入分析。', wraplength=930).pack(anchor='w', pady=8)
    fixation = ttk.Label(panel, text='+', font=('Arial', 66), anchor='center'); fixation.pack(fill='x')
    instruction = tk.StringVar(value='先试听，再开始；实验中只需跟随语音。')
    ttk.Label(panel, textvariable=instruction, font=('', 17, 'bold'), anchor='center', wraplength=930).pack(fill='x', pady=6)
    heard = tk.BooleanVar(value=False)
    ttk.Checkbutton(panel, text='我能清楚听到中文提示', variable=heard).pack(anchor='w')
    status = tk.StringVar(value='所有原始数据都会保存。完成记录不等于已验证Alpha；请看报告的可用数据和重复变化。')
    ttk.Label(panel, textvariable=status, wraplength=930).pack(fill='x', pady=8)
    log = tk.Text(panel, height=7, wrap='word'); log.pack(fill='both', expand=True)
    bar = ttk.Frame(panel); bar.pack(fill='x', pady=10)
    events = queue.Queue(); state = dict(thread=None, stop=None, folder=None, closing=False)
    def emit(text): events.put(('log', text))
    def cue(condition):
        play_cue(condition)
        events.put(('cue', {'EO':'睁眼 · 看加号，自然眨眼', 'EC':'闭眼 · 保持清醒', 'START':'准备 · 睁眼坐稳', 'END':'记录结束 · 请睁眼，等待保存'}[condition]))
    def preview():
        if state['thread'] and state['thread'].is_alive(): return
        try: play_cue('EO')
        except Exception as ex: messagebox.showerror('语音不可用', str(ex))
    def start():
        if not heard.get():
            messagebox.showinfo('先确认声音', '请点“试听中文语音”，调好音量并勾选能听清提示。闭眼后的睁眼指令需要声音。'); return
        sid = subject.get().strip(); hostname = host.get().strip(); memo = note.get().strip()
        if not sid or len(sid)>24 or not all(c.isascii() and (c.isalnum() or c in '_-') for c in sid):
            messagebox.showerror('编号', '使用P001等字母、数字、短横线或下划线，最多24字符。'); return
        state['stop'] = threading.Event(); button.config(state='disabled'); audition.config(state='disabled')
        def work():
            try: events.put(('done', run_alpha(hostname,9001,80,ROOT/'Alpha实验结果',sid,state['stop'],emit,cue=cue,note=memo)))
            except Exception: events.put(('error', traceback.format_exc()))
        state['thread'] = threading.Thread(target=work, daemon=True); state['thread'].start()
    def stop():
        if state['stop']: state['stop'].set(); status.set('正在停止、确认RLD关闭并保存，请等待。')
    def close():
        if state['thread'] and state['thread'].is_alive(): state['closing']=True; stop()
        else: app.destroy()
    def pump():
        try:
            while True:
                kind, value = events.get_nowait()
                if kind == 'log': log.insert('end',value+'\n'); log.see('end'); status.set(value)
                elif kind == 'cue': instruction.set(value)
                else:
                    button.config(state='normal'); audition.config(state='normal')
                    if kind == 'done':
                        state['folder'] = value['folder']
                        instruction.set('已完成七段记录' if value['protocol']['complete'] else '本次未完成；已保留试运行数据')
                        status.set('请打开结果报告，并把完整ALPHA结果ZIP发回分析。'+ (' 自动分析失败，原始数据已保存。' if value['protocol'].get('analysis_error') else ''))
                    else: log.insert('end',value); status.set('发生保存或启动错误，请保留窗口信息。')
                    if state['closing']: app.destroy(); return
        except queue.Empty: pass
        app.after(100, pump)
    def open_result():
        if state['folder']:
            path=Path(state['folder'])/'report.html'
            os.startfile(str(path if path.exists() else Path(state['folder'])))
    audition = ttk.Button(bar,text='试听中文语音',command=preview); audition.pack(side='left')
    button = ttk.Button(bar,text='开始睁闭眼验证',command=start); button.pack(side='left',padx=8)
    ttk.Button(bar,text='停止并保存',command=stop).pack(side='left')
    ttk.Button(bar,text='打开结果报告',command=open_result).pack(side='left',padx=8)
    app.protocol('WM_DELETE_WINDOW',close); app.after(100,pump)
    return app


def main(): create_app().mainloop()
if __name__ == '__main__': main()
