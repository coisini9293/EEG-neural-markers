"""RC12, ear REF / AFz RLD OFF: live QC, existing alpha, then MI pilot.

No firmware change. All cue times are software brackets, not hardware triggers.
"""
from pathlib import Path
from types import SimpleNamespace
from collections import deque
from datetime import datetime
import json, random, secrets, threading, queue, time, traceback, os, sys, hashlib

from EEG_Timing_Test import Receiver, save
from EEG_RLD_Suite import archive
from EEG_Alpha_Fixed import guard_state, guard_frame, run_alpha, play_cue
from eeg_timing_control import REVISION, validate, apply_profile, same_config
from eeg_rld_control import apply_command
from eeg_http import request, HTTP_EVENTS
from eeg_timing_analysis import CHANNELS, read_raw

ROOT = Path(__file__).resolve().parent
REFERENCE = 'ear clip REF; cap AFz/GND to RLD; active RLD OFF'
TIMING_NOTICE = ('Software screen-update timestamps and post-cue device-time anchors; '
                 'no photodiode/hardware trigger. Suitable for exploratory seconds-long '
                 'MI power windows, not precise ERP latency or online BCI validation.')


def make_plan(seed):
    rng = random.Random(seed)
    trials = []
    for label in ('LEFT', 'RIGHT', 'RIGHT', 'LEFT'):
        trials.append(dict(index=len(trials), label=label, practice=True, block=0, complete=False))
    for block in (1, 2):
        while True:
            labels = ['LEFT'] * 10 + ['RIGHT'] * 10
            rng.shuffle(labels)
            if not any(len(set(labels[i:i+4])) == 1 for i in range(17)):
                break
        for label in labels:
            trials.append(dict(index=len(trials), label=label, practice=False, block=block, complete=False))
    return trials


def run_capture(kind, host, subject, note, parent, stop, emit, display,
                metrics=None, port=9001, status_port=80, prechecks=None, marker_queue=None):
    if kind not in ('QC', 'MI'):
        raise ValueError('Unknown acquisition kind')
    if not subject or len(subject) > 24 or not all(c.isascii() and (c.isalnum() or c in '_-') for c in subject):
        raise ValueError('编号请使用P001等字母、数字、短横线或下划线，最多24字符。')
    folder = Path(parent) / (kind + '_' + subject + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True, exist_ok=False)
    capture = folder / 'capture'; capture.mkdir()
    seed = secrets.randbits(32)
    protocol = dict(version='RC12_MI_BRIDGE_V1', task=kind, subject_id=subject, note=note,
                    reference=REFERENCE, expected_profile=2, gain=12, channels=CHANNELS,
                    complete=False, run_kind='PILOT_ONLY' if kind == 'MI' else 'CONTACT_SCREENING',
                    error='', timing_limitation=TIMING_NOTICE, seed=seed,
                    trials=make_plan(seed) if kind == 'MI' else [], cues=[],
                    planned_formal_trials=40, planned_practice_trials=4,
                    no_emg_recorded=True, no_classifier=True, prechecks=prechecks or {}, operator_observations=[],
                    created_at=datetime.now().astimezone().isoformat())
    def persist():
        save(folder / 'protocol.json', protocol)
        save(folder / 'outcome.json', protocol)
    persist()
    rx = None; initial = None; base = None; result = None
    began = time.monotonic(); samples = deque(maxlen=4000); sample_lock = threading.Lock()
    device = SimpleNamespace(host=host, status_port=status_port, recording_status=lambda: dict(active=False))
    last_metrics = [0.]
    current_phase = dict(name='', trial_index=None)
    def drain_marks():
        if marker_queue is None: return
        while True:
            try: mark = marker_queue.get_nowait()
            except queue.Empty: return
            mark.update(observed_phase=current_phase['name'], trial_index=current_phase['trial_index'])
            protocol['operator_observations'].append(mark)
            index = current_phase['trial_index']
            if index is not None:
                trial = protocol['trials'][index]
                trial['operator_marked'] = True
                trial.setdefault('operator_marks', []).append(mark)
            emit('观察员已标记本阶段动作/干扰；对应试次将保留但不纳入干净试次。')
    def frame_check(f):
        guard_frame(f)
        with sample_lock: samples.append(f)
    def wait_target(target, seconds, label):
        deadline = time.monotonic() + seconds + 15
        shown = None
        while True:
            drain_marks()
            if stop.is_set(): raise InterruptedError('用户停止，保留部分数据，不算完成。')
            f, err = rx.snapshot()
            if err: raise RuntimeError(err)
            if f:
                guard_frame(f)
                if f[2] >= target: return f
                remaining = max(0, int((target - f[2]) / 1e6) + 1)
                if remaining != shown:
                    shown = remaining; emit(f'{label}｜剩余约{remaining}秒')
            if kind == 'QC' and metrics and time.monotonic() - last_metrics[0] > 2:
                from eeg_bridge_qc import live_metrics
                with sample_lock: rows = list(samples)
                if rows: metrics(live_metrics(rows))
                last_metrics[0] = time.monotonic()
            if time.monotonic() > deadline: raise TimeoutError('设备有效时间未达到阶段要求。')
            stop.wait(.04)
    def phase(name, seconds, trial_index=None):
        drain_marks()
        current_phase.update(name=name, trial_index=trial_index)
        before = guard_state(request(host, status_port), base)
        cue = dict(name=name, trial_index=trial_index, seconds=seconds,
                   device_before_us=int(before['uptime_us']), host_request_ns=time.perf_counter_ns())
        ack = display(name, seconds)
        cue['display_ack'] = ack
        after = guard_state(request(host, status_port), base)
        f, err = rx.snapshot()
        if err or not f: raise RuntimeError(err or '没有有效帧。')
        start = max(int(after['uptime_us']), int(f[2]))
        end = start + int(seconds * 1e6)
        cue.update(device_after_us=int(after['uptime_us']), analysis_start_us=start,
                   analysis_end_us=end, host_response_ns=time.perf_counter_ns())
        protocol['cues'].append(cue); persist()
        wait_target(end, seconds, name)
        return start, end
    try:
        if stop.is_set(): raise InterruptedError('用户停止。')
        initial = request(host, status_port)
        protocol['device_before_control'] = initial
        if initial.get('fw_revision') != REVISION:
            raise ValueError('需要原来的RC12固件；不要刷其他固件。')
        off = apply_command(device, 'off'); validate(off)
        base = apply_profile(host, 2, status_port)
        if not same_config(off, base) or base.get('afe_pga_gain') != 12 or base.get('reverse_scan') or base.get('discard_first'):
            raise ValueError('要求增益12、正向扫描、不丢弃首转换，且配置过程没有重启。')
        guard_state(base, base); protocol['device_initial'] = base; persist()
        rx = Receiver(host, port, capture, emit, frame_guard=frame_check)
        rx.thread.start()
        if not rx.ready.wait(6): raise TimeoutError('未收到脑电数据，请连接板卡热点并关闭其他采集窗口。')
        if rx.snapshot()[1]: raise RuntimeError(rx.snapshot()[1])
        if kind == 'QC':
            phase('准备：松手坐稳，睁眼看加号', 5)
            start, end = phase('安静预检：不调电极，不说话，不咬牙', 30)
            protocol.update(analysis_start_us=start, analysis_end_us=end)
        else:
            phase('准备：手臂有支撑，双手放松；只想象握拳感觉，不实际握拳', 10)
            for trial in protocol['trials']:
                if trial['index'] == 24:
                    phase('两组之间休息：放松，保持电极和线束不动', 30)
                number = trial['index'] + 1 if trial['practice'] else trial['index'] - 3
                label = ('练习' if trial['practice'] else '正式试采') + f' {number}/' + ('4' if trial['practice'] else '40')
                emit(label)
                start, end = phase('REST', 4, trial['index'])
                trial.update(baseline_start_us=start, baseline_end_us=end)
                phase(trial['label'], 1, trial['index'])
                start, end = phase('IMAGINE', 4, trial['index'])
                trial.update(imagery_start_us=start, imagery_end_us=end, complete=True)
                persist()
                phase('RELAX', 2, trial['index'])
            protocol['formal_completed'] = sum(t['complete'] and not t['practice'] for t in protocol['trials'])
        drain_marks(); protocol['complete'] = True
    except Exception as ex:
        protocol.update(complete=False, error=type(ex).__name__ + ': ' + str(ex), traceback=traceback.format_exc())
        emit('本次停止并保留数据：' + str(ex))
    finally:
        if rx and base:
            try: protocol['last_capture_status'] = guard_state(request(host, status_port), base)
            except Exception as ex:
                protocol['complete'] = False; protocol['error'] += ';末状态：' + str(ex)
        if initial and initial.get('fw_revision') == REVISION:
            try:
                final = apply_command(device, 'off')
                protocol['device_final'] = final
                if base: guard_state(final, base, closing=True)
                protocol['off_confirmed'] = final.get('rld_drive_enabled') is False and final.get('rld_head_readback', -1) & 15 == 1
            except Exception as ex:
                protocol['complete'] = False; protocol['error'] += ';结束关闭确认：' + str(ex)
        if rx:
            try:
                rx.close(); protocol['transport'] = rx.report
                if rx.report.get('error'): raise RuntimeError(rx.report['error'])
            except Exception as ex:
                protocol['complete'] = False; protocol['error'] += ';采集结束：' + str(ex)
        protocol['http_events'] = [dict(x) for x in HTTP_EVENTS if x['monotonic'] >= began]
        persist()
        try:
            if kind == 'QC':
                from eeg_bridge_qc import summarize
                raw = read_raw(capture / 'raw_eg23.bin')
                if not protocol.get('analysis_start_us'): raise ValueError('没有完整30秒预检阶段。')
                result = summarize(raw, protocol['analysis_start_us'], protocol['analysis_end_us'])
                result['protocol_complete'] = protocol['complete']
                if not protocol['complete']:
                    result['mi_ready'] = result['alpha_ready'] = False
                    result['issues'].append(protocol['error'])
                save(folder / 'qc_summary.json', result)
                if metrics: metrics(result)
                lines = ['30秒接触预检；不等于生理验证。', '耳夹REF；AFz为RLD电极；RLD关闭。',
                         'MI关键通道可用：' + str(result['mi_ready']), 'Alpha O2可用：' + str(result['alpha_ready'])]
                for row in result['channels']:
                    dc = row.get('dc_median_mv'); peak = row.get('peak_fraction')
                    dc_text = '无' if dc is None else f'{dc:.3f}'
                    peak_text = '无' if peak is None else f'{peak*100:.1f}'
                    lines.append(f"{row['electrode']}: 合格{row['clean_windows']}/7，DC {dc_text}mV，峰值占量程{peak_text}%")
                lines.extend(result['issues']); (folder / 'report.txt').write_text('\n'.join(lines), encoding='utf-8-sig')
            else:
                from eeg_mi_pilot_analysis import analyze
                result = analyze(folder)
        except Exception:
            protocol['analysis_error'] = traceback.format_exc(); persist()
            (folder / '分析错误.txt').write_text(protocol['analysis_error'], encoding='utf-8-sig')
            emit('自动分析异常，原始数据保留，请发送ZIP复核。')
        dest = archive(folder)
        emit('保存完成：' + str(dest))
    return dict(folder=str(folder), zip=str(dest), protocol=protocol, result=result)


def create_app(hidden=False):
    import tkinter as tk
    from tkinter import ttk, messagebox
    app = tk.Tk()
    if hidden: app.withdraw()
    app.title('脑电｜短质控 → Alpha → 运动想象预实验')
    width = min(1160, app.winfo_screenwidth() - 60)
    height = min(900, app.winfo_screenheight() - 100)
    app.geometry(f'{width}x{height}')
    panel = ttk.Frame(app, padding=14); panel.pack(fill='both', expand=True)
    ttk.Label(panel, text='一次佩戴完成入口验证与左右手运动想象试采', font=('', 17, 'bold')).pack(anchor='w')
    ttk.Label(panel, text='耳夹REF · AFz/GND接RLD · 增益12 · NOTIFY · RLD关闭。沿用RC12，无需重刷。\n质控35秒；Alpha约4分20秒；运动想象约9–10分钟（含4次练习、40次试采及中间休息）。').pack(anchor='w', pady=5)
    row = ttk.Frame(panel); row.pack(fill='x')
    subject = tk.StringVar(value='P001'); host = tk.StringVar(value='192.168.4.1'); note = tk.StringVar(value='耳夹REF；AFz/GND接RLD；干电极')
    for label, variable, width in [('编号', subject, 12), ('设备IP', host, 18), ('备注/耳夹侧别位置', note, 58)]:
        ttk.Label(row, text=label).pack(side='left'); ttk.Entry(row, textvariable=variable, width=width).pack(side='left', padx=4)
    confirmed = tk.BooleanVar(); heard = tk.BooleanVar()
    ttk.Checkbutton(panel, text='已核对实际接线；手臂有支撑；我知道运动想象时不实际握拳、不咬牙', variable=confirmed).pack(anchor='w')
    ttk.Checkbutton(panel, text='已试听且能听清Alpha中文提示（运动想象看屏幕提示）', variable=heard).pack(anchor='w')
    cue = tk.StringVar(value='+'); instruction = tk.StringVar(value='先整理接触，再开始30秒安静预检；调整电极后必须重新预检。')
    ttk.Label(panel, textvariable=cue, font=('Arial', 48, 'bold'), anchor='center').pack(fill='x')
    ttk.Label(panel, textvariable=instruction, font=('', 13, 'bold'), anchor='center', wraplength=1050).pack(fill='x', pady=5)
    columns = ('channel', 'dc', 'range', 'rms', 'step', 'quality')
    table = ttk.Frame(panel)
    table.pack(fill='both', expand=True, pady=6)
    tree = ttk.Treeview(table, columns=columns, show='headings', height=8)
    names = ['通道', '原始DC中位数 mV', '原始峰值/量程 %', '1–40Hz RMS µV', '最大相邻跳变 µV', '最近4秒 / 最终7窗']
    for c, title in zip(columns, names): tree.heading(c, text=title); tree.column(c, width=165, anchor='center')
    tree.pack(side='left', fill='both', expand=True)
    scroll = ttk.Scrollbar(table, orient='vertical', command=tree.yview)
    scroll.pack(side='right', fill='y'); tree.configure(yscrollcommand=scroll.set)
    for ch in CHANNELS: tree.insert('', 'end', iid=ch, values=(ch, '—', '—', '—', '—', '等待'))
    tree.tag_configure('bad', foreground='#B42318'); tree.tag_configure('good', foreground='#146C43')
    ttk.Label(panel, text='红色是该窗需检查；合格不证明信号全来自脑。C3/C4/Cz用于运动想象；O2用于Alpha。F4/O1异常保留，不用于主指标。', wraplength=1050).pack(anchor='w')
    status = tk.StringVar(value='关闭其他采集程序，连接脑电板热点。结果存入本程序的“入口与运动想象结果”。')
    ttk.Label(panel, textvariable=status, wraplength=1050).pack(fill='x')
    log = tk.Text(panel, height=4, wrap='word'); log.pack(fill='x', pady=4)
    events = queue.Queue(); marker_queue = queue.Queue(); stop = threading.Event()
    state = dict(busy=False, kind=None, qc=None, qc_capture=None, alpha=None, folder=None, identity=None, checked_at=0)
    buttons = []
    def emit(s): events.put(('log', str(s)))
    def metrics(obj): events.put(('metrics', obj))
    def display(name, seconds):
        ack = threading.Event(); payload = dict(name=name, seconds=seconds, event=ack, result={})
        events.put(('display', payload))
        if not ack.wait(5): raise TimeoutError('屏幕提示未确认刷新，本次停止，不能猜测刺激时刻。')
        return payload['result']
    def identity(): return (subject.get().strip(), host.get().strip(), note.get().strip())
    def start(kind):
        if state['busy']: return
        if not confirmed.get(): messagebox.showinfo('先确认接线', '请核对接线和任务说明后勾选确认。'); return
        who, ip, memo = identity()
        if kind in ('ALPHA', 'MI'):
            if state['identity'] != identity() or not state['qc'] or time.monotonic() - state['checked_at'] > 1800:
                messagebox.showinfo('先做短质控', '请先完成本次佩戴的30秒质控。调整电极或改备注后重新质控。'); return
            needed = 'alpha_ready' if kind == 'ALPHA' else 'mi_ready'
            if not state['qc'].get(needed):
                messagebox.showinfo('关键通道尚不稳定', 'Alpha需O2；运动想象需C3/C4/Cz各至少5/7合格窗且无近轨。先针对红色项调整并复查，不必重复整套工程实验。'); return
        if kind == 'ALPHA' and not heard.get(): messagebox.showinfo('试听', '请先试听中文提示并确认能听清。'); return
        stop.clear(); state['busy'] = True; state['kind'] = kind
        while not marker_queue.empty(): marker_queue.get_nowait()
        for button in buttons: button.configure(state='disabled')
        if kind == 'QC': state.update(qc=None, alpha=None, identity=None)
        if kind == 'ALPHA': state['alpha'] = None
        def provenance(out):
            if not out: return None
            path = Path(out['zip'])
            return dict(folder=out['folder'], zip=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        complete=out['protocol'].get('complete'), result_decision=(out.get('result') or {}).get('decision'))
        qc_capture = state['qc_capture']; alpha_capture = state['alpha']; readiness = state['qc']
        def worker():
            try:
                parent = ROOT / '入口与运动想象结果'
                if kind == 'ALPHA':
                    def alpha_cue(name):
                        play_cue(name); display('ALPHA_' + name, 0)
                    out = run_alpha(ip, 9001, 80, parent, who, stop, emit, cue=alpha_cue, note=memo + ';' + REFERENCE)
                else:
                    prechecks = None
                    if kind == 'MI':
                        prechecks = dict(qc=provenance(qc_capture), alpha=provenance(alpha_capture),
                                         identity=[who, ip, memo], contact_readiness=readiness,
                                         alpha_not_completed=alpha_capture is None,
                                         notice='仅运动想象探索；未完成或未显示Alpha响应不能写为验证通过。软件不能检测佩戴中途改变。')
                        if alpha_capture is None: emit('本次没有完整Alpha前置记录：仅作运动想象探索，不算入口生理验证通过。')
                    out = run_capture(kind, ip, who, memo, parent, stop, emit, display, metrics=metrics,
                                      prechecks=prechecks, marker_queue=marker_queue)
                events.put(('done', (kind, out, (who, ip, memo))))
            except Exception:
                detail = traceback.format_exc(); emit(detail); events.put(('done', (kind, None, (who, ip, memo))))
        threading.Thread(target=worker, daemon=True).start()
    controls = ttk.Frame(panel); controls.pack(fill='x', pady=4)
    for label, kind in [('1. 30秒质控', 'QC'), ('2. 睁闭眼Alpha', 'ALPHA'), ('3. 左右手想象试采', 'MI')]:
        button = ttk.Button(controls, text=label, command=lambda k=kind: start(k)); button.pack(side='left', padx=4); buttons.append(button)
    def preview():
        try: play_cue('EC')
        except Exception as ex: messagebox.showerror('试听失败', str(ex))
    other_controls = ttk.Frame(panel); other_controls.pack(fill='x', pady=4)
    preview_button = ttk.Button(controls, text='试听Alpha语音', command=preview); preview_button.pack(side='left', padx=4); buttons.append(preview_button)
    ttk.Button(other_controls, text='停止并保留', command=stop.set).pack(side='left', padx=4)
    def mark_artifact():
        if state['busy'] and state['kind'] == 'MI':
            marker_queue.put(dict(host_mark_ns=time.perf_counter_ns(), reason='观察员报告实际动作或明显干扰'))
    ttk.Button(other_controls, text='观察员：标记本试次干扰', command=mark_artifact).pack(side='left', padx=4)
    def open_result():
        if state['folder']: os.startfile(state['folder'])
    ttk.Button(other_controls, text='打开最近结果', command=open_result).pack(side='left', padx=4)
    def fmt(v, digits=2): return '—' if v is None else f'{v:.{digits}f}'
    def pump():
        try:
            while True:
                tag, data = events.get_nowait()
                if tag == 'log':
                    status.set(data); log.insert('end', data + '\n'); log.see('end')
                elif tag == 'metrics':
                    for row in data.get('channels', []):
                        ch = row['electrode']; clean = row.get('usable', row.get('clean', False))
                        n = row.get('clean_windows')
                        quality = f'{n}/{row.get("total_windows", 7)}窗' if n is not None else ('本窗合格' if clean else '需检查')
                        if row.get('issues'): quality += ' ' + ';'.join(row['issues'])[:35]
                        peak = row.get('peak_fraction')
                        tree.item(ch, values=(ch, fmt(row.get('dc_median_mv'), 3), fmt(None if peak is None else peak*100, 1), fmt(row.get('rms_uv')), fmt(row.get('step_uv')), quality), tags=('good' if clean else 'bad',))
                elif tag == 'display':
                    name = data['name']
                    mapping = {'REST': ('+', '安静休息，不做动作想象'), 'LEFT': ('←', '记住：想象左手握拳的感觉，手不动'),
                               'RIGHT': ('→', '记住：想象右手握拳的感觉，手不动'), 'IMAGINE': ('+', '保持刚才的动作想象；手和下颌放松'),
                               'RELAX': ('+', '放松，结束本次想象'), 'ALPHA_EO': ('+', '睁眼看加号，自然眨眼'),
                               'ALPHA_EC': ('', '轻轻闭眼，保持清醒'), 'ALPHA_START': ('+', '准备睁闭眼验证'), 'ALPHA_END': ('+', 'Alpha记录结束，正在保存')}
                    a, b = mapping.get(name, ('+', name)); cue.set(a); instruction.set(b)
                    app.update_idletasks(); data['result'].update(host_render_ack_ns=time.perf_counter_ns(), physical_screen_onset_measured=False)
                    data['event'].set()
                elif tag == 'done':
                    kind, out, ident = data; state['busy'] = False
                    for button in buttons: button.configure(state='normal')
                    if out:
                        state['folder'] = out['folder']
                        if kind == 'QC':
                            state.update(qc=out['result'], qc_capture=out, identity=ident, checked_at=time.monotonic())
                            q = out['result'] or {}; instruction.set(f'预检完成：运动想象关键通道{"可试采" if q.get("mi_ready") else "需调整"}；O2 {"可做Alpha" if q.get("alpha_ready") else "需调整"}。')
                        elif kind == 'ALPHA':
                            state['alpha'] = out if out['protocol'].get('complete') else None
                            decision = (out.get('result') or {}).get('decision', {})
                            instruction.set('Alpha：' + decision.get('text', '查看报告；完成不等于验证通过。'))
                        else: instruction.set('运动想象预实验已保存。先看可用试次与两组结果，不把功率变化直接当成分类成功。')
                    else: instruction.set('运行异常，请看日志；不要把本次当作完成。')
        except queue.Empty: pass
        app.after(80, pump)
    def closing():
        if state['busy']:
            stop.set(); messagebox.showinfo('正在保存', '已请求停止。保存完成后再关闭窗口。')
        else: app.destroy()
    app.protocol('WM_DELETE_WINDOW', closing); app.after(80, pump)
    return app


def main(): create_app().mainloop()

if __name__ == '__main__': main()
