"""实验B · 相同试听历史上的前瞻预测：RC12 统一平台托管插件的操作员面板。

宿主协议与起步准备一致（managed_panel_v1）：
- create_panel(parent, host_context, on_acquire, on_release, on_busy, get_host_context)；
- 采集开始前 on_acquire 让平台释放监测接收器，保存完成后才 on_release 归还；
- 未全部冻结时只允许「试运行」，正式模式被拒绝；
- 没有设备时只能做「画面演练」（虚拟时钟+合成帧，结果恒为无效，界面和文件都明确标注）。

界面分三页：场次设置 / 预检与冻结清单 / 运行监控。受试者画面见 eeg_expb_screens.py。
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import eeg_expb_capture as cap
import eeg_expb_protocol as proto
from eeg_expb_screens import ParticipantScreen, format_reveal
from eeg_gaitprep_protocol import MAPPINGS

UI_VERSION = "0.1.0"
ROOT = Path(__file__).resolve().parent
PHASE_KEYS = {"induce_ready": "GAME_READY", "induce": "GAME", "stai_pre": "STAI_PRE", "stai_post": "STAI_POST",
              "pre_baseline": "BASELINE", "stimulus": "STIMULUS", "rest": "REST", "makeup_wait": "WAIT", "END": "END"}
PHASE_LABELS = {"induce_ready": "准备游戏", "induce": "游戏诱导", "stai_pre": "听前问卷", "pre_baseline": "EEG基线",
                "stimulus": "刺激（音乐/静默）", "stai_post": "听后问卷", "rest": "休息", "makeup_wait": "等待操作者决定是否补做",
                "END": "结束"}


def preflight(settings: Mapping[str, Any], freeze: Mapping[str, Any], tracks: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """开跑前检查：冻结/曲库一致、音频 sha256、播放库、冻结状态。返回 (是否可开跑, 逐条说明)。"""
    lines: list[str] = []
    ok = True
    errors = proto.validate_freeze(freeze, tracks)
    lines.append("✓ 冻结配置与曲库一致" if not errors else "✗ 冻结/曲库问题：" + "；".join(errors))
    ok &= not errors
    plan = proto.build_schedule(freeze, tracks, settings["scope"])
    problems = cap.verify_audio(plan)
    lines.append(f"✓ {sum(1 for p in plan if p['track'])} 首音频存在且 sha256 一致" if not problems else "✗ " + "；".join(problems))
    ok &= not problems
    try:
        import pygame  # noqa: F401
        lines.append("✓ 播放库 pygame 可用")
    except Exception as ex:
        lines.append(f"✗ 播放库 pygame 不可用：{ex}")
        ok = False
    st = proto.freeze_status(freeze)
    lines.append(f"{'✓' if st['complete'] else '！'} 冻结清单 {st['frozen']}/{st['total']}"
                 + ("" if st["complete"] else "：未全部冻结，只能试运行，不得产出主结论"))
    total = proto.planned_seconds(freeze, plan)
    lines.append(f"本场共 {len(plan)} 轮，计时约 {total // 60} 分 {total % 60:02d} 秒（不含问卷与人工确认）")
    d = freeze["durations_sec"]
    redo_sec = int(d["induce"] + d["pre_baseline"] + d["stimulus"] + d["rest"])
    mk = freeze["makeup"]
    lines.append(f"量表 {proto.SCALE_NAME} 共 {len(proto.STAI_ITEMS)} 题，题序每次随机打乱（正式模式必须）。")
    lines.append("补做：" + (f"启用，每轮最多 {mk['max_attempts_per_round']} 次；每个阶段结束时由操作者决定；"
                              f"每补做 1 轮约增加 {redo_sec // 60} 分 {redo_sec % 60:02d} 秒" if mk["enabled"] else "未启用"))
    lines.append("！ 本插件尚未在真实设备上联调（hardware_tested=False），首次上机请先用‘缩短计时’跑一遍。")
    return bool(ok), lines


class PanelBridge:
    """采集线程 → Tk 线程的桥：把请求放进队列并等待界面完成。所有等待都响应停止。"""

    def __init__(self, events: queue.Queue, stop: threading.Event) -> None:
        self.events, self.stop = events, stop

    def _ask(self, tag: str, payload: dict[str, Any], monitor: Callable[[], Any] | None, timeout: float | None) -> dict[str, Any]:
        ack = threading.Event()
        payload.update(event=ack, result={})
        self.events.put((tag, payload))
        deadline = None if timeout is None else time.monotonic() + timeout
        while not ack.wait(0.1):
            if self.stop.is_set():
                raise InterruptedError("操作者停止；保留已收到的数据。")
            if monitor:
                monitor()
            if deadline and time.monotonic() > deadline:
                raise TimeoutError("受试者画面没有刷新确认。")
        return payload["result"]

    def display(self, name: str, rnd: Mapping[str, Any] | None, seconds: float | None) -> dict[str, Any]:
        return self._ask("display", dict(name=name, rnd=rnd, seconds=seconds), None, 5.0)

    def gate(self, name: str, rnd: Mapping[str, Any], monitor: Callable[[], Any]) -> dict[str, Any]:
        return self._ask("gate", dict(name=name, rnd=rnd), monitor, None)

    def ask_stai(self, kind: str, rnd: Mapping[str, Any], item_order: Sequence[int],
                 monitor: Callable[[], Any]) -> dict[int, int]:
        res = self._ask("stai", dict(kind=kind, rnd=rnd, item_order=list(item_order)), monitor, None)
        return res["answers"]

    def makeup(self, block: str, candidates: Sequence[Mapping[str, Any]], monitor: Callable[[], Any]) -> list[str]:
        """请操作者决定是否补做失效轮；返回要补做的原轮 ID。"""
        res = self._ask("makeup", dict(block=block, candidates=[dict(c) for c in candidates]), monitor, None)
        return list(res.get("chosen", []))

    def reveal(self, rnd: Mapping[str, Any], monitor: Callable[[], Any]) -> None:
        self._ask("reveal", dict(rnd=rnd), monitor, None)

    def progress(self, phase: str, remain_sec: int) -> None:
        self.events.put(("progress", (phase, remain_sec)))

    def emit(self, text: str) -> None:
        self.events.put(("log", text))


def create_panel(parent: Any, host_context: Mapping[str, Any] | None = None, *, on_acquire: Callable[[], Any] | None = None,
                 on_release: Callable[[], Any] | None = None, on_busy: Callable[[bool], Any] | None = None,
                 get_host_context: Callable[[], Mapping[str, Any]] | None = None) -> Any:
    """在已有 Tk 应用中嵌入实验B。宿主回调都在 Tk 线程执行。"""
    import tkinter as tk
    from tkinter import messagebox, ttk
    app = parent.winfo_toplevel()
    embedded = host_context is not None
    inherited = json.loads(json.dumps(host_context or {}, ensure_ascii=False, allow_nan=False))
    if embedded:
        for key in ("host", "mapping_id"):
            if not isinstance(inherited.get(key), str) or not inherited[key].strip():
                raise ValueError("统一平台未提供实际设置：" + key)
        if inherited["mapping_id"] not in MAPPINGS:
            raise ValueError("统一平台接线布局不受本实验支持，不能自动改名。")
        if "channels" in inherited and inherited["channels"] != MAPPINGS[inherited["mapping_id"]]["channels"]:
            raise ValueError("平台硬件通道表与布局ID不一致，请先修正真实接线记录。")
    freeze, tracks = proto.load_freeze_and_tracks()

    panel = ttk.Frame(parent)
    book = ttk.Notebook(panel)
    page_set, page_pre, page_run = ttk.Frame(book, padding=10), ttk.Frame(book, padding=10), ttk.Frame(book, padding=8)
    for fr, label in ((page_set, "场次设置"), (page_pre, "预检 / 冻结清单"), (page_run, "运行监控")):
        book.add(fr, text=label)

    defaults = dict(subject_id=str(inherited.get("subject_id", "")).strip() or "S001",
                    day_id=datetime.now().strftime("%Y-%m-%d"), host=str(inherited.get("host", "192.168.4.1")),
                    reference_site=str(inherited.get("reference_site", "")).strip(),
                    mapping_id=str(inherited.get("mapping_id", "wide16_v1")), scope="full", mode="trial",
                    listener_group="dev", eye_state="open", volume_pct="60", note="")
    var = {k: tk.StringVar(master=panel, value=v) for k, v in defaults.items()}
    locked = {"subject_id", "host", "mapping_id"} if embedded else set()
    if embedded and defaults["reference_site"]:
        locked.add("reference_site")
    controls: list[Any] = []
    inherited_controls: list[Any] = []

    def entry(row: int, label: str, key: str) -> None:
        ttk.Label(page_set, text=label).grid(row=row, column=0, sticky="w", pady=3)
        w = ttk.Entry(page_set, textvariable=var[key], width=28)
        w.grid(row=row, column=1, columnspan=3, sticky="ew", pady=3)
        controls.append(w)
        if key in locked:
            inherited_controls.append(w)

    def options(row: int, label: str, key: str, items: list[tuple[str, str]]) -> None:
        ttk.Label(page_set, text=label).grid(row=row, column=0, sticky="w", pady=3)
        for col, (value, text) in enumerate(items, 1):
            w = ttk.Radiobutton(page_set, text=text, variable=var[key], value=value)
            w.grid(row=row, column=col, sticky="w", padx=4)
            controls.append(w)
            if key in locked:
                inherited_controls.append(w)

    entry(0, "匿名受试者编号", "subject_id")
    entry(1, "采集日期/批次", "day_id")
    entry(2, "设备IP", "host")
    entry(3, "实际REF耳位（如 左耳垂）", "reference_site")
    options(4, "接线布局", "mapping_id", [(k, k) for k in MAPPINGS])
    options(5, "场次范围", "scope", [("full", "校准+验收（10轮）"), ("calibration_only", "仅校准（6轮）")])
    options(6, "运行模式", "mode", [("trial", "试运行（可用于调试）"), ("formal", "正式（需冻结清单全部冻结）")])
    options(7, "听者类别", "listener_group", [("pilot", "预试听者"), ("dev", "开发听者"), ("test", "验收听者")])
    options(8, "眼态", "eye_state", [("open", "睁眼"), ("closed", "闭眼")])
    entry(9, "音量（10–100）", "volume_pct")
    entry(10, "备注", "note")
    short_var = tk.BooleanVar(master=panel, value=False)
    confirmed = tk.BooleanVar(master=panel, value=inherited.get("wiring_confirmed") is True if embedded else False)
    understood = tk.BooleanVar(master=panel, value=False)
    for row, (variable, text) in enumerate([
            (short_var, "缩短计时（仅调试；数据标为演练，不可用于分析）"),
            (confirmed, "已继承平台接线确认" if embedded else "已核对实际接线：耳夹REF，帽AFz/GND接RLD"),
            (understood, "已向受试者说明流程；游戏已就绪；有人观察；耳机音量已调好。")], 11):
        w = ttk.Checkbutton(page_set, text=text, variable=variable)
        w.grid(row=row, column=0, columnspan=4, sticky="w", pady=2)
        controls.append(w)
        if variable is confirmed and embedded:
            inherited_controls.append(w)
    page_set.columnconfigure(1, weight=1)

    pre_text = tk.Text(page_pre, height=14, wrap="word", font=("Microsoft YaHei", -15))
    pre_text.pack(fill="both", expand=True)
    status = tk.StringVar(value="先在『场次设置』填写信息，点『预检』，再开始。未全部冻结时只能试运行。")
    phase_var, round_var, remain_var = tk.StringVar(value="—"), tk.StringVar(value="—"), tk.StringVar(value="—")
    for r, (name, v) in enumerate((("当前轮", round_var), ("阶段", phase_var), ("本阶段剩余秒", remain_var))):
        ttk.Label(page_run, text=name + "：").grid(row=r, column=0, sticky="w")
        ttk.Label(page_run, textvariable=v, font=("Microsoft YaHei", -18, "bold")).grid(row=r, column=1, sticky="w", padx=8)
    log = tk.Text(page_run, height=10, wrap="word", font=("Microsoft YaHei", -14))
    log.grid(row=3, column=0, columnspan=3, sticky="nsew", pady=6)
    page_run.rowconfigure(3, weight=1)
    page_run.columnconfigure(2, weight=1)

    events: queue.Queue = queue.Queue()
    stop, skip = threading.Event(), threading.Event()
    state: dict[str, Any] = dict(busy=False, screen=None, gate=None, stai=None, reveal=None, closed=False,
                                 transport_owned=False, folder=None, pump_id=None, last_result=None)
    bridge = PanelBridge(events, stop)

    def emit(text: str) -> None:
        events.put(("log", text))

    def values() -> dict[str, Any]:
        raw = {k: v.get().strip() for k, v in var.items()}
        try:
            vol = int(raw["volume_pct"])
        except ValueError:
            raise ValueError("音量必须是 10–100 的整数。") from None
        return {**raw, "volume_pct": vol}

    def check_host_context() -> None:
        if not embedded:
            return
        cur = get_host_context() if get_host_context else inherited
        if not isinstance(cur, Mapping):
            raise ValueError("无法读取统一平台当前设置。")
        for key in ("subject_id", "host", "mapping_id", "channels", "reference_site", "wear_key"):
            if key in inherited and cur.get(key) != inherited.get(key):
                raise ValueError("平台受试者/实际接线设置已变化，请关闭后重新打开插件：" + key)
        if cur.get("wiring_confirmed") is not True:
            raise ValueError("请先在统一平台完成佩戴与REF/RLD确认。")
        if cur.get("simulated") is True or cur.get("is_simulated") is True:
            raise ValueError("实际采集只接受真实设备；软件演练请用『画面演练』按钮。")

    def set_busy(busy: bool) -> None:
        if busy and not state["busy"] and on_busy:
            on_busy(True)
        state["busy"] = busy
        for c in controls:
            c.configure(state="disabled" if busy or c in inherited_controls else "normal")
        if not busy and on_busy:
            try:
                on_busy(False)
            except Exception:
                emit("平台忙碌状态恢复失败：" + traceback.format_exc())

    def release_transport() -> None:
        if not state["transport_owned"]:
            return
        state["transport_owned"] = False
        if on_release:
            try:
                on_release()
            except Exception:
                emit("实验已保存，但平台监测接收器恢复失败：" + traceback.format_exc())

    # ---------------------------------------------------------------- 受试者画面
    def confirm_current(method: str = "mouse") -> None:
        """确认当前 gate（操作者按钮 / 受试者画面按键共用）。"""
        payload = state["gate"] or state["reveal"]
        if not payload:
            return
        payload["result"].update(operator_confirmed=True, host_confirm_ns=time.perf_counter_ns(), confirmation_method=method)
        scr = state["screen"]
        if scr and scr.exists():
            scr.disarm_gate()
        continue_btn.configure(state="disabled")
        state["gate"] = state["reveal"] = None
        payload["event"].set()

    def ensure_screen() -> ParticipantScreen:
        scr = state["screen"]
        if scr and scr.exists():
            return scr
        scr = ParticipantScreen(app, on_confirm=confirm_current, on_stop=request_stop)
        state["screen"] = scr
        return scr

    def ask_makeup(data: Mapping[str, Any]) -> list[str]:
        """逐个询问操作者是否补做（只有操作者能决定；受试者画面显示‘请稍候’）。"""
        block_name = "校准" if data["block"] == "calibration" else "验收"
        chosen: list[str] = []
        for c in data["candidates"]:
            what = "静默" if c["kind"] == "silence" else f"音乐 {c['cell']}"
            why = "脑电整轮不可用" if c["reason"] == "eeg_unusable" else f"失效原因：{c['reason']}"
            text = (f"{block_name}阶段 {c['round_id']}（{what}）需要补做。\n{why}\n\n"
                    "补做会使用同一条件、同一首曲目，排在本阶段末尾；原轮数据保留并标注被取代。\n"
                    f"还可补做 {c['attempts_left']} 次。现在补做吗？")
            if messagebox.askyesno("补做轮次", text, parent=app):
                chosen.append(c["round_id"])
        emit(f"补做决定（{block_name}）：" + ("、".join(chosen) if chosen else "不补做"))
        return chosen

    def handle(tag: str, data: Any) -> None:
        if tag == "log":
            status.set(data)
            log.insert("end", data + "\n")
            log.see("end")
        elif tag == "progress":
            phase_var.set(PHASE_LABELS.get(data[0], data[0]))
            remain_var.set(str(data[1]))
        elif tag == "display":
            scr = ensure_screen()
            name = data["name"]
            scr.set_phase(PHASE_KEYS.get(name, name), center_only=name in ("pre_baseline", "stimulus"))
            phase_var.set(PHASE_LABELS.get(name, name))
            if data.get("rnd"):
                round_var.set(f"{data['rnd']['round_id']}（{data['rnd']['kind']} {data['rnd']['cell'] or ''}）")
            scr.win.update_idletasks()
            data["result"].update(host_render_ack_ns=time.perf_counter_ns(), physical_screen_onset_measured=False)
            data["event"].set()
        elif tag == "gate":
            scr = ensure_screen()
            state["gate"] = data
            scr.arm_gate("游戏已开始，继续", "操作者确认受试者已开始游戏后，按 空格/回车 或点击蓝色按钮。")
            continue_btn.configure(state="normal")
            status.set("等待操作者确认：受试者已开始玩游戏。")
        elif tag == "stai":
            ensure_screen().show_stai(data["kind"], data["item_order"],
                                      lambda answers, d=data: (d["result"].update(answers=answers), d["event"].set()))
        elif tag == "makeup":
            data["result"].update(chosen=ask_makeup(data))
            data["event"].set()
        elif tag == "reveal":
            scr = ensure_screen()
            state["reveal"] = data
            scr.show_reveal(format_reveal(data["rnd"]))
            continue_btn.configure(state="normal")
        elif tag == "done":
            finish(data)

    def finish(data: Mapping[str, Any]) -> None:
        release_transport()
        set_busy(False)
        state["gate"] = state["reveal"] = None
        continue_btn.configure(state="disabled")
        out = data.get("out")
        scr = state["screen"]
        if out:
            state.update(folder=out["folder"], last_result=out)
            p = out["payload"]
            tail = "有效" if p["valid_for_analysis"] else "无效（试运行/演练/模拟，不得作为主结论数据）"
            emit(f"已保存：{out['folder']}；本场数据：{tail}。")
        elif data.get("error"):
            emit("本次运行出错：" + data["error"])
        if scr and scr.exists():
            scr.set_phase("END", center_only=False)

    def pump() -> None:
        try:
            while True:
                tag, data = events.get_nowait()
                try:
                    handle(tag, data)
                except Exception:
                    emit("界面处理错误：" + traceback.format_exc())
        except queue.Empty:
            pass
        if not state["closed"]:
            state["pump_id"] = app.after(60, pump)

    # ---------------------------------------------------------------- 启动 / 停止
    def run_preflight() -> bool:
        try:
            settings = proto.validate_settings(values(), freeze)
            ok, lines = preflight(settings, freeze, tracks)
        except Exception as ex:
            ok, lines = False, ["✗ " + str(ex)]
        pre_text.delete("1.0", "end")
        pre_text.insert("1.0", "\n".join(lines) + "\n\n冻结清单未冻结项：\n" + "\n".join(
            "  · " + m for m in proto.freeze_status(freeze)["missing"]))
        book.select(page_pre)
        status.set("预检通过" if ok else "预检未通过，请看『预检 / 冻结清单』页。")
        return ok

    def launch(worker_fn: Callable[[], dict[str, Any]], *, own_transport: bool) -> None:
        stop.clear()
        skip.clear()
        ensure_screen()
        set_busy(True)
        book.select(page_run)
        if own_transport and on_acquire:
            state["transport_owned"] = True
            on_acquire()

        def worker() -> None:
            try:
                events.put(("done", dict(out=worker_fn())))
            except Exception:
                events.put(("done", dict(out=None, error=traceback.format_exc())))
        threading.Thread(target=worker, daemon=True).start()

    def start_real() -> None:
        if state["busy"] or state["closed"]:
            return
        try:
            check_host_context()
            if not (confirmed.get() and understood.get()):
                raise ValueError("请先确认实际接线与受试者准备（勾选两个确认项）。")
            settings = proto.validate_settings(values(), freeze)
            rehearsal = short_var.get()
            if settings["mode"] == "formal" and rehearsal:
                raise ValueError("正式模式不能缩短计时。")
            if not run_preflight():
                raise ValueError("预检未通过，不能开始。")
            settings.update(host_context_snapshot=inherited, plugin_ui_version=UI_VERSION, mapping_channels=list(
                MAPPINGS[settings["mapping_id"]]["channels"]), host=var["host"].get().strip())
            launch(lambda: cap.run_real_session(settings, ROOT / cap.RESULT_DIR_NAME, stop, skip, bridge,
                                                rehearsal=rehearsal, host=settings["host"]), own_transport=True)
        except Exception as ex:
            release_transport()
            if state["busy"]:
                set_busy(False)
            messagebox.showerror("启动前检查", str(ex), parent=app)

    def start_simulated(speed: float = 1.0, play_audio: bool = False) -> None:
        if state["busy"] or state["closed"]:
            return
        try:
            s = proto.validate_settings({**values(), "mode": "trial"}, freeze)
            launch(lambda: cap.run_simulated_session(s, ROOT / cap.RESULT_DIR_NAME, stop, skip, bridge,
                                                     speed=speed, play_audio=play_audio), own_transport=False)
        except Exception as ex:
            messagebox.showerror("无法演练", str(ex), parent=app)

    def request_stop() -> None:
        stop.set()
        if state["busy"]:
            status.set("已请求停止；数据保存并恢复平台接收器后才能离开。")

    def request_skip() -> None:
        if state["busy"]:
            skip.set()
            emit("已请求跳过当前定时阶段（将记为协议偏离）。")

    def close_panel() -> bool:
        if state["busy"]:
            return False
        if state["closed"]:
            return True
        state["closed"] = True
        if state["pump_id"] is not None:
            app.after_cancel(state["pump_id"])
        release_transport()
        scr = state["screen"]
        if scr and scr.exists():
            scr.win.destroy()
        panel.destroy()
        return True

    # ---------------------------------------------------------------- 按钮条
    bar = ttk.Frame(panel)
    for text, fn in (("预检", run_preflight), ("开始采集（真实设备）", start_real),
                     ("画面演练（不连设备）", lambda: start_simulated(1.0, False)),
                     ("跳过当前阶段", request_skip)):
        b = ttk.Button(bar, text=text, command=fn)
        b.pack(side="left", padx=4)
        controls.append(b)
    ttk.Button(bar, text="停止并保存", command=request_stop).pack(side="right", padx=4)
    bar2 = ttk.Frame(panel)
    continue_btn = ttk.Button(bar2, text="确认继续（游戏已开始 / 揭示后继续）", command=confirm_current, state="disabled")
    continue_btn.pack(side="left", padx=4)
    ttk.Button(bar2, text="打开最近结果", command=lambda: os.startfile(state["folder"]) if state["folder"] else None).pack(side="left", padx=4)
    tk.Label(panel, textvariable=status, anchor="w", bg="#eef5ff", fg="#25324b").pack(side="bottom", fill="x")
    bar2.pack(side="bottom", fill="x", pady=3)
    bar.pack(side="bottom", fill="x", pady=3)
    book.pack(fill="both", expand=True)
    for c in inherited_controls:
        c.configure(state="disabled")
    state["pump_id"] = app.after(60, pump)

    panel.notebook = book
    # 平台顶部「开始」按钮会以 start('GAIT') 调用：对本插件一律表示「开始真实采集」
    panel.start = lambda kind="REAL": start_real()
    panel.start_simulated = start_simulated
    panel.stop = request_stop
    panel.skip_phase = request_skip
    panel.approve_gate = confirm_current
    panel.can_close = lambda: not state["busy"]
    panel.close_panel = close_panel
    panel.settings_vars = var
    panel.run_state = state
    panel.controls = controls
    panel.confirmed_var, panel.understood_var, panel.short_var = confirmed, understood, short_var
    panel.host_context_snapshot = inherited
    panel.run_preflight = run_preflight
    return panel


def create_app(hidden: bool = False) -> Any:
    """独立启动入口（调试用）；统一平台使用 create_panel。"""
    import tkinter as tk
    from tkinter import messagebox
    app = tk.Tk()
    if hidden:
        app.withdraw()
    app.title(f"实验B 前瞻预测｜RC12 · 界面 {UI_VERSION} · 协议 {proto.PROTOCOL_ID}")
    app.geometry(f"{min(1000, app.winfo_screenwidth() - 60)}x{min(760, app.winfo_screenheight() - 80)}")
    panel = create_panel(app)
    panel.pack(fill="both", expand=True)
    app.expb_panel = panel

    def close() -> None:
        if not panel.can_close():
            panel.stop()
            messagebox.showinfo("正在保存", "已请求停止，待数据保存完成后再关闭。", parent=app)
        elif panel.close_panel():
            app.destroy()
    app.protocol("WM_DELETE_WINDOW", close)
    return app


def main() -> None:
    create_app().mainloop()


if __name__ == "__main__":
    main()
