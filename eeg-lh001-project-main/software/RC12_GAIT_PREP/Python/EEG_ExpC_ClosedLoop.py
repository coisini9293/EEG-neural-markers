"""实验C · 新曲收益与闭环迭代：RC12 统一平台托管插件的操作员面板（managed_panel_v1）。

宿主协议与实验B完全一致：
- create_panel(parent, host_context, on_acquire, on_release, on_busy, get_host_context)；
- 真实采集前 on_acquire 接管设备接收器，保存与安全关闭后 on_release 归还；
- 冻结清单未全冻结、曲库不足或交接包非正式有效时，正式模式一律拒绝；
- 无真实设备时可运行「画面演练」（虚拟时钟+合成脑电+真实闭环逻辑，结果恒为无效）。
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

import eeg_expb_capture as expb_cap
import eeg_expc_capture as cap
import eeg_expc_handoff as handoff_mod
import eeg_expc_protocol as proto
from eeg_expc_screens import ParticipantScreen, format_expc_reveal
from eeg_gaitprep_protocol import MAPPINGS

UI_VERSION = "0.1.0"
ROOT = Path(__file__).resolve().parent
PHASE_KEYS = {
    "induce_ready": "GAME_READY", "induce": "GAME", "stai_pre": "STAI_PRE", "stai_post": "STAI_POST",
    "pre_baseline": "BASELINE", "stimulus": "STIMULUS", "rest": "REST", "makeup_wait": "WAIT", "END": "END",
}
PHASE_LABELS = {
    "induce_ready": "准备游戏", "induce": "游戏诱导", "stai_pre": "听前问卷", "pre_baseline": "EEG基线",
    "stimulus": "刺激（音乐/静默）", "stai_post": "听后问卷", "rest": "休息",
    "makeup_wait": "等待操作者决定是否补做", "END": "结束",
}


def preflight(
    settings: Mapping[str, Any],
    freeze: Mapping[str, Any],
    tracks: Mapping[str, Any],
    *,
    handoff: Mapping[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """开跑前综合预检：冻结配置、曲库音频、实验B交接包、最坏缺曲与冻结清单。"""
    lines: list[str] = []
    ok = True
    errors = proto.validate_freeze(freeze, tracks)
    lines.append("✓ 冻结配置与曲库结构一致" if not errors else "✗ 冻结/曲库问题：" + "；".join(errors))
    ok &= not errors

    problems = cap.verify_pool_audio(tracks)
    lines.append(
        f"✓ 曲库全部 {len(tracks['tracks'])} 首 WAV 存在且 SHA256 一致"
        if not problems else "✗ 音频文件问题：" + "；".join(problems[:4])
    )
    ok &= not problems

    try:
        import pygame  # noqa: F401
        lines.append("✓ 播放库 pygame 可用")
    except Exception as ex:
        lines.append(f"✗ 播放库 pygame 不可用：{ex}")
        ok = False

    if settings.get("c0_source") == "import_expb":
        if handoff is None:
            lines.append("✗ C0 来源选择导入实验B交接包，但尚未加载有效的 handoff_manifest.json")
            ok = False
        else:
            lines.append(
                f"✓ 实验B交接包校验通过（已剔除验收标签，C0={len(handoff['c0_rounds'])}轮，"
                f"正式可用={handoff.get('valid_for_formal')}）"
            )

    excl_fids = (handoff or {}).get("excluded_heard_file_ids") or ()
    excl_mids = (handoff or {}).get("excluded_heard_master_ids") or ()
    pool = proto.validate_track_pool_for_scope(
        freeze, tracks, settings["stage_scope"],
        excluded_file_ids=excl_fids, excluded_master_ids=excl_mids,
    )
    cell_txt = "  ".join(f"{c}:{info['available']}/{info['required_worst_case']}" for c, info in pool["per_cell"].items())
    if pool["sufficient"]:
        lines.append(f"✓ 曲库余量满足最坏同格需求（{cell_txt}）")
    else:
        short_msg = "；".join(pool["shortfalls"])
        if settings["mode"] == "formal":
            lines.append(f"✗ 曲库缺曲，正式模式拒绝启动：{short_msg}")
            ok = False
        else:
            lines.append(f"！ 曲库余量告警（{cell_txt}）：{short_msg}（正式模式将被拒绝；试运行/演练可测闭环流程）")

    st = proto.freeze_status(freeze)
    lines.append(
        f"{'✓' if st['complete'] else '！'} 冻结清单 {st['frozen']}/{st['total']}"
        + ("" if st["complete"] else "：未全部冻结，只能试运行，正式模式将被拒绝")
    )
    counts = proto.planned_round_counts(freeze, settings["stage_scope"], settings["c0_source"])
    secs = proto.planned_seconds(freeze, counts["total"], rehearsal=False)
    c1_ord, _ = proto.c1_arm_order(freeze, settings.get("c1_latin_index"), settings["subject_id"])
    c2_ord, _ = proto.c2_arm_order(freeze, settings.get("c2_order_index"), settings["subject_id"])
    lines.append(
        f"计划轮次：{counts['total']} 轮（C0={counts['c0']}, C1={counts['c1']}, C2={counts['c2']}），"
        f"约 {secs // 60} 分 {secs % 60:02d} 秒（不含问卷与人工确认）"
    )
    lines.append(f"C1 平衡次序：{c1_ord}    C2 隔离臂次序：{c2_ord}    量表：{proto.SCALE_NAME}（打乱题序）")
    lines.append("！ 本插件尚未在真实设备上联调（hardware_tested=False），首次上机请先用‘缩短计时’跑一遍。")
    return bool(ok), lines


class PanelBridge:
    """采集线程 → Tk 线程通信桥（队列异步转主线程）。"""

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
        return self._ask("display", {"name": name, "rnd": rnd, "seconds": seconds}, None, 5.0)

    def gate(self, name: str, rnd: Mapping[str, Any], monitor: Callable[[], Any]) -> dict[str, Any]:
        return self._ask("gate", {"name": name, "rnd": rnd}, monitor, None)

    def ask_stai(self, kind: str, rnd: Mapping[str, Any], item_order: Sequence[int], monitor: Callable[[], Any]) -> dict[int, int]:
        res = self._ask("stai", {"kind": kind, "rnd": rnd, "item_order": list(item_order)}, monitor, None)
        return res["answers"]

    def makeup(self, block: str, candidates: Sequence[Mapping[str, Any]], monitor: Callable[[], Any]) -> list[str]:
        res = self._ask("makeup", {"block": block, "candidates": [dict(c) for c in candidates]}, monitor, None)
        return list(res.get("chosen", []))

    def reveal(self, rnd: Mapping[str, Any], monitor: Callable[[], Any]) -> None:
        self._ask("reveal", {"rnd": rnd}, monitor, None)

    def progress(self, phase: str, remain_sec: int) -> None:
        self.events.put(("progress", (phase, remain_sec)))

    def emit(self, text: str) -> None:
        self.events.put(("log", text))


def _check_host_context(inherited: Mapping[str, Any], get_host_context: Callable[[], Mapping[str, Any]] | None) -> None:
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


def _validate_embedded_context(inherited: Mapping[str, Any]) -> None:
    for key in ("host", "mapping_id"):
        if not isinstance(inherited.get(key), str) or not inherited[key].strip():
            raise ValueError("统一平台未提供实际设置：" + key)
    if inherited["mapping_id"] not in MAPPINGS:
        raise ValueError("统一平台接线布局不受本实验支持，不能自动改名。")
    if "channels" in inherited and inherited["channels"] != MAPPINGS[inherited["mapping_id"]]["channels"]:
        raise ValueError("平台硬件通道表与布局ID不一致，请先修正真实接线记录。")


def _add_pair(
    page: Any, ttk: Any, row: int, l1: str, k1: str, l2: str, k2: str,
    var: Mapping[str, Any], locked: set[str], controls: list[Any], inherited: list[Any],
) -> None:
    for col_base, label, key in ((0, l1, k1), (2, l2, k2)):
        ttk.Label(page, text=label).grid(row=row, column=col_base, sticky="w", pady=2, padx=(0, 4))
        w = ttk.Entry(page, textvariable=var[key], width=20)
        w.grid(row=row, column=col_base + 1, sticky="ew", pady=2, padx=(0, 10))
        controls.append(w)
        if key in locked:
            inherited.append(w)


def _add_radios(
    page: Any, ttk: Any, row: int, label: str, key: str, items: Sequence[tuple[str, str]],
    var: Mapping[str, Any], locked: set[str], controls: list[Any], inherited: list[Any],
    col_start: int = 0, colspan: int | None = None,
) -> None:
    ttk.Label(page, text=label).grid(row=row, column=col_start, sticky="w", pady=2, padx=(0, 4))
    fr = ttk.Frame(page)
    fr.grid(row=row, column=col_start + 1, columnspan=(3 - col_start) if colspan is None else colspan, sticky="w", pady=2)
    for val, text in items:
        w = ttk.Radiobutton(fr, text=text, variable=var[key], value=val)
        w.pack(side="left", padx=(0, 8))
        controls.append(w)
        if key in locked:
            inherited.append(w)


def _build_main_settings(
    ttk: Any, page_set: Any, var: Mapping[str, Any], locked: set[str],
    confirmed: Any, understood: Any, embedded: bool,
) -> tuple[list[Any], list[Any]]:
    controls: list[Any] = []
    inherited: list[Any] = []
    _add_pair(page_set, ttk, 0, "匿名受试者编号", "subject_id", "采集日期/批次", "day_id", var, locked, controls, inherited)
    _add_pair(page_set, ttk, 1, "实际REF耳位", "reference_site", "音量（10–100）", "volume_pct", var, locked, controls, inherited)
    _add_radios(page_set, ttk, 2, "阶段范围", "stage_scope", [("c0_c1", "C0+C1（试运行起点）"), ("full", "C0+C1+C2（完整闭环，需补齐曲库）")], var, locked, controls, inherited)
    _add_radios(page_set, ttk, 3, "C0 校准来源", "c0_source", [("onsite", "现场按C0序列采集"), ("import_expb", "导入实验B冻结交接包")], var, locked, controls, inherited)
    _add_radios(page_set, ttk, 4, "运行模式", "mode", [("trial", "试运行（调试/缺曲可用）"), ("formal", "正式（需全冻结+曲库达标）")], var, locked, controls, inherited)
    _add_radios(page_set, ttk, 5, "听者类别", "listener_group", [("pilot", "预试"), ("dev", "开发"), ("test", "验收")], var, locked, controls, inherited, col_start=0, colspan=1)
    _add_radios(page_set, ttk, 5, "眼态", "eye_state", [("open", "睁眼"), ("closed", "闭眼")], var, locked, controls, inherited, col_start=2, colspan=1)
    for row, (variable, text) in enumerate([
        (confirmed, "已继承平台接线确认" if embedded else "已核对实际接线：耳夹REF，帽AFz/GND接RLD"),
        (understood, "已向受试者说明流程；游戏已就绪；有人观察；耳机音量已调好。"),
    ], 6):
        w = ttk.Checkbutton(page_set, text=text, variable=variable)
        w.grid(row=row, column=0, columnspan=4, sticky="w", pady=2)
        controls.append(w)
        if variable is confirmed and embedded:
            inherited.append(w)
    page_set.columnconfigure(1, weight=1)
    page_set.columnconfigure(3, weight=1)
    return controls, inherited


def _build_adv_settings(
    ttk: Any, page_adv: Any, var: Mapping[str, Any], locked: set[str],
    short_var: Any, on_browse_handoff: Callable[[], None], on_export_handoff: Callable[[], None],
) -> tuple[list[Any], list[Any]]:
    controls: list[Any] = []
    inherited: list[Any] = []
    _add_pair(page_adv, ttk, 0, "设备IP", "host", "备注", "note", var, locked, controls, inherited)
    _add_radios(page_adv, ttk, 1, "接线布局", "mapping_id", [(k, k) for k in MAPPINGS], var, locked, controls, inherited)
    ttk.Label(page_adv, text="实验B交接清单").grid(row=2, column=0, sticky="w", pady=3, padx=(0, 4))
    hf_fr = ttk.Frame(page_adv)
    hf_fr.grid(row=2, column=1, columnspan=3, sticky="ew", pady=3)
    hf_entry = ttk.Entry(hf_fr, textvariable=var["handoff_path"], width=36)
    hf_entry.pack(side="left", fill="x", expand=True)
    b1 = ttk.Button(hf_fr, text="选择清单...", command=on_browse_handoff)
    b2 = ttk.Button(hf_fr, text="从实验B目录导出...", command=on_export_handoff)
    b1.pack(side="left", padx=4)
    b2.pack(side="left")
    controls.extend([hf_entry, b1, b2])
    _add_pair(page_adv, ttk, 3, "C1拉丁方行(auto/0-2)", "c1_latin_index", "C2臂次序(auto/0-1)", "c2_order_index", var, locked, controls, inherited)
    w_short = ttk.Checkbutton(page_adv, text="缩短计时（仅调试；数据标为演练，不可用于分析）", variable=short_var)
    w_short.grid(row=4, column=0, columnspan=4, sticky="w", pady=3)
    controls.append(w_short)
    page_adv.columnconfigure(1, weight=1)
    page_adv.columnconfigure(3, weight=1)
    return controls, inherited


def create_panel(
    parent: Any,
    host_context: Mapping[str, Any] | None = None,
    *,
    on_acquire: Callable[[], Any] | None = None,
    on_release: Callable[[], Any] | None = None,
    on_busy: Callable[[bool], Any] | None = None,
    get_host_context: Callable[[], Mapping[str, Any]] | None = None,
) -> Any:
    """在统一平台中嵌入实验C 操作员面板；宿主回调均在 Tk 主线程调用。"""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    app = parent.winfo_toplevel()
    embedded = host_context is not None
    inherited = json.loads(json.dumps(host_context or {}, ensure_ascii=False, allow_nan=False))
    if embedded:
        _validate_embedded_context(inherited)
    freeze, tracks = proto.load_freeze_and_tracks()

    panel = ttk.Frame(parent)
    book = ttk.Notebook(panel)
    page_set = ttk.Frame(book, padding=6)
    page_adv = ttk.Frame(book, padding=8)
    page_pre, page_run = ttk.Frame(book, padding=10), ttk.Frame(book, padding=6)
    for fr, label in (
        (page_set, "场次设置"), (page_adv, "交接 / 硬件与平衡"),
        (page_pre, "预检 / 冻结清单"), (page_run, "运行监控"),
    ):
        book.add(fr, text=label)

    defaults = {
        "subject_id": str(inherited.get("subject_id", "")).strip() or ("" if embedded else "S001"),
        "day_id": datetime.now().strftime("%Y-%m-%d"),
        "host": str(inherited.get("host", "192.168.4.1")),
        "reference_site": str(inherited.get("reference_site", "")).strip(),
        "mapping_id": str(inherited.get("mapping_id", "wide16_v1")),
        "stage_scope": "c0_c1", "c0_source": "onsite", "handoff_path": "",
        "mode": "trial", "listener_group": "dev", "eye_state": "open",
        "c1_latin_index": "auto", "c2_order_index": "auto", "volume_pct": "60", "note": "",
    }
    var = {k: tk.StringVar(master=panel, value=v) for k, v in defaults.items()}
    locked = {"subject_id", "host", "mapping_id"} if embedded else set()
    if embedded and defaults["reference_site"]:
        locked.add("reference_site")
    short_var = tk.BooleanVar(master=panel, value=False)
    confirmed = tk.BooleanVar(master=panel, value=inherited.get("wiring_confirmed") is True if embedded else False)
    understood = tk.BooleanVar(master=panel, value=False)

    def browse_handoff() -> None:
        path = filedialog.askopenfilename(
            parent=app, title="选择实验B交接清单 handoff_manifest.json",
            filetypes=[("交接清单", "handoff_manifest.json"), ("JSON文件", "*.json")],
        )
        if path:
            var["handoff_path"].set(path)
            var["c0_source"].set("import_expb")

    def export_from_expb() -> None:
        folder = filedialog.askdirectory(parent=app, title="选择实验B结果文件夹（将自动剥离验收库标签）")
        if not folder:
            return
        try:
            res = handoff_mod.export_expb_handoff(folder)
            var["handoff_path"].set(res["manifest_path"])
            var["c0_source"].set("import_expb")
            messagebox.showinfo("已生成交接包", f"已剥离验收库标签并生成：\n{res['manifest_path']}", parent=app)
        except Exception as ex:
            messagebox.showerror("导出失败", str(ex), parent=app)

    c_main, i_main = _build_main_settings(ttk, page_set, var, locked, confirmed, understood, embedded)
    c_adv, i_adv = _build_adv_settings(ttk, page_adv, var, locked, short_var, browse_handoff, export_from_expb)
    controls = c_main + c_adv
    inherited_controls = i_main + i_adv

    pre_text = tk.Text(page_pre, height=14, wrap="word", font=("Microsoft YaHei", -15))
    pre_text.pack(fill="both", expand=True)
    status = tk.StringVar(value="先在『场次设置』填写信息，点『预检』，再开始。未全部冻结时只能试运行。")
    phase_var, round_var, remain_var = tk.StringVar(value="—"), tk.StringVar(value="—"), tk.StringVar(value="—")
    decision_var = tk.StringVar(value="—")
    for r, (name, v) in enumerate((("当前轮", round_var), ("阶段", phase_var), ("本阶段剩余秒", remain_var), ("闭环选曲", decision_var))):
        ttk.Label(page_run, text=name + "：").grid(row=r, column=0, sticky="w")
        ttk.Label(page_run, textvariable=v, font=("Microsoft YaHei", -16, "bold")).grid(row=r, column=1, sticky="w", padx=8)
    log = tk.Text(page_run, height=10, wrap="word", font=("Microsoft YaHei", -14))
    log.grid(row=4, column=0, columnspan=3, sticky="nsew", pady=6)
    page_run.rowconfigure(4, weight=1)
    page_run.columnconfigure(2, weight=1)

    events: queue.Queue = queue.Queue()
    stop, skip = threading.Event(), threading.Event()
    state: dict[str, Any] = {
        "busy": False, "screen": None, "gate": None, "stai": None, "reveal": None,
        "closed": False, "transport_owned": False, "folder": None, "pump_id": None, "last_result": None,
    }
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

    def confirm_current(method: str = "mouse") -> None:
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
        chosen: list[str] = []
        for c in data["candidates"]:
            what = "静默" if c["kind"] == "silence" else f"音乐 {c.get('cell') or ''}"
            why = "脑电整轮不可用" if c["reason"] == "eeg_unusable" else f"失效原因：{c['reason']}"
            text = (
                f"阶段块 {data['block']} 的 {c['round_id']}（{what}）需要补做。\n{why}\n\n"
                "补做使用相同条件与曲目并排在本阶段块末尾；原轮保留并标被取代。\n"
                f"还可补做 {c['attempts_left']} 次。现在补做吗？"
            )
            if messagebox.askyesno("补做轮次", text, parent=app):
                chosen.append(c["round_id"])
        emit(f"补做决定（{data['block']}）：" + ("、".join(chosen) if chosen else "不补做"))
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
                rnd = data["rnd"]
                round_var.set(f"{rnd['round_id']}（{rnd.get('stage')} · {rnd.get('arm') or rnd['kind']}）")
                decision_var.set(f"{rnd.get('selected_cell') or '—'} / {rnd.get('file_id') or '未定曲'}")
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
            ensure_screen().show_stai(
                data["kind"], data["item_order"],
                lambda answers, d=data: (d["result"].update(answers=answers), d["event"].set()),
            )
        elif tag == "makeup":
            data["result"].update(chosen=ask_makeup(data))
            data["event"].set()
        elif tag == "reveal":
            scr = ensure_screen()
            state["reveal"] = data
            scr.show_reveal(format_expc_reveal(data["rnd"]))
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

    def run_preflight() -> bool:
        try:
            raw = values()
            handoff = None
            if raw["c0_source"] == "import_expb":
                handoff = handoff_mod.import_expb_handoff(
                    raw["handoff_path"], expected_subject_id=raw["subject_id"],
                    expected_listener_group=raw["listener_group"], mode=raw["mode"],
                )
            settings = proto.validate_settings(raw, freeze, tracks, handoff=handoff)
            ok, lines = preflight(settings, freeze, tracks, handoff=handoff)
        except Exception as ex:
            ok, lines = False, ["✗ " + str(ex)]
        pre_text.delete("1.0", "end")
        pre_text.insert(
            "1.0",
            "\n".join(lines) + "\n\n冻结清单未冻结项：\n" + "\n".join("  · " + m for m in proto.freeze_status(freeze)["missing"]),
        )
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
                events.put(("done", {"out": worker_fn()}))
            except Exception:
                events.put(("done", {"out": None, "error": traceback.format_exc()}))
        threading.Thread(target=worker, daemon=True).start()

    def start_real() -> None:
        if state["busy"] or state["closed"]:
            return
        try:
            if embedded:
                _check_host_context(inherited, get_host_context)
            if not (confirmed.get() and understood.get()):
                raise ValueError("请先确认实际接线与受试者准备（勾选两个确认项）。")
            raw = values()
            handoff = (
                handoff_mod.import_expb_handoff(
                    raw["handoff_path"], expected_subject_id=raw["subject_id"],
                    expected_listener_group=raw["listener_group"], mode=raw["mode"],
                )
                if raw["c0_source"] == "import_expb" else None
            )
            settings = proto.validate_settings(raw, freeze, tracks, handoff=handoff)
            rehearsal = short_var.get()
            if settings["mode"] == "formal" and rehearsal:
                raise ValueError("正式模式不能缩短计时。")
            if not run_preflight():
                raise ValueError("预检未通过，不能开始。")
            settings.update(
                host_context_snapshot=inherited, plugin_ui_version=UI_VERSION,
                mapping_channels=list(MAPPINGS[settings["mapping_id"]]["channels"]),
                host=var["host"].get().strip(),
            )
            launch(
                lambda: cap.run_real_session(
                    settings, ROOT / cap.RESULT_DIR_NAME, stop, skip, bridge,
                    rehearsal=rehearsal, host=settings["host"],
                ),
                own_transport=True,
            )
        except Exception as ex:
            release_transport()
            if state["busy"]:
                set_busy(False)
            messagebox.showerror("启动前检查", str(ex), parent=app)

    def start_simulated(speed: float = 1.0, play_audio: bool = False) -> None:
        if state["busy"] or state["closed"]:
            return
        try:
            raw = {**values(), "mode": "trial"}
            handoff = (
                handoff_mod.import_expb_handoff(
                    raw["handoff_path"], expected_subject_id=raw["subject_id"],
                    expected_listener_group=raw["listener_group"], mode="trial",
                )
                if raw["c0_source"] == "import_expb" else None
            )
            s = proto.validate_settings(raw, freeze, tracks, handoff=handoff)
            launch(
                lambda: cap.run_simulated_session(
                    s, ROOT / cap.RESULT_DIR_NAME, stop, skip, bridge,
                    speed=speed, play_audio=play_audio,
                ),
                own_transport=False,
            )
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

    bar = ttk.Frame(panel)
    for text, fn in (
        ("预检", run_preflight),
        ("开始采集（真实设备）", start_real),
        ("画面演练（不连设备）", lambda: start_simulated(1.0, False)),
        ("跳过当前阶段", request_skip),
    ):
        b = ttk.Button(bar, text=text, command=fn)
        b.pack(side="left", padx=4)
        controls.append(b)
    ttk.Button(bar, text="停止并保存", command=request_stop).pack(side="right", padx=4)
    bar2 = ttk.Frame(panel)
    continue_btn = ttk.Button(bar2, text="确认继续（游戏已开始 / 揭示后继续）", command=confirm_current, state="disabled")
    continue_btn.pack(side="left", padx=4)
    ttk.Button(bar2, text="打开最近结果", command=lambda: os.startfile(state["folder"]) if state["folder"] else None).pack(side="left", padx=4)
    tk.Label(panel, textvariable=status, anchor="w", bg="#eef5ff", fg="#25324b").pack(side="bottom", fill="x")
    bar2.pack(side="bottom", fill="x", pady=1)
    bar.pack(side="bottom", fill="x", pady=1)
    book.pack(fill="both", expand=True)
    for c in inherited_controls:
        c.configure(state="disabled")
    state["pump_id"] = app.after(60, pump)

    panel.notebook = book
    panel.main_settings_page = page_set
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
    """独立启动入口（调试用）；统一平台通过 create_panel 嵌入。"""
    import tkinter as tk
    from tkinter import messagebox
    app = tk.Tk()
    if hidden:
        app.withdraw()
    app.title(f"实验C 新曲收益与闭环迭代｜RC12 · 界面 {UI_VERSION} · 协议 {proto.PROTOCOL_ID}")
    app.geometry(f"{min(1040, app.winfo_screenwidth() - 60)}x{min(760, app.winfo_screenheight() - 80)}")
    panel = create_panel(app)
    panel.pack(fill="both", expand=True)
    app.expc_panel = panel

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
