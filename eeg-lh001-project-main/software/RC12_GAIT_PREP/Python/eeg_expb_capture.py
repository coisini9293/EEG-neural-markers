"""实验B · 采集层：真实设备 / 画面演练 两种 IO + 会话文件夹、源码快照、归档。

设备安全流程完全沿用起步准备（EEG_Gait_Preparation.run_capture）的做法：
- 固件 RC12 + 增益 12 校验；RLD 先确认 OFF，再固定 NOTIFY/profile 2；每次检查设备状态不得漂移；
- Receiver 原样写 raw_eg23.bin（CRC 校验、缺帧/重启即停止），不自动重连，不伪造数据；
- 所有时标取设备微秒时钟；屏幕刷新只有软件确认（无光电校准），写明局限；
- 结束时再次确认 RLD OFF；无论成败都保存已收到的数据并生成带 SHA256 的 ZIP。

画面演练（simulated）使用虚拟时钟和合成帧，不连接设备；结果恒为 not valid。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Protocol, Sequence

import eeg_expb_protocol as proto
from eeg_expb_export import write_json, write_outputs
from eeg_expb_features import FrameStore
from eeg_expb_session import ExpBSession, wall_iso
from eeg_expb_sim import SimIO

ROOT = Path(__file__).resolve().parent
RESULT_DIR_NAME = "实验B结果"
SOURCE_FILES = (
    "eeg_expb_protocol.py", "eeg_expb_model.py", "eeg_expb_observations.py", "eeg_expb_features.py",
    "eeg_expb_session.py", "eeg_expb_capture.py", "eeg_expb_export.py", "eeg_expb_sim.py",
    "eeg_expb_analysis.py", "EEG_ExpB_Forward.py", "eeg_plugins/PLUGIN_ExpB_ForwardPrediction_RC12.py",
    "eeg_plugins/expb/expb_freeze.json", "eeg_plugins/expb/expb_tracks.json",
    "EEG_Timing_Test.py", "eeg_timing_analysis.py", "eeg_timing_control.py", "EEG_Alpha_Fixed.py",
    "eeg_http.py", "eeg_rld_control.py", "PLUGIN_RELEASE_MANIFEST.json",
)
TIMING_NOTICE = ("时标为设备微秒时钟；屏幕刷新仅有软件确认，不是光电触发；游戏开始为人工标注。"
                 "在线 θ/α 为近似，正式分析请离线重算。")


class Bridge(Protocol):
    """界面侧提供的线程安全回调（在采集线程中调用，内部通过队列转到 Tk 线程）。"""
    def display(self, name: str, rnd: Mapping[str, Any] | None, seconds: float | None) -> dict[str, Any]: ...
    def gate(self, name: str, rnd: Mapping[str, Any], monitor: Callable[[], Any]) -> dict[str, Any]: ...
    def ask_stai(self, kind: str, rnd: Mapping[str, Any], item_order: Sequence[int],
                 monitor: Callable[[], Any]) -> dict[int, int]: ...
    def makeup(self, block: str, candidates: Sequence[Mapping[str, Any]], monitor: Callable[[], Any]) -> list[str]: ...
    def reveal(self, rnd: Mapping[str, Any], monitor: Callable[[], Any]) -> None: ...
    def progress(self, phase: str, remain_sec: int) -> None: ...
    def emit(self, text: str) -> None: ...


# ---------------------------------------------------------------- 音频
def audio_path(track: Mapping[str, Any]) -> Path:
    if not track.get("audio_file"):
        raise ValueError(f"{track.get('file_id')} 没有音频路径")
    return (ROOT / track["audio_file"]).resolve()


def verify_audio(plan: list[Mapping[str, Any]]) -> list[str]:
    """开跑前逐个核对音频存在且 sha256 与曲库一致；返回问题列表（空 = 通过）。"""
    problems: list[str] = []
    for item in plan:
        t = item.get("track")
        if not t:
            continue
        try:
            p = audio_path(t)
            if not p.is_file():
                problems.append(f"{t['file_id']}：音频文件不存在 {p}")
            elif hashlib.sha256(p.read_bytes()).hexdigest() != t["sha256"]:
                problems.append(f"{t['file_id']}：sha256 与曲库不一致（文件被改动或不是同一首）")
        except Exception as ex:
            problems.append(f"{t.get('file_id')}：{ex}")
    return problems


class Player:
    """pygame 播放封装；失败直接抛错，由会话引擎标记本轮失效。"""

    def __init__(self, volume_pct: int) -> None:
        self.volume = max(0.0, min(1.0, volume_pct / 100.0))

    def play(self, track: Mapping[str, Any]) -> None:
        import pygame
        if not pygame.mixer.get_init():
            pygame.mixer.init(frequency=48000, size=-16, channels=2, buffer=512)
        pygame.mixer.music.stop()
        pygame.mixer.music.load(str(audio_path(track)))
        pygame.mixer.music.set_volume(self.volume)
        pygame.mixer.music.play()
        time.sleep(0.05)
        if not pygame.mixer.music.get_busy():
            raise RuntimeError("音频没有开始播放，请检查声卡/音量")

    def stop(self) -> None:
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
        except Exception:
            pass


def beep() -> None:
    try:
        import winsound
        winsound.Beep(880, 250)
    except Exception:
        pass


# ---------------------------------------------------------------- 真实设备 IO
class RealIO:
    """SessionIO 的真实实现：设备时钟来自接收线程写入的 FrameStore。"""

    def __init__(self, *, store: FrameStore, bridge: Bridge, stop: threading.Event, skip: threading.Event,
                 monitor_frame: Callable[[], Any], status_check: Callable[[str], None],
                 player: Player, events: list, emit: Callable[[str], None]) -> None:
        self.store, self.bridge, self.stop_event, self.skip = store, bridge, stop, skip
        self._monitor_frame, self._status_check, self.player = monitor_frame, status_check, player
        self._events, self._emit = events, emit
        self._lock = threading.Lock()

    def monitor(self) -> None:
        if self.stop_event.is_set():
            raise InterruptedError("操作者停止；保留已收到的原始数据。")
        self._monitor_frame()

    def stamp(self) -> dict[str, Any]:
        self.monitor()
        dev = self.store.last_start_us()
        if dev is None:
            raise RuntimeError("没有有效脑电帧，无法取设备时间。")
        return {"device_us": int(dev), "host_ns": time.perf_counter_ns(), "wall_iso": wall_iso()}

    def show(self, phase: str, rnd: Mapping[str, Any] | None, duration_sec: float | None) -> None:
        if phase in ("pre_baseline", "stimulus"):
            self._status_check(phase + "_before")
        ack = self.bridge.display(phase, rnd, duration_sec)
        if phase in ("pre_baseline", "stimulus") and not (isinstance(ack, dict) and ack.get("host_render_ack_ns")):
            raise RuntimeError("没有屏幕软件刷新确认；本段没有有效起点。")
        self.event({"type": "display_ack", "phase": phase, "round_id": (rnd or {}).get("round_id"),
                    "host_render_ack_ns": (ack or {}).get("host_render_ack_ns"),
                    "device_us": self.store.last_start_us(), "physical_screen_onset_measured": False})

    def wait_until(self, target_us: int, phase: str) -> bool:
        deadline, last_remain = None, None
        self.skip.clear()
        while True:
            self.monitor()
            now = self.store.last_start_us()
            if now is not None and now >= target_us:
                if phase in ("pre_baseline", "stimulus"):
                    self._status_check(phase + "_end")
                return True
            if self.skip.is_set():
                self.skip.clear()
                return False
            if now is not None:
                remain = max(0, int((target_us - now) / 1e6) + 1)
                if remain != last_remain:
                    self.bridge.progress(phase, remain)
                    last_remain = remain
                if deadline is None:
                    deadline = time.monotonic() + (target_us - now) / 1e6 + 15
            if deadline and time.monotonic() > deadline:
                raise TimeoutError("设备有效时长不足（设备时钟没有按预期前进），保存并停止。")
            self.stop_event.wait(0.04)

    def operator_gate(self, name: str, rnd: Mapping[str, Any]) -> None:
        start = time.perf_counter_ns()
        ack = self.bridge.gate(name, rnd, self.monitor)
        self.event({"type": "operator_gate", "name": name, "round_id": rnd["round_id"],
                    "host_start_ns": start, "host_end_ns": time.perf_counter_ns(), "ack": ack})

    def ask_stai(self, kind: str, rnd: Mapping[str, Any], item_order: Sequence[int]) -> dict[int, int]:
        return self.bridge.ask_stai(kind, rnd, item_order, self.monitor)

    def choose_makeup(self, block: str, candidates: Sequence[Mapping[str, Any]]) -> list[str]:
        return self.bridge.makeup(block, candidates, self.monitor)

    def play(self, track: Mapping[str, Any]) -> None:
        self.player.play(track)

    def stop_music(self) -> None:
        self.player.stop()

    def cue(self) -> None:
        beep()

    def on_predictions_locked(self, rnd: Mapping[str, Any]) -> None:
        self._emit(f"{rnd['round_id']}：预测已锁定并写入事件流（数值在听后问卷提交后才揭示）。")

    def on_round_scored(self, rnd: Mapping[str, Any]) -> None:
        if rnd.get("predictions"):
            self.bridge.reveal(rnd, self.monitor)

    def event(self, ev: Mapping[str, Any]) -> None:
        with self._lock:
            self._events.append(dict(ev))

    def log(self, text: str, level: str = "info") -> None:
        self._emit(text)


# ---------------------------------------------------------------- 画面演练 IO
class UiSimIO(SimIO):
    """演练：设备用虚拟时钟，画面/问卷/播放走真实界面（播放静音，不碰声卡以外设备）。"""

    def __init__(self, *, bridge: Bridge, stop: threading.Event, skip: threading.Event, speed: float = 1.0,
                 play_audio: bool = False, volume_pct: int = 60) -> None:
        super().__init__(realtime_factor=0.0)
        self.bridge, self.stop_event, self.skip = bridge, stop, skip
        self.speed = max(0.1, speed)
        self.player = Player(volume_pct) if play_audio else None

    def _advance(self, target_us: int) -> None:
        total = max(0.0, (target_us - self.now_us) / 1e6) / self.speed
        end = time.monotonic() + total
        while time.monotonic() < end:
            if self.stop_event.is_set():
                raise InterruptedError("演练停止")
            if self.skip.is_set():
                break
            self.stop_event.wait(min(0.05, max(0.0, end - time.monotonic())))
        super()._advance(target_us)

    def wait_until(self, target_us: int, phase: str) -> bool:
        self.skip.clear()
        remain = [None]
        orig = self._advance

        def stepwise(t: int) -> None:                 # 分段推进，便于刷新倒计时与响应跳过
            while self.now_us < t:
                if self.stop_event.is_set():
                    raise InterruptedError("演练停止")
                if self.skip.is_set():
                    raise TimeoutError("skip")
                nxt = min(t, self.now_us + 1_000_000)
                orig(nxt)
                r = max(0, int((t - self.now_us) / 1e6))
                if r != remain[0]:
                    self.bridge.progress(phase, r)
                    remain[0] = r
        try:
            stepwise(target_us)
            return True
        except TimeoutError:
            self.skip.clear()
            return False

    def show(self, phase: str, rnd: Mapping[str, Any] | None, duration_sec: float | None) -> None:
        self.bridge.display(phase, rnd, duration_sec)

    def operator_gate(self, name: str, rnd: Mapping[str, Any]) -> None:
        self.bridge.gate(name, rnd, lambda: None)

    def ask_stai(self, kind: str, rnd: Mapping[str, Any], item_order: Sequence[int]) -> dict[int, int]:
        return self.bridge.ask_stai(kind, rnd, item_order, lambda: None)

    def choose_makeup(self, block: str, candidates: Sequence[Mapping[str, Any]]) -> list[str]:
        return self.bridge.makeup(block, candidates, lambda: None)

    def play(self, track: Mapping[str, Any]) -> None:
        super().play(track)
        if self.player:
            self.player.play(track)

    def stop_music(self) -> None:
        super().stop_music()
        if self.player:
            self.player.stop()

    def cue(self) -> None:
        beep()

    def on_round_scored(self, rnd: Mapping[str, Any]) -> None:
        super().on_round_scored(rnd)
        if rnd.get("predictions"):
            self.bridge.reveal(rnd, lambda: None)

    def log(self, text: str, level: str = "info") -> None:
        super().log(text, level)
        self.bridge.emit(text)


# ---------------------------------------------------------------- 会话文件夹
def make_folder(parent: Path | str, subject_id: str, tag: str) -> Path:
    folder = Path(parent) / f"ExpB_{tag}_{subject_id}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "capture").mkdir()
    return folder


def source_snapshot(folder: Path) -> None:
    """保存本次运行所用源码副本与哈希，保证结果可追溯到代码版本。"""
    dest = folder / "source_snapshot"
    dest.mkdir()
    hashes: dict[str, str] = {}
    for name in SOURCE_FILES:
        src = ROOT / name
        if src.exists():
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / name)
            hashes[name] = hashlib.sha256(src.read_bytes()).hexdigest()
    write_json(folder / "source_sha256.json", hashes)


def archive_folder(folder: Path) -> str:
    from EEG_RLD_Suite import archive
    return archive(folder)


def run_simulated_session(settings: Mapping[str, Any], parent: Path | str, stop: threading.Event,
                          skip: threading.Event, bridge: Bridge, *, speed: float = 1.0,
                          play_audio: bool = False) -> dict[str, Any]:
    """画面演练：虚拟设备 + 真实界面。输出带「模拟数据」标记，永不 valid。"""
    freeze, tracks = proto.load_freeze_and_tracks()
    folder = make_folder(parent, settings["subject_id"], "REHEARSAL")
    io = UiSimIO(bridge=bridge, stop=stop, skip=skip, speed=speed, play_audio=play_audio, volume_pct=settings["volume_pct"])
    session = ExpBSession(freeze, tracks, settings, io, rehearsal=True, simulated=True)
    payload, error = None, ""
    try:
        payload = session.run()
    except Exception:
        error = traceback.format_exc()
        payload = session.payload()
    write_outputs(folder, payload, io.events)
    source_snapshot(folder)
    return {"folder": str(folder), "zip": archive_folder(folder), "payload": payload, "error": error}


# ---------------------------------------------------------------- 真实采集
def run_real_session(settings: Mapping[str, Any], parent: Path | str, stop: threading.Event, skip: threading.Event,
                     bridge: Bridge, *, rehearsal: bool = False, host: str = "192.168.4.1", port: int = 9001,
                     status_port: int = 80) -> dict[str, Any]:
    """真实设备整场采集。设备/接收/归档逻辑与起步准备一致；无论成败都保存。"""
    # 设备相关模块只在真实采集时才导入，纯逻辑与画面演练不依赖它们。
    from EEG_Alpha_Fixed import guard_frame, guard_state
    from EEG_Timing_Test import Receiver
    from eeg_http import HTTP_EVENTS, request
    from eeg_rld_control import apply_command
    from eeg_timing_control import REVISION, apply_profile, same_config, validate

    freeze, tracks = proto.load_freeze_and_tracks()
    plan = proto.build_schedule(freeze, tracks, settings["scope"])
    problems = verify_audio(plan)
    if problems:
        raise ValueError("音频校验失败：" + "；".join(problems))
    folder = make_folder(parent, settings["subject_id"], "REHEARSAL_REAL" if rehearsal else settings["mode"].upper())
    capture = folder / "capture"
    protocol: dict[str, Any] = dict(settings=dict(settings), protocol_id=proto.PROTOCOL_ID, plugin_version=proto.VERSION,
                                    created_at=datetime.now().astimezone().isoformat(), rehearsal=rehearsal,
                                    gain=12, expected_profile=2, status_samples=[], complete=False, error="",
                                    timing_limitation=TIMING_NOTICE, raw_samples_modified=False,
                                    hardware_tested=False)
    source_snapshot(folder)
    store, events, lock = FrameStore(), [], threading.Lock()
    rx, base, initial, payload = None, None, None, None
    began = time.monotonic()
    device = SimpleNamespace(host=host, status_port=status_port, recording_status=lambda: dict(active=False))

    def persist() -> None:
        write_json(folder / "protocol.json", protocol)

    def on_frame(frame: Any) -> None:
        guard_frame(frame)
        store.append_frame(frame)

    def monitor_frame() -> None:
        if rx:
            _, error = rx.snapshot()
            if error:
                raise RuntimeError(error)

    def status_check(position: str) -> None:
        value = guard_state(request(host, status_port), base)
        if value.get("afe_pga_gain") != 12:
            raise ValueError("实际设备增益必须为12。")
        protocol["status_samples"].append(dict(position=position, status=value))

    persist()
    try:
        initial = request(host, status_port)
        protocol["device_before_control"] = initial
        if initial.get("fw_revision") != REVISION:
            raise ValueError("本程序要求RC12固件，当前设备不匹配。")
        if initial.get("afe_pga_gain") != 12:
            raise ValueError("设备未报告12倍增益；不自动修改或猜测增益。")
        off = apply_command(device, "off")
        validate(off)
        base = apply_profile(host, 2, status_port)
        if not same_config(off, base) or base.get("reverse_scan") or base.get("discard_first"):
            raise ValueError("采集固定配置发生变化，或非正向扫描/保留首转换。")
        guard_state(base, base)
        protocol["device_initial"] = base
        persist()
        rx = Receiver(host, port, capture, bridge.emit, frame_guard=on_frame)
        rx.thread.start()
        if not rx.ready.wait(6):
            raise TimeoutError("未收到数据；请连接脑电板热点并关闭其他采集窗口。")
        io = RealIO(store=store, bridge=bridge, stop=stop, skip=skip, monitor_frame=monitor_frame,
                    status_check=status_check, player=Player(settings["volume_pct"]), events=events, emit=bridge.emit)
        session = ExpBSession(freeze, tracks, settings, io, rehearsal=rehearsal, simulated=False)
        payload = session.run()
        protocol["complete"] = not payload["aborted"]
    except Exception as ex:
        protocol.update(complete=False, error=type(ex).__name__ + ": " + str(ex), traceback=traceback.format_exc())
        bridge.emit("停止并保留：" + str(ex))
        payload = payload or _partial_payload(freeze, tracks, settings, rehearsal, protocol["error"])
    finally:
        _close_device(protocol, rx, base, initial, device, host, status_port, REVISION, guard_state, request, apply_command)
        protocol.update(actual_wall_seconds=time.monotonic() - began, ended_at=datetime.now().astimezone().isoformat(),
                        http_events=[dict(x) for x in HTTP_EVENTS if x["monotonic"] >= began])
        persist()
    return _finish(folder, payload, events, protocol)


def _partial_payload(freeze: Mapping[str, Any], tracks: Mapping[str, Any], settings: Mapping[str, Any],
                     rehearsal: bool, error: str) -> dict[str, Any]:
    """设备准备阶段就失败时的空会话 payload（没有任何轮次，明确标注错误）。"""
    s = ExpBSession(freeze, tracks, settings, SimIO(), rehearsal=rehearsal, simulated=False)
    s.aborted, s.error = True, error
    return s.payload()


def _close_device(protocol, rx, base, initial, device, host, status_port, revision, guard_state, request, apply_command) -> None:
    """关闭接收、确认末状态与 RLD OFF；任一步失败都记入 protocol，不吞错。"""
    if rx:
        try:
            rx.close()
            protocol["transport"] = rx.report
        except Exception as ex:
            protocol["complete"] = False
            protocol["error"] += ";关闭接收：" + str(ex)
        if rx.report.get("error"):
            protocol["complete"] = False
            protocol["error"] += ";" + rx.report["error"]
    if base:
        try:
            protocol["last_capture_status"] = guard_state(request(host, status_port), base)
        except Exception as ex:
            protocol["complete"] = False
            protocol["error"] += ";末状态：" + str(ex)
    if initial and initial.get("fw_revision") == revision:
        try:
            final = apply_command(device, "off")
            protocol["device_final"] = final
            if base:
                guard_state(final, base, closing=True)
            protocol["off_confirmed"] = final.get("rld_drive_enabled") is False and final.get("rld_head_readback", -1) & 15 == 1
        except Exception as ex:
            protocol["complete"] = False
            protocol["error"] += ";RLD关闭确认：" + str(ex)


def _finish(folder: Path, payload: dict[str, Any], events: list, protocol: dict[str, Any]) -> dict[str, Any]:
    payload = {**payload, "device_protocol_complete": protocol["complete"], "device_error": protocol["error"],
               "off_confirmed": protocol.get("off_confirmed")}
    write_outputs(folder, payload, events)
    try:
        zip_path = archive_folder(folder)
    except Exception as ex:
        zip_path = None
        protocol["archive_error"] = str(ex)
        write_json(folder / "protocol.json", protocol)
    return {"folder": str(folder), "zip": zip_path, "payload": payload, "protocol": protocol}
