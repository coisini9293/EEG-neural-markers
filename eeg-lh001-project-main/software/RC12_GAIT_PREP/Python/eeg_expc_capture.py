"""实验C · 采集层：真实设备 / 画面演练 两种 IO + 会话目录、源码快照、归档。

设备初始化、固件校验（RC12 / gain=12 / profile=2 / RLD OFF）、帧接收与保护、
以及断电/中止兜底关闭流程完全沿用实验B与起步准备（不可私自简化或改动）。
"""
from __future__ import annotations

import hashlib
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import eeg_expb_capture as expb_cap
import eeg_expc_handoff as handoff_mod
import eeg_expc_protocol as proto
from eeg_expb_features import FrameStore
from eeg_expc_export import write_json, write_outputs
from eeg_expc_session import ExpCSession
from eeg_expc_sim import SimIO

ROOT = Path(__file__).resolve().parent
RESULT_DIR_NAME = "实验C结果"
TIMING_NOTICE = expb_cap.TIMING_NOTICE
Player = expb_cap.Player
beep = expb_cap.beep
archive_folder = expb_cap.archive_folder

SOURCE_FILES = (
    "eeg_expc_protocol.py", "eeg_expc_verify.py", "eeg_expc_handoff.py", "eeg_expc_policy.py",
    "eeg_expc_session.py", "eeg_expc_capture.py", "eeg_expc_export.py", "eeg_expc_sim.py",
    "eeg_expc_screens.py", "eeg_expc_analysis.py", "EEG_ExpC_ClosedLoop.py",
    "eeg_plugins/PLUGIN_ExpC_ClosedLoop_RC12.py",
    "eeg_plugins/expc/expc_freeze.json", "eeg_plugins/expc/expc_tracks.json",
    "eeg_expb_model.py", "eeg_expb_observations.py", "eeg_expb_features.py",
    "eeg_expb_protocol.py", "eeg_expb_capture.py", "eeg_expb_screens.py",
    "EEG_Timing_Test.py", "eeg_timing_analysis.py", "eeg_timing_control.py", "EEG_Alpha_Fixed.py",
    "eeg_http.py", "eeg_rld_control.py", "PLUGIN_RELEASE_MANIFEST.json",
)


def verify_pool_audio(tracks_doc: Mapping[str, Any]) -> list[str]:
    """核对实验C 曲库中全部声明音频文件存在且 SHA256 一致；返回错误列表。"""
    problems: list[str] = []
    for t in tracks_doc.get("tracks") or ():
        try:
            p = (ROOT / t["audio_file"]).resolve()
            if not p.is_file():
                problems.append(f"{t['file_id']}：音频文件不存在 {p}")
            elif hashlib.sha256(p.read_bytes()).hexdigest() != t["sha256"]:
                problems.append(f"{t['file_id']}：sha256 与曲库不一致（文件被改动或不是同一首）")
        except Exception as ex:
            problems.append(f"{t.get('file_id')}：{ex}")
    return problems


class RealIO(expb_cap.RealIO):
    """继承实验B 真实设备 IO，补充实验C 定曲与揭示回调。"""

    def on_decision_locked(self, rnd: Mapping[str, Any]) -> None:
        self._emit(
            f"{rnd['round_id']}：已锁定选区 {rnd.get('selected_cell')} / 曲目 {rnd.get('file_id') or '失败'}，写入事件流。"
        )

    def on_round_scored(self, rnd: Mapping[str, Any]) -> None:
        if rnd.get("decision"):
            self.bridge.reveal(rnd, self.monitor)


class UiSimIO(expb_cap.UiSimIO):
    """继承实验B 画面演练 IO，补充实验C 定曲与揭示回调。"""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.decisions_locked: list[str] = []

    def on_decision_locked(self, rnd: Mapping[str, Any]) -> None:
        self.decisions_locked.append(rnd["round_id"])
        self.bridge.emit(
            f"{rnd['round_id']}：已锁定选区 {rnd.get('selected_cell')} / 曲目 {rnd.get('file_id') or '失败'}。"
        )

    def on_round_scored(self, rnd: Mapping[str, Any]) -> None:
        self.scored.append(rnd["round_id"])
        if rnd.get("decision"):
            self.bridge.reveal(rnd, lambda: None)


def make_folder(parent: Path | str, subject_id: str, tag: str) -> Path:
    folder = Path(parent) / f"ExpC_{tag}_{subject_id}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "capture").mkdir()
    return folder


def source_snapshot(folder: Path) -> None:
    """保存本次运行所用源码副本与 SHA256 清单。"""
    import shutil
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


def _load_handoff_if_needed(settings: Mapping[str, Any]) -> dict[str, Any] | None:
    if settings.get("c0_source") != "import_expb":
        return None
    hp = str(settings.get("handoff_path") or "").strip()
    return handoff_mod.import_expb_handoff(
        hp,
        expected_subject_id=str(settings.get("subject_id") or "").strip() or None,
        expected_listener_group=str(settings.get("listener_group") or "").strip() or None,
        mode=str(settings.get("mode") or "trial"),
    )


def run_simulated_session(
    settings: Mapping[str, Any],
    parent: Path | str,
    stop: threading.Event,
    skip: threading.Event,
    bridge: Any,
    *,
    speed: float = 1.0,
    play_audio: bool = False,
) -> dict[str, Any]:
    """画面演练：虚拟时钟与合成脑电 + 真实界面/闭环选曲。结果恒为 simulated_data=True, valid=False。"""
    freeze, tracks = proto.load_freeze_and_tracks()
    handoff = _load_handoff_if_needed(settings)
    norm = proto.validate_settings(settings, freeze, tracks, handoff=handoff)
    folder = make_folder(parent, norm["subject_id"], "REHEARSAL")
    io = UiSimIO(
        bridge=bridge, stop=stop, skip=skip, speed=speed,
        play_audio=play_audio, volume_pct=norm["volume_pct"],
    )
    session = ExpCSession(freeze, tracks, norm, io, handoff=handoff, rehearsal=True, simulated=True)
    payload, error = None, ""
    try:
        payload = session.run()
    except Exception:
        error = traceback.format_exc()
        payload = session.payload()
    write_outputs(folder, payload, io.events)
    source_snapshot(folder)
    return {"folder": str(folder), "zip": archive_folder(folder), "payload": payload, "error": error}


def run_real_session(
    settings: Mapping[str, Any],
    parent: Path | str,
    stop: threading.Event,
    skip: threading.Event,
    bridge: Any,
    *,
    rehearsal: bool = False,
    host: str = "192.168.4.1",
    port: int = 9001,
    status_port: int = 80,
) -> dict[str, Any]:
    """真实设备整场采集：复用 RC12 固件/RLD/profile 2/Receiver 安全流。"""
    from EEG_Alpha_Fixed import guard_frame, guard_state
    from EEG_Timing_Test import Receiver
    from eeg_http import HTTP_EVENTS, request
    from eeg_rld_control import apply_command
    from eeg_timing_control import REVISION, apply_profile, same_config, validate

    freeze, tracks = proto.load_freeze_and_tracks()
    handoff = _load_handoff_if_needed(settings)
    norm = proto.validate_settings(settings, freeze, tracks, handoff=handoff)
    problems = verify_pool_audio(tracks)
    if problems:
        raise ValueError("音频池校验失败：" + "；".join(problems[:5]))

    folder = make_folder(parent, norm["subject_id"], "REHEARSAL_REAL" if rehearsal else norm["mode"].upper())
    capture = folder / "capture"
    protocol: dict[str, Any] = {
        "settings": dict(norm), "protocol_id": proto.PROTOCOL_ID, "plugin_version": proto.VERSION,
        "created_at": datetime.now().astimezone().isoformat(), "rehearsal": rehearsal,
        "gain": 12, "expected_profile": 2, "status_samples": [], "complete": False, "error": "",
        "timing_limitation": TIMING_NOTICE, "raw_samples_modified": False, "hardware_tested": False,
    }
    source_snapshot(folder)
    store, events = FrameStore(), []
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
            _, err = rx.snapshot()
            if err:
                raise RuntimeError(err)

    def status_check(position: str) -> None:
        val = guard_state(request(host, status_port), base)
        if val.get("afe_pga_gain") != 12:
            raise ValueError("实际设备增益必须为12。")
        protocol["status_samples"].append({"position": position, "status": val})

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
        io = RealIO(
            store=store, bridge=bridge, stop=stop, skip=skip, monitor_frame=monitor_frame,
            status_check=status_check, player=Player(norm["volume_pct"]), events=events, emit=bridge.emit,
        )
        session = ExpCSession(freeze, tracks, norm, io, handoff=handoff, rehearsal=rehearsal, simulated=False)
        payload = session.run()
        protocol["complete"] = not payload["aborted"]
    except Exception as ex:
        protocol.update(complete=False, error=f"{type(ex).__name__}: {ex}", traceback=traceback.format_exc())
        bridge.emit("停止并保留：" + str(ex))
        payload = payload or _partial_payload(freeze, tracks, norm, handoff, rehearsal, protocol["error"])
    finally:
        expb_cap._close_device(
            protocol, rx, base, initial, device, host, status_port, REVISION, guard_state, request, apply_command,
        )
        protocol.update(
            actual_wall_seconds=time.monotonic() - began,
            ended_at=datetime.now().astimezone().isoformat(),
            http_events=[dict(x) for x in HTTP_EVENTS if x["monotonic"] >= began],
        )
        persist()
    return _finish(folder, payload, events, protocol)


def _partial_payload(
    freeze: Mapping[str, Any], tracks: Mapping[str, Any], settings: Mapping[str, Any],
    handoff: Mapping[str, Any] | None, rehearsal: bool, error: str,
) -> dict[str, Any]:
    s = ExpCSession(freeze, tracks, settings, SimIO(), handoff=handoff, rehearsal=rehearsal, simulated=False)
    s.aborted, s.error = True, error
    return s.payload()


def _finish(folder: Path, payload: dict[str, Any], events: list[dict[str, Any]], protocol: dict[str, Any]) -> dict[str, Any]:
    payload = {
        **payload, "device_protocol_complete": protocol["complete"],
        "device_error": protocol["error"], "off_confirmed": protocol.get("off_confirmed"),
    }
    write_outputs(folder, payload, events)
    try:
        zip_path = archive_folder(folder)
    except Exception as ex:
        zip_path = None
        protocol["archive_error"] = str(ex)
        write_json(folder / "protocol.json", protocol)
    return {"folder": str(folder), "zip": zip_path, "payload": payload, "protocol": protocol}
