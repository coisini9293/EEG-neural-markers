"""实验B 采集层测试：导出文件、音频校验、真实采集路径（假设备模块）、停止/失败保留数据、离线重算。

没有硬件：设备相关模块（EEG_Timing_Test/eeg_http/…）用假模块替换，假接收器按加速时钟吐出合成 EG23 帧，
并真实写出带 CRC 的 raw_eg23.bin，因此离线重算也走真实的 read_raw。
"""
from copy import deepcopy
from pathlib import Path
import csv
import json
import struct
import sys
import threading
import time
import types
import zipfile
import zlib

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
import eeg_expb_analysis as analysis
import eeg_expb_capture as cap
import eeg_expb_export as export
import eeg_expb_protocol as proto
import eeg_expb_session as sess
import eeg_expb_sim as sim

FRAME = struct.Struct("<4sIQQIHH8I16iI")
REV = "RC12-TEST"


def settings(**kw):
    s = dict(subject_id="S01", day_id="D01", reference_site="左耳垂", scope="calibration_only", mode="trial",
             listener_group="dev", eye_state="open", volume_pct=60, note="")
    s.update(kw)
    return s


@pytest.fixture(scope="module")
def docs():
    return proto.load_freeze_and_tracks()


# ---------------------------------------------------------------- 假设备
class FakeReceiver:
    """按约 45× 实时吐帧；写真实 raw_eg23.bin；frame_guard 回调与真实 Receiver 一致。"""

    def __init__(self, host, port, folder, emit, frame_guard=None):
        self.folder, self.frame_guard = Path(folder), frame_guard
        self.stop_flag, self.ready = threading.Event(), threading.Event()
        self.latest, self.error, self.report = None, "", {}
        self.thread = threading.Thread(target=self.run, daemon=True)

    def snapshot(self):
        return self.latest, self.error

    def run(self):
        rng, t, seq, n = np.random.default_rng(3), 1_000_000, 0, 0
        offs = np.tile(np.arange(8, dtype=np.int64) * 500, (100, 1))
        with (self.folder / "raw_eg23.bin").open("wb") as raw:
            while not self.stop_flag.is_set():
                starts = t + np.arange(100, dtype=np.int64) * sim.FRAME_INTERVAL_US
                codes = sim.synth_codes(starts, offs, 10.0, rng, 12)
                for i in range(100):
                    args = (b"EG23", seq, int(starts[i]), int(starts[i]) + 4386, 2 << 8, 0, 0,
                            *offs[i].tolist(), *codes[i].tolist())
                    blob = FRAME.pack(*args, 0)
                    blob = FRAME.pack(*args, zlib.crc32(blob[:128]) & 0xFFFFFFFF)
                    raw.write(blob)
                    frame = FRAME.unpack(blob)
                    self.latest = frame
                    if self.frame_guard:
                        self.frame_guard(frame)
                    seq, n = seq + 1, n + 1
                t = int(starts[-1]) + sim.FRAME_INTERVAL_US
                self.ready.set()
                time.sleep(0.008)
        self.report = dict(frames=n, error="")

    def close(self):
        self.stop_flag.set()
        self.thread.join(5)


def install_fake_device(monkeypatch, *, fw=REV):
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
    status = {"fw_revision": fw, "afe_pga_gain": 12, "reverse_scan": False, "discard_first": False}
    mod("EEG_Alpha_Fixed", guard_frame=lambda f: None, guard_state=lambda s, base, closing=False: s)
    mod("EEG_Timing_Test", Receiver=FakeReceiver)
    mod("eeg_http", HTTP_EVENTS=[], request=lambda host, port: dict(status))
    mod("eeg_rld_control", apply_command=lambda dev, action: {"rld_drive_enabled": False, "rld_head_readback": 1, **status})
    mod("eeg_timing_control", REVISION=REV, apply_profile=lambda host, p, port: dict(status), same_config=lambda a, b: True,
        validate=lambda s: s)
    monkeypatch.setattr(cap, "archive_folder", lambda folder: str(folder) + ".zip")


class FakeBridge:
    def __init__(self, stop=None, stop_on_stai=None):
        self.stop, self.stop_on_stai, self.stai_calls, self.logs, self.reveals = stop, stop_on_stai, 0, [], []

    def display(self, name, rnd, seconds):
        return {"host_render_ack_ns": time.perf_counter_ns()}

    def gate(self, name, rnd, monitor):
        monitor()
        return {"operator_confirmed": True}

    def ask_stai(self, kind, rnd, item_order, monitor):
        self.stai_calls += 1
        assert sorted(item_order) == list(range(1, 21))
        if self.stop_on_stai and self.stai_calls == self.stop_on_stai:
            self.stop.set()
        return sim.default_answers(kind, rnd)

    def makeup(self, block, candidates, monitor):
        return []

    def reveal(self, rnd, monitor):
        self.reveals.append(rnd["round_id"])

    def progress(self, phase, remain_sec):
        pass

    def emit(self, text):
        self.logs.append(text)


class FakePlayer:
    played = []

    def __init__(self, volume_pct):
        pass

    def play(self, track):
        FakePlayer.played.append(track["file_id"])

    def stop(self):
        pass


def run_real(tmp_path, docs, monkeypatch, **bridge_kw):
    install_fake_device(monkeypatch)
    monkeypatch.setattr(cap, "Player", FakePlayer)
    FakePlayer.played = []
    stop, skip = threading.Event(), threading.Event()
    bridge = FakeBridge(stop=stop, **bridge_kw)
    s = proto.validate_settings(settings(), docs[0])
    return cap.run_real_session(s, tmp_path, stop, skip, bridge, rehearsal=True), bridge


# ---------------------------------------------------------------- 测试
def test_verify_audio_passes_and_detects_tampering(docs):
    freeze, tracks = docs
    plan = proto.build_schedule(freeze, tracks, "full")
    assert cap.verify_audio(plan) == []
    bad = deepcopy(plan)
    next(p for p in bad if p["track"])["track"]["sha256"] = "0" * 64
    assert any("sha256" in x for x in cap.verify_audio(bad))
    missing = deepcopy(plan)
    next(p for p in missing if p["track"])["track"]["audio_file"] = "music/expb/nope.wav"
    assert any("不存在" in x for x in cap.verify_audio(missing))


def test_export_files_for_simulated_session(tmp_path, docs):
    freeze, tracks = docs
    io = sim.SimIO()
    payload = sess.ExpBSession(freeze, tracks, settings(), io, rehearsal=True, simulated=True).run()
    names = export.write_outputs(tmp_path, payload, io.events)
    assert all((tmp_path / n).is_file() for n in names)
    rounds = list(csv.DictReader((tmp_path / "rounds.csv").open(encoding="utf-8-sig")))
    assert [r["round_id"] for r in rounds] == ["R1", "R2", "R3", "R4", "R5", "R6"]
    assert rounds[0]["stimulus_start_device_us"] != "" and rounds[0]["y"] != ""
    preds = list(csv.DictReader((tmp_path / "predictions.csv").open(encoding="utf-8-sig")))
    assert len(preds) == 4 * 4 and all(p["snapshot_hash"].startswith("sha256:") for p in preds)
    assert len(list(csv.DictReader((tmp_path / "stai_items.csv").open(encoding="utf-8-sig")))) == 20 * 2 * 6
    lines = (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["type"] == "session_plan"
    note = (tmp_path / "README_RESULT.txt").read_text(encoding="utf-8")
    assert "是否可作为分析数据：否" in note and "模拟数据：True" in note
    assert json.loads((tmp_path / "session.json").read_text(encoding="utf-8"))["freeze"]["version"]


def test_real_session_full_path_saves_everything(tmp_path, docs, monkeypatch):
    out, bridge = run_real(tmp_path, docs, monkeypatch)
    p, folder = out["payload"], Path(out["folder"])
    assert [r["round_id"] for r in p["rounds"]] == ["R1", "R2", "R3", "R4", "R5", "R6"]
    assert p["simulated_data"] is False and p["rehearsal"] is True and p["valid_for_analysis"] is False
    assert p["device_protocol_complete"] is True and p["off_confirmed"] is True
    raw = folder / "capture" / "raw_eg23.bin"
    assert raw.stat().st_size % 132 == 0 and raw.stat().st_size > 132 * 1000
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["complete"] is True and protocol["hardware_tested"] is False and protocol["status_samples"]
    assert FakePlayer.played == [r["file_id"] for r in p["rounds"] if r["kind"] == "music"]
    events = [json.loads(x) for x in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["type"] == "display_ack" and e["host_render_ack_ns"] for e in events)
    assert any(e["type"] == "operator_gate" for e in events)
    assert (folder / "source_snapshot" / "eeg_expb_session.py").is_file()
    assert bridge.reveals == ["R2", "R3", "R5", "R6"]
    r2 = p["rounds"][1]
    assert r2["eeg"]["z_valid"] and r2["quality"]["stimulus"]["fs_hz"] == pytest.approx(228, abs=1)


def test_offline_recompute_matches_online(tmp_path, docs, monkeypatch):
    out, _ = run_real(tmp_path, docs, monkeypatch)
    res = analysis.analyze_folder(out["folder"])
    rows = list(csv.DictReader((Path(res["output_dir"]) / "rounds_offline.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 6
    for r in rows:
        assert r["z_offline_primary"] != ""
        assert abs(float(r["z_diff"])) < 1e-6              # 同一批帧、同一函数：离线与在线应一致
    report = json.loads((Path(res["output_dir"]) / "offline_report.json").read_text(encoding="utf-8"))
    assert len(report["script_sha256"]) == 64 and report["raw_modified"] is False


def test_offline_refuses_simulated_session(tmp_path, docs):
    freeze, tracks = docs
    io = sim.SimIO()
    payload = sess.ExpBSession(freeze, tracks, settings(), io, rehearsal=True, simulated=True).run()
    export.write_outputs(tmp_path, payload, io.events)
    with pytest.raises(ValueError, match="模拟数据"):
        analysis.analyze_folder(tmp_path)


def test_stop_keeps_completed_rounds_and_saves(tmp_path, docs, monkeypatch):
    out, _ = run_real(tmp_path, docs, monkeypatch, stop_on_stai=5)     # 第5次问卷约在 R3 听前
    p, folder = out["payload"], Path(out["folder"])
    assert p["aborted"] is True and p["valid_for_analysis"] is False
    assert len(p["rounds"]) >= 2 and p["rounds"][-1]["aborted"] is True
    assert (folder / "session.json").is_file() and (folder / "capture" / "raw_eg23.bin").stat().st_size > 0


def test_wrong_firmware_fails_before_capture_but_still_saves(tmp_path, docs, monkeypatch):
    install_fake_device(monkeypatch, fw="OTHER")
    stop, skip = threading.Event(), threading.Event()
    out = cap.run_real_session(proto.validate_settings(settings(), docs[0]), tmp_path, stop, skip, FakeBridge(stop),
                               rehearsal=True)
    p = out["payload"]
    assert p["aborted"] is True and p["rounds"] == [] and "RC12" in p["device_error"]
    assert (Path(out["folder"]) / "protocol.json").is_file()


def test_tampered_audio_blocks_real_capture(tmp_path, docs, monkeypatch):
    install_fake_device(monkeypatch)
    freeze, tracks = deepcopy(docs[0]), deepcopy(docs[1])
    target = freeze["calibration_sequence"][1]["file_id"]
    for t in tracks["tracks"]:
        if t["file_id"] == target:
            t["sha256"] = "1" * 64
    monkeypatch.setattr(proto, "load_freeze_and_tracks", lambda *a: (freeze, tracks))
    with pytest.raises(ValueError, match="音频校验失败"):
        cap.run_real_session(proto.validate_settings(settings(), freeze), tmp_path, threading.Event(), threading.Event(),
                             FakeBridge())
    assert list(tmp_path.iterdir()) == []                 # 校验失败不应创建会话文件夹


def test_archive_creates_manifest_and_zip(tmp_path):
    folder = tmp_path / "S"
    folder.mkdir()
    (folder / "a.txt").write_text("x", encoding="utf-8")
    zip_path = cap.archive_folder(folder)
    with zipfile.ZipFile(zip_path) as z:
        assert any(n.endswith("manifest.json") for n in z.namelist())
