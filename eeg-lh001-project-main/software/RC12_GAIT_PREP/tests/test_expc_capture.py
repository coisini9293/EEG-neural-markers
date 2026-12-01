"""实验C 采集层测试：导出 CSV/JSON、曲库音频SHA256校验、假硬件实时流+CRC raw_eg23.bin、离线重算。"""
from copy import deepcopy
from pathlib import Path
import csv
import json
import sys
import threading

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
import eeg_expb_protocol as expb_proto
import eeg_expb_session as expb_sess
import eeg_expb_sim as expb_sim
import eeg_expc_analysis as analysis
import eeg_expc_capture as cap
import eeg_expc_export as export
import eeg_expc_handoff as handoff_mod
import eeg_expc_protocol as proto
import eeg_expc_session as sess
import eeg_expc_sim as sim

# 直接复用 test_expb_capture 的假接收器与假设备补丁
from test_expb_capture import FakeBridge, FakePlayer, install_fake_device


@pytest.fixture(scope="module")
def docs():
    return proto.load_freeze_and_tracks()


def settings(**kw):
    s = {
        "subject_id": "S01", "day_id": "2026-12-01", "reference_site": "左耳垂",
        "stage_scope": "c0_c1", "c0_source": "onsite", "handoff_path": "",
        "mode": "trial", "listener_group": "dev", "eye_state": "open",
        "c1_latin_index": "0", "c2_order_index": "0", "volume_pct": 60, "note": "",
    }
    s.update(kw)
    return s


def test_verify_pool_audio_passes_and_detects_tampering(docs):
    _, tracks = docs
    assert cap.verify_pool_audio(tracks) == []
    bad = deepcopy(tracks)
    bad["tracks"][0]["sha256"] = "0" * 64
    assert any("sha256" in x for x in cap.verify_pool_audio(bad))
    miss = deepcopy(tracks)
    miss["tracks"][0]["audio_file"] = "expc_audio/missing.wav"
    assert any("不存在" in x for x in cap.verify_pool_audio(miss))


def test_export_files_for_simulated_expc_session(tmp_path, docs):
    freeze, tracks = docs
    io = sim.SimIO()
    payload = sess.ExpCSession(freeze, tracks, settings(), io, rehearsal=True, simulated=True).run()
    names = export.write_outputs(tmp_path, payload, io.events)
    assert all((tmp_path / n).is_file() for n in names)
    rounds = list(csv.DictReader((tmp_path / "rounds.csv").open(encoding="utf-8-sig")))
    assert len(rounds) == 10
    decs = list(csv.DictReader((tmp_path / "decisions.csv").open(encoding="utf-8-sig")))
    assert len(decs) == 3
    assert all(d["snapshot_hash"].startswith("sha256:") for d in decs)
    assert all(d["ablation_used_for_decision"] == "False" for d in decs)
    note = (tmp_path / "README_RESULT.txt").read_text(encoding="utf-8")
    assert "是否可作为有效分析数据：否" in note and "后续另写离线分析脚本" in note


def test_real_session_with_imported_handoff_and_offline_recompute(tmp_path, docs, monkeypatch):
    # 先产出实验B 交接包
    expb_f, expb_t = expb_proto.load_freeze_and_tracks()
    expb_s = {
        "subject_id": "S01", "day_id": "2026-12-01", "reference_site": "左耳垂",
        "scope": "full", "mode": "trial", "listener_group": "dev", "eye_state": "open", "volume_pct": 60,
    }
    expb_payload = expb_sess.ExpBSession(expb_f, expb_t, expb_s, expb_sim.SimIO(), rehearsal=True, simulated=True).run()
    expb_dir = tmp_path / "expb_src"
    expb_dir.mkdir()
    (expb_dir / "session.json").write_text(json.dumps(expb_payload, ensure_ascii=False), encoding="utf-8")
    exp_res = handoff_mod.export_expb_handoff(expb_dir)

    install_fake_device(monkeypatch)
    monkeypatch.setattr(cap, "archive_folder", lambda folder: str(folder) + ".zip")
    monkeypatch.setattr(cap, "Player", FakePlayer)
    FakePlayer.played = []
    stop, skip = threading.Event(), threading.Event()
    bridge = FakeBridge(stop=stop)
    s = settings(c0_source="import_expb", handoff_path=exp_res["manifest_path"])
    out = cap.run_real_session(s, tmp_path / "expc_out", stop, skip, bridge, rehearsal=True)
    p, folder = out["payload"], Path(out["folder"])
    assert p["device_protocol_complete"] is True and p["off_confirmed"] is True
    assert p["simulated_data"] is False and p["rehearsal"] is True and p["valid_for_analysis"] is False
    assert [r["round_id"] for r in p["rounds"]] == [
        "C0_R1", "C0_R2", "C0_R3", "C0_R4", "C0_R5", "C0_R6", "C1_S1", "C1_V0", "C1_V1", "C1_V2",
    ]
    assert len(FakePlayer.played) == 3
    assert bridge.reveals == ["C1_V0", "C1_V1", "C1_V2"]
    assert (folder / "source_snapshot" / "eeg_expc_session.py").is_file()

    # 离线重算：跳过来自实验B交接包的 C0 轮，精确核对本地 C1 轮次
    ana = analysis.analyze_folder(folder)
    rows = list(csv.DictReader((Path(ana["output_dir"]) / "rounds_offline.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 10
    local_rows = [r for r in rows if not r["round_id"].startswith("C0_")]
    assert len(local_rows) == 4
    for r in local_rows:
        assert abs(float(r["z_diff"])) < 1e-6


def test_offline_refuses_simulated_expc_session(tmp_path, docs):
    freeze, tracks = docs
    io = sim.SimIO()
    payload = sess.ExpCSession(freeze, tracks, settings(), io, rehearsal=True, simulated=True).run()
    export.write_outputs(tmp_path, payload, io.events)
    with pytest.raises(ValueError, match="模拟数据"):
        analysis.analyze_folder(tmp_path)


def test_wrong_firmware_fails_safely_and_saves_protocol(tmp_path, docs, monkeypatch):
    install_fake_device(monkeypatch, fw="OTHER")
    monkeypatch.setattr(cap, "archive_folder", lambda folder: str(folder) + ".zip")
    out = cap.run_real_session(
        settings(), tmp_path, threading.Event(), threading.Event(), FakeBridge(threading.Event()), rehearsal=True,
    )
    assert out["payload"]["aborted"] is True and "RC12" in out["payload"]["device_error"]
    assert (Path(out["folder"]) / "protocol.json").is_file()
