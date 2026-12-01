"""实验C 界面测试：Tk 驱动操作员面板与受试者画面完成闭环演练、交接包预检、补做与宿主回调。"""
from pathlib import Path
import json
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
tk = pytest.importorskip("tkinter")
import EEG_ExpC_ClosedLoop as ui
import eeg_expb_protocol as expb_proto
import eeg_expb_session as expb_sess
import eeg_expb_sim as expb_sim
import eeg_expc_capture as cap
import eeg_expc_handoff as handoff_mod
import eeg_expc_sim as sim
from eeg_expc_screens import format_expc_reveal


@pytest.fixture()
def root():
    try:
        r = tk.Tk()
    except tk.TclError:
        pytest.skip("本机没有可用的 Tk 显示环境")
    r.geometry("1040x760")
    yield r
    try:
        r.destroy()
    except tk.TclError:
        pass


@pytest.fixture(autouse=True)
def results_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(ui.cap, "RESULT_DIR_NAME", str(tmp_path / "res"))
    monkeypatch.setattr(ui, "ROOT", tmp_path)
    monkeypatch.setattr(cap, "archive_folder", lambda folder: str(folder) + ".zip")


def make_panel(root, context=None, **cb):
    panel = ui.create_panel(root, context, **cb)
    panel.pack(fill="both", expand=True)
    if context is None:
        panel.settings_vars["reference_site"].set("左耳垂")
    return panel


def pump(root, until, timeout=90.0, drive=None):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        root.update()
        if drive:
            drive()
        if until():
            return True
        time.sleep(0.01)
    return False


def context(**kw):
    from eeg_gaitprep_protocol import MAPPINGS
    c = {
        "subject_id": "S77", "host": "192.168.4.1", "mapping_id": "wide16_v1",
        "channels": MAPPINGS["wide16_v1"]["channels"], "reference_site": "左耳垂",
        "wiring_confirmed": True, "wear_key": "k",
    }
    c.update(kw)
    return c


def drive_ui(panel, log):
    def step():
        st = panel.run_state
        scr = st["screen"]
        if st["gate"] or st["reveal"]:
            log.append("gate" if st["gate"] else "reveal")
            panel.approve_gate("test")
        elif scr and scr.exists() and scr._stai_cb:
            log.append("stai")
            scr.fill_stai_for_test(sim.default_answers("pre", {}))
    return step


def test_format_expc_reveal_text():
    rnd = {
        "round_id": "C1_V1", "stage": "C1", "arm": "V1", "selected_cell": "T1D1",
        "file_id": "Mformal_T1_s3102_D1", "y_star": 2.4, "z_star": 0.3,
        "decision": {
            "arm": "V1", "selected_cell": "T1D1",
            "candidates": [{"cell": "T1D1", "mean": 1.5, "lo": 0.2, "hi": 2.8}],
            "score": {"in_interval": True},
        },
    }
    txt = format_expc_reveal(rnd)
    assert "C1_V1" in txt and "T1D1" in txt and "✓区间内" in txt


def test_panel_blocks_missing_confirm_and_draft_formal_and_full_pool_shortfall(root, monkeypatch):
    shown = []
    monkeypatch.setattr("tkinter.messagebox.showerror", lambda title, msg, **k: shown.append(msg))
    panel = make_panel(root)
    panel.settings_vars["mode"].set("formal")
    panel.start("GAIT")
    assert shown and "确认" in shown[-1]
    panel.confirmed_var.set(True)
    panel.understood_var.set(True)
    panel.start("GAIT")
    assert "冻结清单" in shown[-1]
    panel.close_panel()


def test_embedded_context_inheritance_and_guards(root, monkeypatch):
    shown = []
    monkeypatch.setattr("tkinter.messagebox.showerror", lambda title, msg, **k: shown.append(msg))
    ctx = {"v": context()}
    panel = make_panel(root, ctx["v"], get_host_context=lambda: ctx["v"])
    assert panel.settings_vars["subject_id"].get() == "S77"
    assert str(panel.controls[0].cget("state")) == "disabled"
    with pytest.raises(ValueError, match="布局"):
        ui.create_panel(root, context(mapping_id="nope"))
    panel.confirmed_var.set(True)
    panel.understood_var.set(True)
    ctx["v"] = context(simulated=True)
    panel.start("GAIT")
    assert "真实设备" in shown[-1]
    ctx["v"] = context(subject_id="OTHER")
    panel.start("GAIT")
    assert "subject_id" in shown[-1]
    panel.close_panel()


def test_full_c0_c1_rehearsal_with_imported_handoff_through_ui(root, tmp_path):
    # 生成实验B 交接包并用面板完整跑完导入 + C1 画面演练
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

    panel = make_panel(root)
    panel.settings_vars["subject_id"].set("S01")
    panel.settings_vars["c0_source"].set("import_expb")
    panel.settings_vars["handoff_path"].set(exp_res["manifest_path"])
    assert panel.run_preflight() is True

    panel.start_simulated(speed=400.0)
    log = []
    assert pump(root, lambda: panel.run_state["last_result"] is not None, timeout=120, drive=drive_ui(panel, log))
    out = panel.run_state["last_result"]
    p = out["payload"]
    assert p["simulated_data"] is True and p["valid_for_analysis"] is False and p["aborted"] is False
    assert [r["round_id"] for r in p["rounds"]] == [
        "C0_R1", "C0_R2", "C0_R3", "C0_R4", "C0_R5", "C0_R6", "C1_S1", "C1_V0", "C1_V1", "C1_V2",
    ]
    assert log.count("gate") == 4 and log.count("stai") == 8 and log.count("reveal") == 3
    assert (Path(out["folder"]) / "decisions.csv").is_file()
    assert panel.can_close() and panel.close_panel()


def test_makeup_dialog_through_ui_adds_redo_round(root, monkeypatch):
    orig, calls = cap.UiSimIO.play, {"n": 0}

    def flaky_play(self, track):
        calls["n"] += 1
        if calls["n"] == 5:   # C1 第 1 个音乐轮播放失败
            raise OSError("no device")
        orig(self, track)

    monkeypatch.setattr(cap.UiSimIO, "play", flaky_play)
    asked = []
    monkeypatch.setattr("tkinter.messagebox.askyesno", lambda title, text, **k: asked.append(text) or True)
    panel = make_panel(root)
    panel.settings_vars["c1_latin_index"].set("0")
    panel.start_simulated(speed=400.0)
    assert pump(root, lambda: panel.run_state["last_result"] is not None, timeout=120, drive=drive_ui(panel, []))
    p = panel.run_state["last_result"]["payload"]
    assert p["rounds"][-1]["round_id"] == "C1_V0-M1"
    assert len(asked) == 1 and "C1_V0" in asked[0] and "audio_play_failed" in asked[0]
    assert panel.close_panel()


def test_host_callbacks_order_on_real_start_failure(root, monkeypatch):
    calls = []
    monkeypatch.setattr(ui.cap, "run_real_session", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("设备不可用")))
    monkeypatch.setattr("tkinter.messagebox.showerror", lambda *a, **k: None)
    panel = make_panel(
        root, context(), on_acquire=lambda: calls.append("acquire"),
        on_release=lambda: calls.append("release"), on_busy=lambda b: calls.append(("busy", b)),
    )
    panel.confirmed_var.set(True)
    panel.understood_var.set(True)
    panel.start("GAIT")
    assert pump(root, lambda: not panel.run_state["busy"], timeout=20)
    assert calls[:2] == [("busy", True), "acquire"] and "release" in calls and calls[-1] == ("busy", False)
    assert panel.close_panel()


def test_preflight_reports_audio_freeze_and_pool_demand(root):
    panel = make_panel(root)
    assert panel.run_preflight() is True
    panel.settings_vars["stage_scope"].set("full")
    assert panel.run_preflight() is True
    text = panel.notebook.nametowidget(panel.notebook.select()).winfo_children()[0].get("1.0", "end")
    assert "SHA256 一致" in text and "冻结清单 0/11" in text and "曲库余量告警" in text
    panel.close_panel()
