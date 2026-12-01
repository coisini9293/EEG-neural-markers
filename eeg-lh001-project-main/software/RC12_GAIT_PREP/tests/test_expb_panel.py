"""实验B 界面测试：用 Tk 驱动操作员面板与受试者画面跑完整场「画面演练」，并检查门控/宿主协议。"""
from pathlib import Path
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
tk = pytest.importorskip("tkinter")
import EEG_ExpB_Forward as ui
import eeg_expb_capture as cap
import eeg_expb_protocol as proto
import eeg_expb_sim as sim
from eeg_expb_screens import format_reveal


@pytest.fixture()
def root():
    try:
        r = tk.Tk()
    except tk.TclError:
        pytest.skip("本机没有可用的 Tk 显示环境")
    r.geometry("900x700")
    yield r
    try:
        r.destroy()
    except tk.TclError:
        pass


@pytest.fixture(autouse=True)
def results_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(ui.cap, "RESULT_DIR_NAME", str(tmp_path / "res"))
    monkeypatch.setattr(ui, "ROOT", tmp_path)                 # 结果写到临时目录，不污染工作区
    monkeypatch.setattr(cap, "archive_folder", lambda folder: str(folder) + ".zip")


def make_panel(root, context=None, **cb):
    panel = ui.create_panel(root, context, **cb)
    panel.pack(fill="both", expand=True)
    if context is None:                                       # 独立模式：REF 耳位需操作者填写
        panel.settings_vars["reference_site"].set("左耳垂")
    return panel


def pump(root, until, timeout=60.0, drive=None):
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
    c = dict(subject_id="S77", host="192.168.4.1", mapping_id="wide16_v1", channels=None, reference_site="左耳垂",
             wiring_confirmed=True, wear_key="k")
    from eeg_gaitprep_protocol import MAPPINGS
    c["channels"] = MAPPINGS["wide16_v1"]["channels"]
    c.update(kw)
    return c


def test_format_reveal_text():
    rnd = {"round_id": "R2", "y_star": 1.25, "predictions": [
        {"variant": "V1", "input_version": "measured", "mean": 0.5, "lo": -0.5, "hi": 1.5,
         "score": {"in_interval": True}},
        {"variant": "V2", "input_version": "prompt", "mean": 3.0, "lo": 2.0, "hi": 4.0, "score": {"in_interval": False}}]}
    text = format_reveal(rnd)
    assert "R2" in text and "+1.2" in text or "+1.3" in text
    assert "V1·实测" in text and "区间内" in text and "区间外" in text


def test_panel_builds_and_blocks_formal_and_missing_confirmation(root, monkeypatch):
    shown = []
    monkeypatch.setattr("tkinter.messagebox.showerror", lambda title, msg, **k: shown.append(msg))
    panel = make_panel(root)
    panel.settings_vars["mode"].set("formal")
    panel.settings_vars["reference_site"].set("左耳垂")
    panel.start("GAIT")                                       # 宿主「开始」按钮的调用方式
    assert shown and "确认" in shown[-1]                       # 先被「未勾选确认」拦住
    panel.confirmed_var.set(True)
    panel.understood_var.set(True)
    panel.start("GAIT")
    assert "冻结清单" in shown[-1]                             # 草案冻结 → 正式模式被拒绝
    assert panel.can_close() and panel.run_state["busy"] is False
    panel.close_panel()


def test_embedded_context_is_inherited_and_validated(root):
    panel = make_panel(root, context())
    assert panel.settings_vars["subject_id"].get() == "S77"
    assert str(panel.controls[0].cget("state")) == "disabled"       # 继承项锁定
    with pytest.raises(ValueError, match="布局"):
        ui.create_panel(root, context(mapping_id="nope"))
    with pytest.raises(ValueError, match="通道表"):
        ui.create_panel(root, context(channels=["A"] * 16))
    panel.close_panel()


def test_embedded_start_rejects_changed_or_simulated_host(root, monkeypatch):
    shown = []
    monkeypatch.setattr("tkinter.messagebox.showerror", lambda title, msg, **k: shown.append(msg))
    ctx = {"v": context()}
    panel = make_panel(root, ctx["v"], get_host_context=lambda: ctx["v"])
    panel.confirmed_var.set(True)
    panel.understood_var.set(True)
    ctx["v"] = context(wiring_confirmed=False)
    panel.start("GAIT")
    assert "佩戴与REF/RLD" in shown[-1]
    ctx["v"] = context(simulated=True)
    panel.start("GAIT")
    assert "真实设备" in shown[-1]
    ctx["v"] = context(subject_id="OTHER")
    panel.start("GAIT")
    assert "subject_id" in shown[-1]
    panel.close_panel()


def drive_ui(panel, log):
    """像人一样操作：确认 gate、填问卷、确认揭示。"""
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


def test_full_rehearsal_through_ui(root, tmp_path):
    panel = make_panel(root)
    panel.settings_vars["scope"].set("calibration_only")
    acquired = []
    panel.start_simulated(speed=400.0)
    assert panel.run_state["busy"] is True
    log = []
    assert pump(root, lambda: panel.run_state["last_result"] is not None, timeout=90, drive=drive_ui(panel, log))
    out = panel.run_state["last_result"]
    p = out["payload"]
    assert p["simulated_data"] is True and p["valid_for_analysis"] is False and p["aborted"] is False
    assert [r["round_id"] for r in p["rounds"]] == ["R1", "R2", "R3", "R4", "R5", "R6"]
    assert log.count("gate") == 6 and log.count("stai") == 12 and log.count("reveal") == 4
    assert (Path(out["folder"]) / "README_RESULT.txt").is_file()
    assert panel.can_close() and panel.close_panel()


def labels_in(widget):
    """递归取出控件树里所有 Label 文字（按显示顺序）。"""
    out = []
    for child in widget.winfo_children():
        if child.winfo_class() == "Label":
            out.append(child.cget("text"))
        out.extend(labels_in(child))
    return out


def test_stai_screen_shows_shuffled_order_in_pages_and_returns_answers_by_item_id(root):
    from eeg_expb_screens import ParticipantScreen
    scr = ParticipantScreen(root, on_confirm=lambda m: None, on_stop=lambda: None)
    got = {}
    order = proto.stai_item_order(11, "R2", "pre")
    scr.show_stai("pre", order, lambda answers: got.update(answers))
    root.update()
    texts = {i["id"]: i["text"] for i in proto.STAI_ITEMS}
    page1 = [t for t in labels_in(scr.body) if t[:1].isdigit() and ". " in t]
    assert page1 == [f"{k}. {texts[i]}" for k, i in enumerate(order[:10], 1)]       # 编号是呈现位置，文字按打乱顺序
    assert str(scr._submit.cget("state")) == "disabled" and scr._submit.cget("text") == "下一页"
    scr._answers[order[0]].set(2)
    scr._update_submit()
    assert str(scr._submit.cget("state")) == "disabled"                             # 本页没答完不能翻页
    for i in order[:10]:
        scr._answers[i].set(2)
    scr._update_submit()
    scr._submit.invoke()
    root.update()
    page2 = [t for t in labels_in(scr.body) if t[:1].isdigit() and ". " in t]
    assert page2 == [f"{k}. {texts[i]}" for k, i in enumerate(order[10:], 11)]
    assert scr._submit.cget("text") == "提交" and not got
    scr._do_submit()                                                                # 第 2 页没答完：不提交、不补默认值
    assert not got
    answers = sim.default_answers("post", {})
    scr.fill_stai_for_test(answers)
    assert got == answers and proto.score_stai(got)["total"] == 40
    with pytest.raises(ValueError):
        scr.show_stai("pre", order[:-1], lambda a: None)                            # 题序必须是完整的 20 题
    scr.win.destroy()


def test_makeup_dialog_through_ui_adds_redo_round_at_end_of_block(root, monkeypatch):
    orig, calls = sim.SimIO.play, {"n": 0}

    def flaky_play(self, track):
        if track["cell"] == "T1D1":
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("no device")
        orig(self, track)
    monkeypatch.setattr(sim.SimIO, "play", flaky_play)
    asked = []
    monkeypatch.setattr("tkinter.messagebox.askyesno", lambda title, text, **k: asked.append(text) or True)
    panel = make_panel(root)
    panel.settings_vars["scope"].set("calibration_only")
    panel.start_simulated(speed=400.0)
    log = []
    assert pump(root, lambda: panel.run_state["last_result"] is not None, timeout=120, drive=drive_ui(panel, log))
    p = panel.run_state["last_result"]["payload"]
    assert [r["round_id"] for r in p["rounds"]] == ["R1", "R2", "R3", "R4", "R5", "R6", "R2-M1"]
    assert len(asked) == 1 and "R2" in asked[0] and "同一首曲目" in asked[0] and "audio_play_failed" in asked[0]
    assert p["rounds"][1]["superseded_by"] == "R2-M1" and p["rounds"][-1]["invalid"] is False
    assert panel.close_panel()


def test_stop_during_rehearsal_saves_and_releases(root):
    panel = make_panel(root)
    panel.settings_vars["scope"].set("calibration_only")
    panel.start_simulated(speed=400.0)
    n = {"stai": 0}

    def step():
        st = panel.run_state
        scr = st["screen"]
        if st["gate"]:
            panel.approve_gate("test")
        elif scr and scr.exists() and scr._stai_cb:
            n["stai"] += 1
            if n["stai"] == 3:
                panel.stop()
            scr.fill_stai_for_test(sim.default_answers("pre", {}))
    assert pump(root, lambda: panel.run_state["last_result"] is not None, timeout=60, drive=step)
    p = panel.run_state["last_result"]["payload"]
    assert p["aborted"] is True and 1 <= len(p["rounds"]) <= 3
    assert panel.can_close()
    panel.close_panel()


def test_host_callbacks_order_for_real_start_failure(root, monkeypatch):
    """真实采集在设备不可用时：on_acquire → 失败 → on_release → 解除忙碌（平台不会被卡住）。"""
    calls = []

    def fake_run(*a, **k):
        raise RuntimeError("设备不可用（测试）")
    monkeypatch.setattr(ui.cap, "run_real_session", fake_run)
    monkeypatch.setattr("tkinter.messagebox.showerror", lambda *a, **k: None)
    panel = make_panel(root, context(), on_acquire=lambda: calls.append("acquire"),
                       on_release=lambda: calls.append("release"), on_busy=lambda b: calls.append(("busy", b)))
    panel.confirmed_var.set(True)
    panel.understood_var.set(True)
    panel.start("GAIT")
    assert pump(root, lambda: not panel.run_state["busy"], timeout=20)
    assert calls[:2] == [("busy", True), "acquire"] and "release" in calls and calls[-1] == ("busy", False)
    assert panel.can_close()
    panel.close_panel()


def test_preflight_reports_audio_and_freeze(root):
    panel = make_panel(root)
    assert panel.run_preflight() is True
    text = panel.notebook.nametowidget(panel.notebook.select()).winfo_children()[0].get("1.0", "end")
    assert "sha256 一致" in text and "冻结清单 0/16" in text
    panel.close_panel()
