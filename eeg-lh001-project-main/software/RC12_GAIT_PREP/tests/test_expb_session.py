"""实验B：EEG 特征 + 端到端会话（模拟 IO，演练时长）。模拟数据恒为 not valid。"""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
import eeg_expb_features as feat
import eeg_expb_protocol as proto
import eeg_expb_session as sess
import eeg_expb_sim as sim


@pytest.fixture(scope="module")
def docs():
    return proto.load_freeze_and_tracks()


def settings(**kw):
    s = dict(subject_id="S01", day_id="D01", reference_site="左耳垂", scope="full", mode="trial",
             listener_group="dev", eye_state="open", volume_pct=60, note="")
    s.update(kw)
    return s


def run(docs, io=None, **kw):
    freeze, tracks = docs
    io = io or sim.SimIO()
    s = sess.ExpBSession(freeze, tracks, settings(**kw), io, rehearsal=True, simulated=True)
    return s, io, s.run()


# ---------------- 特征
def synthetic_store(alpha_uv, theta_uv, seconds=20, drop=None):
    st = feat.FrameStore()
    t = 1_000_000
    end = t + seconds * 1_000_000
    while t < end:
        if not (drop and drop(t)):
            codes = []
            for ch in range(16):
                tt = (t + (ch % 8) * 500) / 1e6
                uv = alpha_uv * np.sin(2 * np.pi * 10 * tt) + theta_uv * np.sin(2 * np.pi * 6 * tt) + 100
                codes.append(int(round(uv * 12 * feat.FULL_SCALE / 2.5e6)))
            st.append(t, [i * 500 for i in range(8)], codes)
        t += sim.FRAME_INTERVAL_US
    return st


def test_theta_alpha_ratio_matches_known_amplitudes(docs):
    cfg = docs[0]["eeg"]
    st = synthetic_store(alpha_uv=20.0, theta_uv=10.0)
    ep = feat.compute_epochs(st, 2_000_000, 12_000_000, cfg)
    assert len(ep) == 5 and all(e["valid"] for e in ep)
    # 功率比 = (10/20)^2；log 比 ≈ ln(0.25)
    assert np.mean([e["theta_alpha"] for e in ep]) == pytest.approx(np.log(0.25), abs=0.08)
    assert ep[0]["active_channels"] == 16


def test_gap_makes_epoch_invalid_not_filled(docs):
    cfg = docs[0]["eeg"]
    st = synthetic_store(20.0, 10.0, drop=lambda t: 5_000_000 <= t < 5_100_000)
    ep = feat.compute_epochs(st, 2_000_000, 12_000_000, cfg)
    assert [e["valid"] for e in ep] == [True, False, True, True, True]
    assert ep[1]["reason"] == "frame_gap"


def test_clipped_channels_are_excluded_and_too_few_invalidates(docs):
    cfg = docs[0]["eeg"]
    st = feat.FrameStore()
    t = 1_000_000
    while t < 6_000_000:
        st.append(t, [i * 500 for i in range(8)], [8_388_000] * 16)       # 全部贴轨
        t += sim.FRAME_INTERVAL_US
    ep = feat.compute_epochs(st, 2_000_000, 4_000_000, cfg)
    assert ep and ep[0]["valid"] is False and ep[0]["reason"] == "too_few_active_channels"


def test_window_with_too_few_valid_epochs_is_invalid(docs):
    cfg = docs[0]["eeg"]
    epochs = [{"t_sec": 2.0 * i, "valid": i == 0, "theta_alpha": -1.0, "active_channels": 16, "reason": "x"} for i in range(15)]
    agg = feat.aggregate_window(epochs, [0, 30], cfg)
    assert agg["valid"] is False and agg["theta_alpha"] is None and agg["n_valid"] == 1


def test_frame_store_validates_shape():
    with pytest.raises(ValueError):
        feat.FrameStore().append(0, [0] * 8, [0] * 15)


# ---------------- 端到端
def test_full_simulated_session_flow_and_prospective_rules(docs):
    s, io, payload = run(docs)
    rounds = payload["rounds"]
    assert [r["round_id"] for r in rounds] == ["R1", "R2", "R3", "R4", "R5", "R6", "A1", "A2", "A3", "A4"]
    assert payload["simulated_data"] and payload["rehearsal"] and payload["valid_for_analysis"] is False
    assert payload["aborted"] is False and payload["error"] is None
    assert io.played == [r["file_id"] for r in rounds if r["kind"] == "music"]

    # 预测历史规则：校准轮 → 全部更早轮次；验收轮 → 仅校准轮
    r2 = rounds[1]
    assert r2["predictions"][0]["history_round_ids"] == []           # R1 静默只通过静默参照起作用
    r6 = rounds[5]
    assert r6["predictions"][0]["history_round_ids"] == ["R2", "R3", "R5"]
    a3 = rounds[8]
    assert a3["history_scope"] == "calibration_only"
    assert a3["predictions"][0]["history_round_ids"] == ["R2", "R3", "R5", "R6"]
    assert all(len(r["predictions"]) == 4 for r in rounds if r["kind"] == "music")
    assert all(not r["predictions"] for r in rounds if r["kind"] == "silence")

    # 事件顺序：每个音乐轮 prediction_issued 先于 stimulus_start、后于 baseline_end；scored 在 stai_post_submit 之后
    for r in (x for x in rounds if x["kind"] == "music"):
        evs = [e for e in io.events if e.get("round_id") == r["round_id"]]
        names = [e["type"] if e["type"] != "round_mark" else e["mark"] for e in evs]
        assert names.index("baseline_end") < names.index("prediction_issued") < names.index("stimulus_start")
        assert names.index("stai_post_submit") < names.index("prediction_scored")
        issued = next(e for e in evs if e["type"] == "prediction_issued")
        assert "y_star" not in issued and "y" not in issued             # 预测事件不含任何本轮标签
    assert io.locked and io.scored == [r["round_id"] for r in rounds]


def test_scoring_and_y_definition(docs):
    _, _, payload = run(docs)
    r = payload["rounds"][1]
    assert r["stai_pre"]["total"] == 50 and r["stai_post"]["total"] == 40     # 听后更放松（反向题已反转）
    assert r["y"] == 10
    assert r["y_star"] == pytest.approx(r["y"] - r["silence_ref"]["y"])
    p = r["predictions"][0]
    assert p["score"]["signed_error"] == pytest.approx(r["y_star"] - p["mean"])
    assert payload["summary"]["calibration"]["by_model"]["V1_measured"]["n"] >= 1


def test_eeg_z_is_computed_with_primary_window(docs):
    _, _, payload = run(docs)
    r = payload["rounds"][1]
    assert r["eeg"]["z_valid"] and r["eeg"]["z"] is not None
    assert r["eeg"]["primary"]["window"] == [2, 6]
    assert len(r["eeg"]["windows"]) == 4        # 主窗 + 3 个敏感性窗
    assert r["quality"]["stimulus"]["frames"] > 1000


def test_calibration_only_scope(docs):
    _, _, payload = run(docs, scope="calibration_only")
    assert len(payload["rounds"]) == 6


def test_skip_is_recorded_as_deviation(docs):
    io = sim.SimIO()
    io.skip_phases = {"rest"}
    _, _, payload = run(docs, io=io, scope="calibration_only")
    assert any("skipped:rest" in r["deviations"] for r in payload["rounds"])


@pytest.mark.parametrize("phase", ["induce", "pre_baseline", "stimulus"])
def test_skipping_core_phase_invalidates_round(docs, phase):
    """规定 §四：诱发未完成/基线或刺激窗被缩短 → 该轮失效，且不进主误差池。"""
    io = sim.SimIO()
    io.skip_phases = {phase}
    _, _, payload = run(docs, io=io, scope="calibration_only")
    assert all(r["invalid"] and f"skipped:{phase}" in r["deviations"] for r in payload["rounds"])
    assert all(v["n"] == 0 for v in payload["summary"]["calibration"]["by_model"].values())


# ---------------- 题序打乱
def test_questionnaire_order_is_shuffled_recorded_and_reproducible(docs):
    _, io, payload = run(docs, scope="calibration_only", stai_seed=5)
    assert payload["stai_seed"] == 5 and payload["stai_shuffled"] is True
    seen = []
    for r in payload["rounds"]:
        for kind in ("pre", "post"):
            order = r[f"stai_{kind}"]["item_order"]
            assert sorted(order) == list(range(1, 21)) and order != list(range(1, 21))
            assert order == proto.stai_item_order(5, r["round_id"], kind)       # 记录的就是复现得到的顺序
            seen.append(tuple(order))
    assert len(set(seen)) == len(seen)                                          # 12 次问卷顺序各不相同
    assert [o for _, _, o in io.stai_orders] == [list(t) for t in seen]         # 界面实际收到的顺序 = 保存的顺序
    assert any(e["type"] == "stai_presented" for e in io.events)


def test_shuffle_can_be_disabled_only_through_freeze_flag(docs):
    freeze, tracks = docs
    f = deepcopy(freeze)
    f["scale"]["shuffle_items"] = False
    io = sim.SimIO()
    payload = sess.ExpBSession(f, tracks, settings(scope="calibration_only"), io, rehearsal=True, simulated=True).run()
    assert payload["rounds"][0]["stai_pre"]["item_order"] == list(range(1, 21))


# ---------------- 补做
def fail_first_t1d1_play(io):
    """只让第一次播放 T1D1 失败（校准的 R2），验收的 A1 同为 T1D1 但应正常。"""
    orig, calls = io.play, {"n": 0}

    def play(track):
        if track["cell"] == "T1D1":
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("no device")
        orig(track)
    io.play = play


def test_makeup_redoes_invalid_round_at_end_of_block_and_supersedes_original(docs):
    io = sim.SimIO()
    fail_first_t1d1_play(io)
    io.makeup_chooser = lambda block, cands: [c["round_id"] for c in cands]
    _, _, payload = run(docs, io=io)
    ids = [r["round_id"] for r in payload["rounds"]]
    assert ids == ["R1", "R2", "R3", "R4", "R5", "R6", "R2-M1", "A1", "A2", "A3", "A4"]   # 补做排在校准末尾、验收之前
    assert io.makeup_offers == [("calibration", ["R2"])]                                   # 验收无失效轮，不再询问
    by = {r["round_id"]: r for r in payload["rounds"]}
    assert by["R2"]["invalid"] and by["R2"]["superseded_by"] == "R2-M1"
    redo = by["R2-M1"]
    assert redo["makeup_of"] == "R2" and redo["attempt"] == 2 and not redo["invalid"]
    assert redo["file_id"] == by["R2"]["file_id"] and redo["cell"] == "T1D1"               # 同条件同曲目
    assert [r["order"] for r in payload["rounds"]] == list(range(1, 12))                   # 序号按实际先后连续
    assert redo["history_scope"] == "makeup_all_earlier_in_time"
    hist = redo["predictions"][0]["history_round_ids"]
    assert "R3" in hist and "R2" not in hist and "R2-M1" not in hist                        # 只用时间上更早且有效的轮
    a1_hist = by["A1"]["predictions"][0]["history_round_ids"]
    assert "R2-M1" in a1_hist and "R2" not in a1_hist                                       # 验收历史只含校准且不含被取代的原轮
    assert all(a.startswith("R") for a in a1_hist)
    errs = payload["summary"]["calibration"]["by_model"]["V1_measured"]
    assert errs["n"] == 4                                                                   # R3 R5 R6 + R2-M1；失效的 R2 不计
    assert any(e["type"] == "makeup_decision" and e["chosen"] == ["R2"] for e in io.events)


def test_declining_makeup_leaves_round_invalid_and_data_not_main_analysis(docs):
    io = sim.SimIO()
    fail_first_t1d1_play(io)
    s, _, payload = run(docs, io=io, scope="calibration_only")                              # 默认不补做
    assert [r["round_id"] for r in payload["rounds"]] == ["R1", "R2", "R3", "R4", "R5", "R6"]
    assert io.makeup_offers == [("calibration", ["R2"])]
    assert payload["rounds"][1]["invalid"] and payload["rounds"][1]["superseded_by"] is None
    s.settings["mode"] = "formal"
    s.rehearsal = s.simulated = False
    assert s.payload()["valid_for_analysis"] is False


def test_makeup_is_limited_by_max_attempts(docs):
    io = sim.SimIO()
    orig = io.play

    def always_fail(track):
        if track["cell"] == "T1D1":
            raise OSError("no device")
        orig(track)
    io.play = always_fail
    io.makeup_chooser = lambda block, cands: [c["round_id"] for c in cands]
    _, _, payload = run(docs, io=io)
    ids = [r["round_id"] for r in payload["rounds"]]
    assert ids == ["R1", "R2", "R3", "R4", "R5", "R6", "R2-M1", "A1", "A2", "A3", "A4", "A1-M1"]
    assert io.makeup_offers == [("calibration", ["R2"]), ("acceptance", ["A1"])]            # 每轮只补做 1 次（冻结上限）
    assert all(r["superseded_by"] is None for r in payload["rounds"])                        # 补做也失败，没人被取代


def test_makeup_disabled_by_freeze_never_asks(docs):
    freeze, tracks = docs
    f = deepcopy(freeze)
    f["makeup"]["enabled"] = False
    io = sim.SimIO()
    fail_first_t1d1_play(io)
    sess.ExpBSession(f, tracks, settings(scope="calibration_only"), io, rehearsal=True, simulated=True).run()
    assert io.makeup_offers == []


def test_makeup_rejects_unknown_round_chosen_by_ui(docs):
    io = sim.SimIO()
    fail_first_t1d1_play(io)
    io.makeup_chooser = lambda block, cands: ["R6"]                                          # R6 并没有失效
    freeze, tracks = docs
    s = sess.ExpBSession(freeze, tracks, settings(scope="calibration_only"), io, rehearsal=True, simulated=True)
    with pytest.raises(ValueError, match="不可补做"):
        s.run()
    assert s.aborted and len(s.completed) == 6                                               # 已完成的轮次保留


def test_eeg_unusable_round_is_redo_candidate_only_if_policy_says_so(docs):
    freeze, tracks = docs
    s = sess.ExpBSession(freeze, tracks, settings(), sim.SimIO(), rehearsal=True, simulated=True)
    rnd = {"round_id": "R3", "invalid": False, "eeg": {"z_valid": False}}
    assert s._needs_redo(rnd) == "eeg_unusable"
    s.freeze["makeup"]["redo_when_eeg_unusable"] = False
    assert s._needs_redo(rnd) is None
    assert s._needs_redo({"round_id": "R3", "invalid": True, "invalid_reason": "audio_play_failed: x",
                          "eeg": {"z_valid": True}}).startswith("audio_play_failed")


def test_superseded_invalid_round_does_not_block_main_analysis(docs):
    freeze, tracks = docs
    s = sess.ExpBSession(freeze, tracks, settings(), sim.SimIO(), rehearsal=False, simulated=False)
    s.settings["mode"] = "formal"
    s.completed = [{"round_id": "R2", "block": "calibration", "invalid": True, "superseded_by": "R2-M1", "predictions": []},
                   {"round_id": "R2-M1", "block": "calibration", "invalid": False, "superseded_by": None, "predictions": []}]
    assert s.payload()["valid_for_analysis"] is True


def test_fixed_durations_cannot_be_changed_silently(docs):
    freeze, tracks = docs
    bad = deepcopy(freeze)
    bad["durations_sec"]["induce"] = 120
    assert any("induce" in e for e in proto.validate_freeze(bad, tracks))


def test_formal_data_with_invalid_round_is_not_main_analysis(docs):
    """规定 §十一：有失效轮的听者只进敏感性分析。"""
    freeze, tracks = docs
    s = sess.ExpBSession(freeze, tracks, settings(), sim.SimIO(), rehearsal=False, simulated=False)
    s.settings["mode"] = "formal"
    assert s.payload()["valid_for_analysis"] is True       # 无失效轮时正式+真实设备=有效
    s.completed = [{"round_id": "R1", "block": "calibration", "invalid": True, "predictions": []}]
    p = s.payload()
    assert p["valid_for_analysis"] is False and "敏感性" in p["validity_note"]


def test_stop_midway_keeps_completed_rounds(docs):
    io = sim.SimIO()
    freeze, tracks = docs
    session = sess.ExpBSession(freeze, tracks, settings(), io, rehearsal=True, simulated=True)
    original = io.wait_until
    seen = {"n": 0}

    def wait(target, phase):
        if phase == "stimulus":
            seen["n"] += 1
            if seen["n"] == 2:                 # R1(静默)与 R2 都有 stimulus 阶段；在 R2 的刺激阶段停止
                raise InterruptedError("stop")
        return original(target, phase)
    io.wait_until = wait
    payload = session.run()
    assert payload["aborted"] is True
    assert [r["round_id"] for r in payload["rounds"]][:2] == ["R1", "R2"]
    assert payload["rounds"][0].get("aborted") is None and payload["rounds"][1]["aborted"] is True
    assert payload["valid_for_analysis"] is False


def test_audio_failure_marks_round_invalid_but_continues(docs):
    io = sim.SimIO()
    orig = io.play

    def bad_play(track):
        if track["cell"] == "T1D1":
            raise OSError("no device")
        orig(track)
    io.play = bad_play
    _, _, payload = run(docs, io=io, scope="calibration_only")
    r2 = payload["rounds"][1]
    assert r2["invalid"] and "audio_play_failed" in r2["deviations"]
    assert len(payload["rounds"]) == 6


def test_incomplete_questionnaire_is_reasked(docs):
    calls = {"n": 0}

    def answerer(kind, rnd):
        calls["n"] += 1
        return {1: 3} if calls["n"] == 1 else sim.default_answers(kind, rnd)     # 第一次只答 1 题 → 必须重答
    _, io, payload = run(docs, io=sim.SimIO(answerer=answerer), scope="calibration_only")
    assert any("未答完整" in t for _, t in io.logs)
    assert payload["rounds"][0]["stai_pre"]["total"] is not None


def test_payload_marks_formal_valid_only_with_real_formal(docs):
    freeze, tracks = docs
    s = sess.ExpBSession(freeze, tracks, settings(), sim.SimIO(), rehearsal=False, simulated=False)
    p = s.payload()
    assert p["valid_for_analysis"] is False                # mode=trial
    bad = deepcopy(freeze)
    bad["calibration_sequence"][0]["kind"] = "music"
    with pytest.raises(ValueError):
        sess.ExpBSession(bad, tracks, settings(), sim.SimIO(), rehearsal=True, simulated=True)
