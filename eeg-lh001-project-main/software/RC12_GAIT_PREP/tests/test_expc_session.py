"""实验C 端到端会话引擎测试（SimIO + 演练时长）：C0现场/导入、C1拉丁方、C2隔离、耗尽、补做。"""
from copy import deepcopy
from pathlib import Path
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
import eeg_expb_protocol as expb_proto
import eeg_expb_session as expb_sess
import eeg_expb_sim as expb_sim
import eeg_expc_handoff as handoff_mod
import eeg_expc_protocol as proto
import eeg_expc_session as sess
import eeg_expc_sim as sim


@pytest.fixture(scope="module")
def docs():
    return proto.load_freeze_and_tracks()


def settings(**kw):
    s = {
        "subject_id": "S01", "day_id": "2026-12-01", "reference_site": "左耳垂",
        "stage_scope": "c0_c1", "c0_source": "onsite", "handoff_path": "",
        "mode": "trial", "listener_group": "dev", "eye_state": "open",
        "c1_latin_index": "auto", "c2_order_index": "auto", "volume_pct": 60, "note": "",
    }
    s.update(kw)
    return s


def make_augmented_tracks(tracks_doc, copies_per_cell=12):
    """构造仅用于端到端全流程测试的合成充足曲库（check_audio_bytes=False 时使用）。"""
    out = deepcopy(tracks_doc)
    existing = out["tracks"]
    extra = []
    for cell in proto.CELLS:
        tpl = deepcopy(next(t for t in existing if t["cell"] == cell))
        for k in range(1, copies_per_cell + 1):
            t = deepcopy(tpl)
            t["file_id"] = f"Msynth_{cell}_s9{k:03d}_test_D{cell[-1]}"
            t["seed"] = 9000 + k
            t["expb_role"] = None
            extra.append(t)
    out["tracks"] = existing + extra
    return out


def test_onsite_c0_c1_flow_event_order_and_unseen_distinct_tracks(docs):
    freeze, tracks = docs
    io = sim.SimIO()
    payload = sess.ExpCSession(
        freeze, tracks, settings(c1_latin_index="1"), io, rehearsal=True, simulated=True,
    ).run()
    rounds = payload["rounds"]
    assert payload["c1_order"] == ["V1", "V2", "V0"]
    assert [r["round_id"] for r in rounds] == [
        "C0_R1", "C0_R2", "C0_R3", "C0_R4", "C0_R5", "C0_R6", "C1_S1", "C1_V1", "C1_V2", "C1_V0",
    ]
    assert payload["simulated_data"] is True and payload["valid_for_analysis"] is False

    # C1 三版即使选相同条件格也必须播放彼此不同、且未在 C0 听过的新曲/母版
    c0_fids = {r["file_id"] for r in rounds if r["stage"] == "C0" and r["kind"] == "music"}
    c1_music = [r for r in rounds if r["stage"] == "C1" and r["kind"] == "music"]
    c1_fids = [r["file_id"] for r in c1_music]
    assert len(set(c1_fids)) == 3 and not (set(c1_fids) & c0_fids)
    assert len({proto.master_id(fid) for fid in c1_fids}) == 3

    # 刺激前写 decision_locked（不含 y/y_star），听后问卷提交后才写 decision_scored
    for r in c1_music:
        if r["arm"] == "V0":
            assert r["decision"]["history_round_ids"] == []
        else:
            assert r["decision"]["history_round_ids"] == ["C0_R2", "C0_R3", "C0_R5", "C0_R6"]
        evs = [e for e in io.events if e.get("round_id") == r["round_id"]]
        names = [e["type"] if e["type"] != "round_mark" else e["mark"] for e in evs]
        assert names.index("baseline_end") < names.index("decision_locked") < names.index("stimulus_start")
        assert names.index("stai_post_submit") < names.index("decision_scored")
        locked = next(e for e in evs if e["type"] == "decision_locked")
        assert "y_star" not in locked and "y" not in locked


def test_import_expb_handoff_runs_c1_and_excludes_expb_acceptance_tracks(tmp_path, docs):
    expb_f, expb_t = expb_proto.load_freeze_and_tracks()
    expb_s = {
        "subject_id": "S21", "day_id": "2026-12-01", "reference_site": "左耳垂",
        "scope": "full", "mode": "trial", "listener_group": "dev", "eye_state": "open", "volume_pct": 60,
    }
    expb_payload = expb_sess.ExpBSession(expb_f, expb_t, expb_s, expb_sim.SimIO(), rehearsal=True, simulated=True).run()
    expb_dir = tmp_path / "expb_res"
    expb_dir.mkdir()
    (expb_dir / "session.json").write_text(json.dumps(expb_payload, ensure_ascii=False), encoding="utf-8")
    exp_res = handoff_mod.export_expb_handoff(expb_dir)
    handoff = handoff_mod.import_expb_handoff(
        exp_res["manifest_path"], expected_subject_id="S21", expected_listener_group="dev", mode="trial",
    )

    freeze, tracks = docs
    io = sim.SimIO()
    payload = sess.ExpCSession(
        freeze, tracks, settings(subject_id="S21", c0_source="import_expb", handoff_path=exp_res["manifest_path"]),
        io, handoff=handoff, rehearsal=True, simulated=True,
    ).run()
    assert [r["round_id"] for r in payload["rounds"]][:6] == ["C0_R1", "C0_R2", "C0_R3", "C0_R4", "C0_R5", "C0_R6"]
    assert all(r["imported_from_expb"] for r in payload["rounds"][:6])
    expb_heard = set(handoff["excluded_heard_file_ids"])
    c1_fids = {r["file_id"] for r in payload["rounds"] if r["stage"] == "C1" and r["kind"] == "music"}
    assert not (c1_fids & expb_heard)
    assert payload["summary"]["c1"]["delta_10_y_star"] is not None
    assert payload["summary"]["c1"]["delta_21_y_star"] is not None


def test_full_c0_c1_c2_isolated_arms_end_to_end(docs):
    freeze, tracks = docs
    aug_tracks = make_augmented_tracks(tracks, copies_per_cell=12)
    io = sim.SimIO()
    payload = sess.ExpCSession(
        freeze, aug_tracks, settings(stage_scope="full", c2_order_index="0"),
        io, rehearsal=True, simulated=True, check_audio_bytes=False,
    ).run()
    ids = [r["round_id"] for r in payload["rounds"]]
    assert ids == [
        "C0_R1", "C0_R2", "C0_R3", "C0_R4", "C0_R5", "C0_R6",
        "C1_S1", "C1_V0", "C1_V1", "C1_V2",
        "C2_S1", "C2_V1_E1", "C2_V1_E2", "C2_V1_EVAL", "C2_V2_E1", "C2_V2_E2", "C2_V2_EVAL",
    ]
    by = {r["round_id"]: r for r in payload["rounds"]}
    # C2 两臂完全隔离：V2 探索/验收历史不得含任何 C2_V1 轮次
    assert by["C2_V1_EVAL"]["decision"]["history_round_ids"] == ["C0_R2", "C0_R3", "C0_R5", "C0_R6", "C2_V1_E1", "C2_V1_E2"]
    assert by["C2_V2_EVAL"]["decision"]["history_round_ids"] == ["C0_R2", "C0_R3", "C0_R5", "C0_R6", "C2_V2_E1", "C2_V2_E2"]
    assert by["C2_V1_E1"]["decision"]["kappa"] == freeze["policy"]["kappa"]
    assert by["C2_V1_EVAL"]["decision"]["kappa"] == 0.0
    assert payload["summary"]["c2"]["delta_21_y_star"] is not None


def test_pool_exhaustion_in_trial_never_plays_unverified_audio(docs):
    freeze, tracks = docs
    # 所有非 T1D1 设为不可实现，迫使 V0/V1/V2 全选 T1D1，测试第 6 次请求时优雅耗尽拒绝播放
    f = deepcopy(freeze)
    f["feasible_cells"] = ["T1D1"]
    f["unachievable_cells"] = ["T1D2", "T2D1", "T2D2"]
    io = sim.SimIO()
    payload = sess.ExpCSession(
        f, tracks, settings(stage_scope="full"), io, rehearsal=True, simulated=True,
    ).run()
    failed = [r for r in payload["rounds"] if r.get("generation_failed")]
    assert len(failed) >= 1
    assert all(r["generation_fail_reason"] == "track_pool_exhausted" for r in failed)
    assert all(r["invalid"] and r["file_id"] is None and r["track"] is None for r in failed)
    assert payload["valid_for_analysis"] is False


def test_makeup_reuses_decision_and_supersedes_without_leaking(docs):
    freeze, tracks = docs
    io = sim.SimIO()
    orig_play, state = io.play, {"n": 0}

    def fail_c1_first(track):
        state["n"] += 1
        if state["n"] == 5:   # C0 有 4 首，第 5 首是 C1 第 1 个音乐轮
            raise OSError("audio glitch")
        orig_play(track)

    io.play = fail_c1_first
    io.makeup_chooser = lambda block, cands: [c["round_id"] for c in cands]
    payload = sess.ExpCSession(
        freeze, tracks, settings(c1_latin_index="0"), io, rehearsal=True, simulated=True,
    ).run()
    ids = [r["round_id"] for r in payload["rounds"]]
    assert ids[-1] == "C1_V0-M1"
    by = {r["round_id"]: r for r in payload["rounds"]}
    assert by["C1_V0"]["invalid"] and by["C1_V0"]["superseded_by"] == "C1_V0-M1"
    assert by["C1_V0-M1"]["file_id"] == by["C1_V0"]["file_id"]
    assert by["C1_V0-M1"]["selected_cell"] == by["C1_V0"]["selected_cell"]


def test_skipped_core_phase_invalidates_formal_session(docs):
    freeze, tracks = docs
    io = sim.SimIO()
    io.skip_phases = {"stimulus"}
    s = sess.ExpCSession(freeze, tracks, settings(), io, rehearsal=False, simulated=False)
    s.settings["mode"] = "formal"
    payload = s.run()
    assert all(r["invalid"] for r in payload["rounds"])
    assert payload["valid_for_analysis"] is False
