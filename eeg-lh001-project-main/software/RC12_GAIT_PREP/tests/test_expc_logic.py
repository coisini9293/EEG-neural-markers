"""实验C 纯逻辑测试：冻结校验 / 实验A核验网关 / 实验B→C交接防泄漏 / 闭环选曲与C2严格隔离。"""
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
import eeg_expc_policy as policy_mod
import eeg_expc_protocol as proto
import eeg_expc_verify as verify_mod


@pytest.fixture(scope="module")
def docs():
    return proto.load_freeze_and_tracks()


def base_settings(**kw):
    s = {
        "subject_id": "S01", "day_id": "2026-12-01", "reference_site": "左耳垂",
        "stage_scope": "c0_c1", "c0_source": "onsite", "handoff_path": "",
        "mode": "trial", "listener_group": "dev", "eye_state": "open",
        "c1_latin_index": "auto", "c2_order_index": "auto", "volume_pct": 60, "note": "",
    }
    s.update(kw)
    return s


def make_frozen(freeze):
    done = deepcopy(freeze)
    for item in done["checklist"]:
        item["frozen"] = True
    done.update(status="FROZEN", frozen_by="PI", frozen_at="2026-12-02")
    return done


# ---------------- 协议与冻结清单门控
def test_shipped_freeze_and_tracks_are_consistent(docs):
    freeze, tracks = docs
    assert proto.validate_freeze(freeze, tracks) == []
    assert len(tracks["tracks"]) == 27
    st = proto.freeze_status(freeze)
    assert st["complete"] is False and st["frozen"] == 0 and st["total"] == 11


def test_formal_mode_gates_freeze_pilot_shuffle_and_pool_shortfall(docs):
    freeze, tracks = docs
    with pytest.raises(ValueError, match="冻结清单"):
        proto.validate_settings(base_settings(mode="formal"), freeze, tracks)

    frozen = make_frozen(freeze)
    assert proto.validate_settings(base_settings(mode="formal", stage_scope="c0_c1"), frozen, tracks)["mode"] == "formal"

    with pytest.raises(ValueError, match="预试听者"):
        proto.validate_settings(base_settings(mode="formal", listener_group="pilot"), frozen, tracks)

    no_shuf = deepcopy(frozen)
    no_shuf["scale"]["shuffle_items"] = False
    with pytest.raises(ValueError, match="打乱"):
        proto.validate_settings(base_settings(mode="formal"), no_shuf, tracks)

    # 现有 27 首曲库在完整 C0+C1+C2 最坏同格需求（9 首/格）下，T1D1/T1D2 缺曲 → 正式模式必须拒绝
    with pytest.raises(ValueError, match="缺曲"):
        proto.validate_settings(base_settings(mode="formal", stage_scope="full"), frozen, tracks)


def test_fixed_constants_cannot_be_altered(docs):
    freeze, tracks = docs
    for mut, kw in (
        (lambda f: f["durations_sec"].update(induce=120), "induce"),
        (lambda f: f["durations_sec"].update(stimulus=45), "stimulus"),
        (lambda f: f["backend_and_verify"].update(selected_backend="suno-v5"), "acestep"),
        (lambda f: f["c2_config"].update(isolated_arms=False), "isolated_arms"),
        (lambda f: f["policy"].update(decision_input_version="prompt"), "measured"),
    ):
        bad = deepcopy(freeze)
        mut(bad)
        errs = proto.validate_freeze(bad, tracks)
        assert any(kw in e for e in errs), (kw, errs)


def test_stai_shuffle_differs_from_expb_domain_and_is_reproducible():
    a = proto.stai_item_order(99, "C1_V1", "pre")
    b = expb_proto.stai_item_order(99, "C1_V1", "pre")
    assert sorted(a) == list(range(1, 21))
    assert a == proto.stai_item_order(99, "C1_V1", "pre")
    assert a != b
    assert a != proto.stai_item_order(99, "C1_V1", "post")


# ---------------- 实验A 核验与离线曲池后端
def test_verify_track_candidate_enforces_all_expa_rules(docs):
    freeze, tracks = docs
    t0 = deepcopy(next(t for t in tracks["tracks"] if t["cell"] == "T1D1"))
    assert verify_mod.verify_track_candidate(t0, "T1D1", freeze, check_audio_bytes=True)["pass"] is True

    d_boundary = freeze["backend_and_verify"]["d_boxes"]["D1"][1]
    cases = [
        (lambda t: t["measured"].update(duration_sec=58.0), "duration_out_of_range"),
        (lambda t: t.update(tempo_half_double_flag=True), "half_or_double_time"),
        (lambda t: t["measured"].update(bpm=70.0), "bpm_out_of_band"),
        (lambda t: t["measured"].update(p90_p10=d_boundary), "d_out_of_band"),   # 边界互斥
        (lambda t: t["measured"].update(lufs=-18.0), "lufs_out_of_band"),
        (lambda t: t["human_check"].update(vocal="fail"), "vocal_or_speech"),
        (lambda t: t["human_check"].update(instrumentation="fail"), "instrumentation_out_of_list"),
        (lambda t: t.update(spliced_or_looped=True), "splice_or_loop"),
        (lambda t: t.update(backend="other_model"), "generation_error"),
    ]
    for mutate, expected in cases:
        bad = deepcopy(t0)
        mutate(bad)
        res = verify_mod.verify_track_candidate(bad, "T1D1", freeze, check_audio_bytes=False)
        assert res["pass"] is False and res["fail_reason"] == expected


def test_acquire_track_excludes_heard_tracks_and_refuses_when_exhausted(docs):
    freeze, tracks = docs
    t1d1 = [t for t in tracks["tracks"] if t["cell"] == "T1D1"]
    heard_fids = [t["file_id"] for t in t1d1[:-1]]
    acq = verify_mod.acquire_track("T1D1", tracks, freeze, heard_file_ids=heard_fids, check_audio_bytes=True)
    assert acq["ok"] is True and acq["track"]["file_id"] == t1d1[-1]["file_id"]
    # 全部已听后必须明确失败（track_pool_exhausted），绝不编造或复用
    empty = verify_mod.acquire_track(
        "T1D1", tracks, freeze, heard_file_ids=[t["file_id"] for t in t1d1], check_audio_bytes=True,
    )
    assert empty["ok"] is False and empty["pool_exhausted"] is True and empty["fail_reason"] == "track_pool_exhausted"


# ---------------- 实验B → 实验C 冻结交接（防验收标签泄漏）
def test_handoff_export_strips_acceptance_and_blocks_tampering(tmp_path, docs):
    expb_f, expb_t = expb_proto.load_freeze_and_tracks()
    expb_s = {"subject_id": "S88", "day_id": "2026-12-01", "reference_site": "左耳垂",
              "scope": "full", "mode": "trial", "listener_group": "dev", "eye_state": "open", "volume_pct": 60}
    expb_payload = expb_sess.ExpBSession(expb_f, expb_t, expb_s, expb_sim.SimIO(), rehearsal=True, simulated=True).run()
    expb_dir = tmp_path / "expb_res"
    expb_dir.mkdir()
    (expb_dir / "session.json").write_text(json.dumps(expb_payload, ensure_ascii=False), encoding="utf-8")

    # 禁止直接导入含验收标签的 session.json
    with pytest.raises(ValueError, match="不能直接导入"):
        handoff_mod.import_expb_handoff(expb_dir / "session.json")

    exported = handoff_mod.export_expb_handoff(expb_dir)
    pkg = json.loads(Path(exported["package_path"]).read_text(encoding="utf-8"))
    assert len(pkg["c0_rounds"]) == 6
    assert all(r["expb_block"] == "calibration" for r in pkg["c0_rounds"])
    # 实验B 验收曲目文件ID保留用于避重，但绝不含任何验收得分或标签
    assert len(pkg["excluded_heard_file_ids"]) == 8

    imported = handoff_mod.import_expb_handoff(
        exported["manifest_path"], expected_subject_id="S88", expected_listener_group="dev", mode="trial",
    )
    assert imported["valid_for_formal"] is False
    with pytest.raises(ValueError, match="正式模式拒绝"):
        handoff_mod.import_expb_handoff(exported["manifest_path"], mode="formal")
    with pytest.raises(ValueError, match="分层"):
        handoff_mod.import_expb_handoff(exported["manifest_path"], expected_listener_group="test", mode="trial")
    with pytest.raises(ValueError, match="受试者编号"):
        handoff_mod.import_expb_handoff(exported["manifest_path"], expected_subject_id="S99", mode="trial")

    # 篡改文件必定触发哈希校验失败
    pkg_p = Path(exported["package_path"])
    tampered = deepcopy(pkg)
    tampered["note_leak"] = "tampered"
    pkg_p.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="哈希校验失败"):
        handoff_mod.import_expb_handoff(exported["manifest_path"], mode="trial")

    # 即使重算哈希，一旦含验收标签键也必须被递归扫描拦截
    tampered2 = {k: v for k, v in pkg.items() if k != "payload_sha256"}
    tampered2["acceptance_labels"] = {"A1": 9.9}
    from eeg_expb_model import hash_object
    tampered2["payload_sha256"] = hash_object(tampered2)
    pkg_p.write_text(json.dumps(tampered2, ensure_ascii=False), encoding="utf-8")
    import hashlib
    man = json.loads(Path(exported["manifest_path"]).read_text(encoding="utf-8"))
    man["files"]["handoff_package.json"] = hashlib.sha256(pkg_p.read_bytes()).hexdigest()
    man["payload_sha256"] = tampered2["payload_sha256"]
    Path(exported["manifest_path"]).write_text(json.dumps(man, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="验收库标签"):
        handoff_mod.import_expb_handoff(exported["manifest_path"], mode="trial")


# ---------------- 闭环选曲、探索 vs 验收、严格隔离
def _fake_round(order, rid, stage, arm, cell, y_val, z_val, bpm=60.0, p90=10.0, pre=50.0):
    return {
        "order": order, "round_id": rid, "stage": stage, "arm": arm, "kind": "music", "cell": cell,
        "selected_cell": cell, "invalid": False, "superseded_by": None,
        "stai_pre": {"total": pre}, "stai_post": {"total": pre - y_val},
        "eeg": {"z": z_val, "z_valid": z_val is not None, "quality_weight": 1.0 if z_val is not None else 0.0},
        "track": {
            "tempo_half_double_flag": False,
            "measured": {"bpm": bpm, "p90_p10": p90},
            "prompt": {"target_bpm": 60 if cell[:2] == "T1" else 80, "target_d_nominal": 12.0 if cell[2:] == "D1" else 23.0},
        },
    }


def test_c1_and_c2_strict_isolation_and_ucb_rules(docs):
    freeze, _ = docs
    sil = {"y": 0.0, "z": 0.0, "flags": []}
    c0 = [
        _fake_round(2, "C0_R2", "C0", None, "T1D1", 10.0, 0.5, 59.5, 8.5),
        _fake_round(3, "C0_R3", "C0", None, "T1D2", 6.0, 0.1, 60.1, 21.5),
        _fake_round(5, "C0_R5", "C0", None, "T2D1", 4.0, -0.2, 80.2, 8.7),
        _fake_round(6, "C0_R6", "C0", None, "T2D2", 2.0, -0.4, 80.5, 20.9),
    ]
    c1_v0 = _fake_round(8, "C1_V0", "C1", "V0", "T1D1", 99.0, 9.9, 59.5, 8.5)
    c2_v1 = _fake_round(12, "C2_V1_E1", "C2", "V1", "T2D2", -80.0, -5.0, 80.5, 20.9)
    c2_v2 = _fake_round(15, "C2_V2_E1", "C2", "V2", "T1D2", 80.0, 5.0, 60.1, 21.5)

    # C1 必须忽略已发生的 C1 轮次
    d_c1_a = policy_mod.decide_next_cell(
        freeze, arm="V1", stage="C1", stage_role="c1_frozen_eval",
        all_rounds=c0, silence_ref=sil, pre_score=50.0, candidate_order=9, round_id="C1_V1",
    )
    d_c1_b = policy_mod.decide_next_cell(
        freeze, arm="V1", stage="C1", stage_role="c1_frozen_eval",
        all_rounds=c0 + [c1_v0], silence_ref=sil, pre_score=50.0, candidate_order=9, round_id="C1_V1",
    )
    assert d_c1_a["snapshot_hash"] == d_c1_b["snapshot_hash"]
    assert d_c1_a["kappa"] == 0.0
    assert d_c1_a["ablation_used_for_decision"] is False and len(d_c1_a["ablation_prompt_candidates"]) == 4

    # C2：改变 V1 的探索轮次绝不影响 V2 的选曲
    d_v2_a = policy_mod.decide_next_cell(
        freeze, arm="V2", stage="C2", stage_role="explore",
        all_rounds=c0 + [c1_v0], silence_ref=sil, pre_score=50.0, candidate_order=15, round_id="C2_V2_E1",
    )
    d_v2_b = policy_mod.decide_next_cell(
        freeze, arm="V2", stage="C2", stage_role="explore",
        all_rounds=c0 + [c1_v0, c2_v1], silence_ref=sil, pre_score=50.0, candidate_order=15, round_id="C2_V2_E1",
    )
    assert d_v2_a["snapshot_hash"] == d_v2_b["snapshot_hash"] and d_v2_a["kappa"] == freeze["policy"]["kappa"]

    # 直接传入对方臂轮次给 assert_history_isolation 必须抛出异常
    with pytest.raises(ValueError, match="隔离违规"):
        policy_mod.assert_history_isolation(c0 + [c2_v1], "C2", "V2")
    with pytest.raises(ValueError, match="隔离违规"):
        policy_mod.assert_history_isolation(c0 + [c2_v2], "C1", "V1")


def test_unachievable_cell_never_selected(docs):
    freeze, _ = docs
    f = deepcopy(freeze)
    f["unachievable_cells"] = ["T1D1"]
    f["policy"]["v0_default_cell"] = "T1D2"
    d = policy_mod.decide_next_cell(
        f, arm="V1", stage="C1", stage_role="c1_frozen_eval",
        all_rounds=[], silence_ref={"y": 0.0, "z": 0.0, "flags": []},
        pre_score=50.0, candidate_order=8, round_id="C1_V1",
    )
    assert d["selected_cell"] != "T1D1"
    assert next(c for c in d["candidates"] if c["cell"] == "T1D1")["feasible"] is False
