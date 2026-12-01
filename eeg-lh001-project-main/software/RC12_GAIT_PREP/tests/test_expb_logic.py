"""实验B 纯逻辑测试：协议校验 / STAI-S / 静默校正 / 贝叶斯模型 / 前瞻约束。"""
from copy import deepcopy
from pathlib import Path
import math
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
import eeg_expb_model as model_mod
import eeg_expb_observations as obs
import eeg_expb_protocol as proto


@pytest.fixture(scope="module")
def docs():
    return proto.load_freeze_and_tracks()


def base_settings(**kw):
    s = dict(subject_id="S01", day_id="D01", reference_site="左耳垂", scope="full", mode="trial",
             listener_group="dev", eye_state="open", volume_pct=60, note="")
    s.update(kw)
    return s


# ---------------- STAI-S（20 题）
REVERSE_IDS = {1, 2, 5, 8, 10, 11, 15, 16, 19, 20}


def stai_answers(reverse_value: int, normal_value: int) -> dict[int, int]:
    return {i["id"]: reverse_value if i["id"] in REVERSE_IDS else normal_value for i in proto.STAI_ITEMS}


def test_stai_s_has_20_items_with_standard_reverse_items():
    assert [i["id"] for i in proto.STAI_ITEMS] == list(range(1, 21))
    assert {i["id"] for i in proto.STAI_ITEMS if i["reverse"]} == REVERSE_IDS
    assert len({i["text"] for i in proto.STAI_ITEMS}) == 20
    assert [v for v, _ in proto.LIKERT_LABELS] == [1, 2, 3, 4]


def test_stai_reverse_scoring_range():
    low = proto.score_stai(stai_answers(4, 1))          # 最不焦虑：平静类全选 4、焦虑类全选 1
    high = proto.score_stai(stai_answers(1, 4))
    assert (low["total"], high["total"]) == (20, 80)
    assert proto.score_stai(stai_answers(2, 2))["total"] == 50


def test_stai_scores_by_standard_item_id_regardless_of_presentation_order():
    ans = {i: ((i * 7) % 4) + 1 for i in range(1, 21)}
    expected = proto.score_stai(ans)["total"]
    shuffled = dict(reversed(list(ans.items())))        # 答案字典顺序打乱不影响计分
    assert proto.score_stai(shuffled)["total"] == expected


@pytest.mark.parametrize("mutate", [lambda a: a.pop(20), lambda a: a.update({7: 5}), lambda a: a.update({7: 0}),
                                    lambda a: a.update({7: True}), lambda a: a.update({7: 2.5}), lambda a: a.clear()])
def test_stai_incomplete_or_invalid_is_not_scored(mutate):
    ans = stai_answers(2, 2)
    mutate(ans)
    assert proto.score_stai(ans)["total"] is None


def test_stai_item_order_is_a_reproducible_permutation_that_differs_between_questionnaires():
    a = proto.stai_item_order(123, "R2", "pre")
    assert sorted(a) == list(range(1, 21))
    assert a == proto.stai_item_order(123, "R2", "pre")                  # 同种子同轮次可复现
    assert a != proto.stai_item_order(123, "R2", "post")                 # 听前/听后独立打乱
    assert a != proto.stai_item_order(123, "R3", "pre")
    assert a != proto.stai_item_order(124, "R2", "pre")
    assert a != list(range(1, 21))
    assert proto.stai_item_order(123, "R2", "pre", shuffle=False) == list(range(1, 21))


def test_freeze_scale_and_makeup_are_validated(docs):
    freeze, tracks = docs
    for mutate, key in ((lambda f: f["scale"].update(name="STAI-6"), "量表"),
                        (lambda f: f["scale"].pop("shuffle_items"), "shuffle_items"),
                        (lambda f: f.pop("makeup"), "makeup"),
                        (lambda f: f["makeup"].update(max_attempts_per_round=9), "max_attempts")):
        bad = deepcopy(freeze)
        mutate(bad)
        assert any(key in e for e in proto.validate_freeze(bad, tracks)), key


def test_formal_mode_requires_shuffled_questionnaire(docs):
    freeze, _ = docs
    done = deepcopy(freeze)
    for item in done["checklist"]:
        item["frozen"] = True
    done.update(status="FROZEN", frozen_by="tester")
    done["scale"]["shuffle_items"] = False
    base = dict(subject_id="S001", day_id="d1", reference_site="左耳垂", scope="full", mode="formal",
                listener_group="test", eye_state="open", volume_pct=60)
    with pytest.raises(ValueError, match="打乱"):
        proto.validate_settings(base, done)
    done["scale"]["shuffle_items"] = True
    assert proto.validate_settings(base, done)["mode"] == "formal"


# ---------------- 冻结/曲库校验
def test_shipped_freeze_is_consistent(docs):
    freeze, tracks = docs
    assert proto.validate_freeze(freeze, tracks) == []
    assert [r["kind"] for r in freeze["calibration_sequence"]] == list(proto.EXPECTED_CAL_KINDS)


def test_freeze_is_draft_and_blocks_formal(docs):
    freeze, _ = docs
    status = proto.freeze_status(freeze)
    assert status["complete"] is False and status["frozen"] == 0 and status["total"] == 16
    with pytest.raises(ValueError, match="冻结清单"):
        proto.validate_settings(base_settings(mode="formal"), freeze)


def test_formal_allowed_only_when_everything_frozen(docs):
    freeze, _ = docs
    done = deepcopy(freeze)
    for item in done["checklist"]:
        item["frozen"] = True
    done.update(status="FROZEN", frozen_by="PI", frozen_at="2026-12-02")
    assert proto.validate_settings(base_settings(mode="formal"), done)["mode"] == "formal"
    with pytest.raises(ValueError, match="预试听者"):
        proto.validate_settings(base_settings(mode="formal", listener_group="pilot"), done)


def test_calibration_acceptance_overlap_is_rejected(docs):
    freeze, tracks = docs
    bad = deepcopy(freeze)
    bad["acceptance_sequence"][0] = dict(bad["acceptance_sequence"][0], file_id=bad["calibration_sequence"][1]["file_id"])
    errors = proto.validate_freeze(bad, tracks)
    assert any("不得共用" in e for e in errors)


def test_shared_master_between_libraries_is_rejected(docs):
    freeze, tracks = docs
    bad = deepcopy(freeze)
    cal = bad["calibration_sequence"][1]["file_id"]               # …_s3101_…_D1
    bad["acceptance_sequence"][0] = dict(bad["acceptance_sequence"][0], file_id=cal[:-2] + "D2",)
    assert any("同源母版" in e or "不得共用" in e or "不一致" in e for e in proto.validate_freeze(bad, tracks))


def test_wrong_calibration_order_is_rejected(docs):
    freeze, tracks = docs
    bad = deepcopy(freeze)
    bad["calibration_sequence"][0], bad["calibration_sequence"][1] = bad["calibration_sequence"][1], bad["calibration_sequence"][0]
    assert any("校准序列类型" in e for e in proto.validate_freeze(bad, tracks))


def test_schedule_orders_and_scope(docs):
    freeze, tracks = docs
    full = proto.build_schedule(freeze, tracks, "full")
    cal = proto.build_schedule(freeze, tracks, "calibration_only")
    assert [r["round_id"] for r in full] == ["R1", "R2", "R3", "R4", "R5", "R6", "A1", "A2", "A3", "A4"]
    assert [r["order"] for r in full] == list(range(1, 11))
    assert len(cal) == 6 and all(r["block"] == "calibration" for r in cal)
    with pytest.raises(ValueError):
        proto.build_schedule(freeze, tracks, "oops")


@pytest.mark.parametrize("kw", [dict(subject_id="张三"), dict(subject_id=""), dict(day_id=" "), dict(reference_site="耳垂"),
                                dict(scope="x"), dict(mode="x"), dict(eye_state="x"), dict(volume_pct=5),
                                dict(volume_pct=True), dict(listener_group="x")])
def test_settings_validation_rejects_bad_input(docs, kw):
    with pytest.raises(ValueError):
        proto.validate_settings(base_settings(**kw), docs[0])


def test_settings_validation_does_not_mutate_input(docs):
    s = base_settings()
    before = deepcopy(s)
    out = proto.validate_settings(s, docs[0])
    assert s == before and out["protocol_id"] == proto.PROTOCOL_ID


# ---------------- 模型
def x_of(track):
    return obs.track_to_x(track)


def hist_row(order, rid, y_star, z_star, T=60.0, D=12.0, pre=18.0):
    x = {"measured": {"T": T, "D": D}, "prompt": {"T": T, "D": D}}
    return {"round_id": rid, "order": order, "x": x, "pre_score": pre, "y_star": y_star, "z_star": z_star, "z_weight": 1.0}


def test_no_future_history_is_enforced(docs):
    freeze, _ = docs
    cand = {"round_id": "R3", "order": 3, "x": hist_row(3, "R3", 0, 0)["x"], "pre_score": 18.0}
    with pytest.raises(ValueError, match="前瞻违规"):
        model_mod.predict_all(freeze["model"], "m", [hist_row(3, "R3", 1, 1)], cand, {"y": 0.0, "z": 0.0})


def test_prior_only_prediction_is_prior_mean(docs):
    freeze, _ = docs
    cand = {"round_id": "R2", "order": 2, "x": hist_row(2, "R2", 0, 0)["x"], "pre_score": 18.0}
    for p in model_mod.predict_all(freeze["model"], "m", [], cand, {"y": 0.0, "z": 0.0}):
        assert p["mean"] == pytest.approx(0.0)
        assert p["lo"] < p["mean"] < p["hi"]


def test_v1_ignores_z_but_v2_uses_it(docs):
    freeze, _ = docs
    m = freeze["model"]
    cand = {"round_id": "R5", "order": 5, "x": hist_row(5, "R5", 0, 0, T=80.0)["x"], "pre_score": 18.0}
    with_z = [hist_row(2, "R2", 2.0, 0.5), hist_row(3, "R3", 3.0, 0.6, T=80.0)]
    without_z = [dict(h, z_star=None, z_weight=0.0) for h in with_z]
    v1a = model_mod.predict_y(m, "V1", "measured", with_z, cand)["mean"]
    v1b = model_mod.predict_y(m, "V1", "measured", without_z, cand)["mean"]
    v2a = model_mod.predict_y(m, "V2", "measured", with_z, cand)["mean"]
    v2b = model_mod.predict_y(m, "V2", "measured", without_z, cand)["mean"]
    assert v1a == pytest.approx(v1b)
    assert abs(v2a - v2b) > 1e-6


def test_learning_moves_prediction_toward_data(docs):
    freeze, _ = docs
    m = freeze["model"]
    cand = {"round_id": "R9", "order": 9, "x": hist_row(9, "R9", 0, 0)["x"], "pre_score": 18.0}
    hist = [hist_row(i, f"R{i}", 4.0, None) for i in range(1, 6)]
    mean = model_mod.predict_y(m, "V1", "measured", hist, cand)["mean"]
    assert 0.5 < mean < 4.5


def test_missing_labels_are_skipped_not_imputed(docs):
    freeze, _ = docs
    m = freeze["model"]
    cand = {"round_id": "R9", "order": 9, "x": hist_row(9, "R9", 0, 0)["x"], "pre_score": 18.0}
    pred = model_mod.predict_y(m, "V2", "measured", [hist_row(2, "R2", None, None)], cand)
    assert pred["n_y_obs"] == 0 and pred["n_z_obs"] == 0 and pred["mean"] == pytest.approx(0.0)


def test_snapshot_hash_is_deterministic_and_input_sensitive(docs):
    freeze, _ = docs
    cand = {"round_id": "R2", "order": 2, "x": hist_row(2, "R2", 0, 0)["x"], "pre_score": 18.0}
    a = model_mod.predict_all(freeze["model"], "m", [], cand, {"y": 0.0, "z": 0.0})
    b = model_mod.predict_all(freeze["model"], "m", [], cand, {"y": 0.0, "z": 0.0})
    c = model_mod.predict_all(freeze["model"], "m", [], cand, {"y": 1.0, "z": 0.0})
    assert [p["snapshot_hash"] for p in a] == [p["snapshot_hash"] for p in b]
    assert [p["snapshot_hash"] for p in a] != [p["snapshot_hash"] for p in c]
    assert len({p["snapshot_hash"] for p in a}) == 4


def test_score_prediction_and_normal_quantile():
    pred = {"mean": 1.0, "lo": 0.0, "hi": 2.0}
    assert model_mod.score_prediction(pred, 1.5)["in_interval"] is True
    assert model_mod.score_prediction(pred, 3.0)["abs_error"] == pytest.approx(2.0)
    assert model_mod.score_prediction(pred, None)["abs_error"] is None
    assert model_mod.normal_quantile(0.975) == pytest.approx(1.959964, abs=1e-5)
    with pytest.raises(ValueError):
        model_mod.normal_quantile(1.0)


def test_invalid_model_rejected(docs):
    bad = deepcopy(docs[0]["model"])
    bad["noise_sd"]["y"] = 0
    with pytest.raises(ValueError):
        model_mod.validate_model(bad)


# ---------------- 静默校正
def sil_round(order, rid, pre, post, z=None):
    r = {"kind": "silence", "order": order, "round_id": rid, "stai_pre": {"total": pre}, "stai_post": {"total": post}}
    r["eeg"] = {"z_valid": z is not None, "z": z}
    return r


def test_silence_reference_shrinks_and_flags(docs):
    cfg = docs[0]["silence"]
    none = obs.silence_reference([], 2, cfg)
    one = obs.silence_reference([sil_round(1, "R1", 20, 18)], 2, cfg)
    two = obs.silence_reference([sil_round(1, "R1", 20, 18), sil_round(4, "R4", 20, 16)], 5, cfg)
    assert none["y"] == 0.0 and "no_silence_history_group_mean_only" in none["flags"]
    assert one["y"] == pytest.approx(1.0) and "single_silence_constant" in one["flags"]      # (2+1*0)/(1+1)
    assert two["y"] == pytest.approx(2.0) and two["type"] == "shrunk_mean"                   # (2+4)/(2+1)
    # 只用 order 小于当前轮的静默
    only_past = obs.silence_reference([sil_round(1, "R1", 20, 18), sil_round(4, "R4", 20, 16)], 3, cfg)
    assert only_past["n_y"] == 1


def test_round_y_requires_both_sides():
    assert obs.round_y({"stai_pre": {"total": 20}, "stai_post": {"total": 15}}) == 5
    assert obs.round_y({"stai_pre": {"total": 20}, "stai_post": None}) is None


def test_half_double_flag_excludes_round_from_history(docs):
    _, tracks = docs
    t = deepcopy(tracks["tracks"][0])
    t["tempo_half_double_flag"] = True
    assert obs.is_round_predictable({"kind": "music", "track": t}) is False
    assert obs.is_round_predictable({"kind": "silence", "track": None}) is False


def test_all_numbers_finite_in_prior_prediction(docs):
    freeze, _ = docs
    cand = {"round_id": "R2", "order": 2, "x": hist_row(2, "R2", 0, 0)["x"], "pre_score": 30.0}
    for p in model_mod.predict_all(freeze["model"], "m", [], cand, {"y": 0.0, "z": 0.0}):
        assert all(math.isfinite(p[k]) for k in ("mean", "sd", "lo", "hi"))
