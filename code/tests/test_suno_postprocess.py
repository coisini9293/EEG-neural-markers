"""Tests for the Suno arm post-processing (trim rule, D path, naming, fail vocabulary).

Unit tests need no audio. The integration test pushes a synthetic song through the whole
flow in a temporary folder and checks structural invariants (not musical judgement).
Run in the conda env ``exp2music`` (needs librosa / pyloudnorm).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[1] / "suno_bench"
sys.path.insert(0, str(BENCH))

import suno_postprocess as pp  # noqa: E402
import suno_trim as tr  # noqa: E402
from expa_constants import FAIL_REASONS  # noqa: E402
from suno_freeze import D_BOXES, LUFS_TARGET, T_BOXES  # noqa: E402

# ---------------------------------------------------------------------------
# trim rule
# ---------------------------------------------------------------------------


def beats(first: float, bpm: float, n: int = 40) -> np.ndarray:
    return first + np.arange(n) * 60.0 / bpm


def test_trim_too_short_never_padded() -> None:
    w = tr.trim_window(59.49, beats(0.2, 60), 60.0)
    assert w["status"] == "too_short"


@pytest.mark.parametrize("dur", [59.5, 60.0, 60.5])
def test_trim_keeps_within_tolerance(dur: float) -> None:
    w = tr.trim_window(dur, beats(0.2, 60), 60.0)
    assert w["status"] == "kept" and w["start_sec"] == 0.0 and w["end_sec"] == dur
    assert w["repeat_count"] == 0


def test_trim_60bpm_is_15_bars_and_cuts_phrase() -> None:
    w = tr.trim_window(95.0, beats(0.3, 60), 60.0)
    assert w["status"] == "trimmed"
    assert w["n_bars"] == 15 and w["ends_on_grid"] is True
    assert w["length_sec"] == pytest.approx(60.0)
    assert w["start_sec"] == pytest.approx(0.3) and w["start_is_first_beat"] is True
    assert w["end_sec"] == pytest.approx(60.3)
    assert w["phrase_truncated"] is True  # 15 bars is not a whole number of 4-bar phrases
    assert w["repeat_count"] == 0


def test_trim_80bpm_is_20_bars_whole_phrases() -> None:
    w = tr.trim_window(120.0, beats(0.1, 80), 80.0)
    assert w["n_bars"] == 20 and w["length_sec"] == pytest.approx(60.0)
    assert w["phrase_truncated"] is False


def test_trim_odd_tempo_falls_back_to_exact_60s_off_grid() -> None:
    w = tr.trim_window(100.0, beats(0.0, 70), 70.0)  # 70 BPM: no whole-bar length within 60 +/- 0.5 s
    assert w["status"] == "trimmed" and w["ends_on_grid"] is False
    assert w["length_sec"] == pytest.approx(60.0) and w["n_bars"] is None
    assert w["phrase_truncated"] is True


def test_trim_length_always_within_tolerance() -> None:
    for bpm in np.arange(50.0, 130.0, 0.37):
        w = tr.trim_window(150.0, beats(0.2, float(bpm)), float(bpm))
        assert w["status"] == "trimmed"
        assert abs(w["length_sec"] - 60.0) <= tr.TOL_SEC + 1e-9


def test_trim_starts_at_head_when_not_enough_after_first_beat() -> None:
    w = tr.trim_window(61.0, beats(3.0, 60), 60.0)
    assert w["status"] == "trimmed" and w["start_sec"] == 0.0 and w["start_is_first_beat"] is False


def test_cut_sample_count_exact() -> None:
    sr = 48000
    y = np.arange(sr * 100, dtype=np.float64)
    w = tr.trim_window(100.0, beats(0.5, 60), 60.0)
    out = tr.cut(y, sr, w)
    assert out.size == sr * 60
    assert out[0] == y[int(round(0.5 * sr))]


def test_loop_only_when_switched_on() -> None:
    assert tr.trim_window(50.0, beats(0.2, 80), 80.0)["status"] == "too_short"  # default stays the spec rule
    w = tr.trim_window(50.0, beats(0.2, 80), 80.0, allow_loop=True)
    assert w["status"] == "looped" and w["length_sec"] == 60.0
    assert w["n_bars"] == int((50.0 - 0.2) // 3.0) == 16  # 80 BPM bar = 3.0 s
    assert w["unit_sec"] == pytest.approx(48.0) and w["repeat_count"] == 1


def test_loop_unit_is_whole_bars_and_output_is_exactly_60s() -> None:
    sr = 1000
    y = np.arange(sr * 40, dtype=np.float64)
    w = tr.trim_window(40.0, beats(0.5, 60), 60.0, allow_loop=True)  # 60 BPM bar = 4 s -> 9 bars = 36 s unit
    out = tr.cut(y, sr, w)
    assert out.size == sr * 60 and w["unit_sec"] == pytest.approx(36.0) and w["repeat_count"] == 1
    assert out[0] == y[500] and out[36 * sr] == y[500]  # the second pass restarts on the first beat
    assert w["phrase_truncated"] is True  # 9 bars is not a whole number of 4-bar phrases


def test_loop_refuses_material_shorter_than_four_bars() -> None:
    assert tr.trim_window(12.0, beats(0.2, 60), 60.0, allow_loop=True)["status"] == "insufficient_after_first_beat"


def test_cut_refuses_failed_window() -> None:
    with pytest.raises(ValueError):
        tr.cut(np.zeros(10), 10, {"status": "too_short"})


# ---------------------------------------------------------------------------
# D path and hits
# ---------------------------------------------------------------------------


def test_d_path_prompt_only_when_raw_already_in_intended_box() -> None:
    assert pp.decide_d_path(True, 10.0, "D1") == "prompt_only"
    assert pp.decide_d_path(True, 22.0, "D2") == "prompt_only"


def test_d_path_envelope_when_raw_misses_intended_box() -> None:
    assert pp.decide_d_path(True, 22.0, "D1") == "envelope"  # raw is in D2 but D1 was intended
    assert pp.decide_d_path(True, 3.0, "D1") == "envelope"   # below both boxes
    assert pp.decide_d_path(True, float("nan"), "D2") == "envelope"


def test_d_path_none_when_speed_failed() -> None:
    assert pp.decide_d_path(False, 10.0, "D1") is None


def test_shared_boundary_counts_for_neither_d_box() -> None:
    edge = D_BOXES["D1"][1]
    assert D_BOXES["D2"][0] == pytest.approx(edge)
    assert pp.d_hit(edge, "D1") is False and pp.d_hit(edge, "D2") is False


@pytest.mark.parametrize("t_label", ["T1", "T2"])
def test_t_hit_box_and_screen(t_label: str) -> None:
    lo, hi = T_BOXES[t_label]
    mid = 0.5 * (lo + hi)
    assert pp.t_hit(mid, "on_target", t_label)
    assert not pp.t_hit(lo - 0.5, "on_target", t_label)
    assert not pp.t_hit(mid, "double", t_label)
    assert not pp.t_hit(float("nan"), "on_target", t_label)


# ---------------------------------------------------------------------------
# judgement
# ---------------------------------------------------------------------------


def meas(**over):
    base = {"duration_sec": 60.0, "bpm": 60.0, "half_or_double_screen": "on_target",
            "p90_p10": 8.0, "lufs_integrated": LUFS_TARGET}
    base.update(over)
    return base


def test_evaluate_pass() -> None:
    r = pp.evaluate_play(meas(), {"ok": True}, "T1", "D1")
    assert r["tech_pass"] is True and r["fail_reason"] is None


@pytest.mark.parametrize("over,lufs_ok,expected", [
    ({"duration_sec": 61.0}, True, "duration_out_of_range"),
    ({"half_or_double_screen": "double", "bpm": 120.0}, True, "half_or_double_time"),
    ({"bpm": 70.0}, True, "bpm_out_of_band"),
    ({"p90_p10": 23.0}, True, "d_out_of_band"),
    ({"lufs_integrated": -20.0}, True, "lufs_out_of_band"),
    ({}, False, "lufs_out_of_band"),
])
def test_evaluate_failure_reasons(over, lufs_ok, expected) -> None:
    r = pp.evaluate_play(meas(**over), {"ok": lufs_ok}, "T1", "D1")
    assert r["fail_reason"] == expected and r["tech_pass"] is False
    assert r["fail_reason"] in FAIL_REASONS


def test_fail_reason_priority_duration_first() -> None:
    r = pp.evaluate_play(meas(duration_sec=70.0, bpm=200.0, p90_p10=1.0), {"ok": False}, "T1", "D1")
    assert r["fail_reason"] == "duration_out_of_range"


# ---------------------------------------------------------------------------
# naming and serialization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_path,token", [("prompt_only", "prompt"), ("envelope", "envelope")])
def test_play_filename_format(d_path: str, token: str) -> None:
    name = pp.play_filename("T2", "D1", d_path, pp.seed_token(2, 1), "Sprobe_T2D1_t2_c1_abcd1234_D1")
    assert re.fullmatch(rf"suno_T2_D1_{token}_seedt2m1_idSprobe_T2D1_t2_c1_abcd1234_D1\.wav", name)


def test_to_jsonable_keeps_numpy_bool_as_bool() -> None:
    out = pp.to_jsonable({"a": np.bool_(True), "b": np.float64(1.5), "c": np.arange(3)})
    assert out == {"a": True, "b": 1.5, "c": [0, 1, 2]}


# ---------------------------------------------------------------------------
# integration: synthetic song through the whole flow
# ---------------------------------------------------------------------------


def synth_song(path: Path, bpm: float, seconds: float, sr: int = 44100) -> None:
    import soundfile as sf

    t = np.arange(int(seconds * sr)) / sr
    y = 0.02 * np.sin(2 * np.pi * 220.0 * t)  # quiet pad
    period = 60.0 / bpm
    for k in range(int(seconds / period)):
        i0 = int(k * period * sr)
        n = min(int(0.5 * sr), y.size - i0)
        tt = np.arange(n) / sr
        y[i0:i0 + n] += 0.3 * np.exp(-6.0 * tt) * np.sin(2 * np.pi * 440.0 * tt)
    sf.write(str(path), y.astype(np.float32), sr)


@pytest.mark.integration
def test_process_candidate_end_to_end(tmp_path: Path) -> None:
    src = tmp_path / "in" / "song.wav"
    src.parent.mkdir()
    synth_song(src, bpm=80.0, seconds=75.0)
    job = {
        "cell": "T2D1", "task_index_in_cell": 1, "attempt_index": 1, "motive": "gentle ascending arpeggio",
        "motive_index": 0, "prompt": "p", "model": "V5_5", "dynamics_intent": "small",
    }
    meta = {"task_id": "abcd1234efgh", "n_returned": 2, "credits_spent": 12.0}
    res = pp.process_candidate(src, job, 1, meta, "unittest", out_root=tmp_path / "suno")
    m = res["master"]
    assert m["master_id"] == "Sunittest_T2D1_t1_c1_abcd1234"
    assert m["trim"]["status"] == "trimmed" and abs(m["trim"]["length_sec"] - 60.0) <= 0.5
    assert abs(m["pre_d_measure"]["duration_sec"] - 60.0) <= 0.5
    assert m["credits_attempt_share"] == 6.0
    assert (tmp_path / "suno" / "logs" / "unittest" / f"{m['master_id']}_master.json").exists()
    # whatever the beat tracker decided, the records must be coherent
    assert m["fail_reason"] is None or m["fail_reason"] in FAIL_REASONS
    for row in res["plays"] + res["pairs"]:
        assert row["d_path"] in {"prompt_only", "envelope"}
        assert Path(row["play_path"]).exists()
        assert row["vocal_human"] == "pending" and row["drift_flag"] is None
        assert re.fullmatch(r"suno_T2_D[12]_(prompt|envelope)_seedt1m0_id.+\.wav", row["play_filename"])
        assert row["fail_reason"] is None or row["fail_reason"] in FAIL_REASONS
        json.dumps(pp.to_jsonable(row))  # must serialize through the same path as dump()
    for row in res["pairs"]:
        assert row["d_path"] == "envelope"
    if m["t_qualified"]:
        assert len(res["plays"]) == 1 and res["plays"][0]["role"] == "cell"
        assert {p["d_label"] for p in res["pairs"]} == {"D1", "D2"}
    else:
        assert res["plays"] == [] and res["pairs"] == []


@pytest.mark.integration
def test_both_d_gives_one_file_per_d_cell(tmp_path: Path) -> None:
    src = tmp_path / "in" / "song.wav"
    src.parent.mkdir()
    synth_song(src, bpm=80.0, seconds=75.0)
    job = {
        "cell": "T2D1", "both_d": True, "task_index_in_cell": 3, "attempt_index": 3, "motive": "m", "motive_index": 0,
        "seed_token": "h03", "prompt": "p", "model": "V5_5", "dynamics_intent": "both",
    }
    res = pp.process_candidate(src, job, 1, {"task_id": "feedbeef0000", "n_returned": None, "credits_spent": None}, "unittest", out_root=tmp_path / "suno")
    m = res["master"]
    assert m["seed_token"] == "h03"
    if m["t_qualified"]:
        assert sorted(p["condition"] for p in res["plays"]) == ["T2D1", "T2D2"]
        assert {p["cell_prompted"] for p in res["plays"]} == {"T2D1", "T2D2"}
        assert len({p["file_id"] for p in res["plays"] + res["pairs"]}) >= 3
        assert all(p["credits_attempt_share"] is None for p in res["plays"])
    else:
        assert res["plays"] == []


@pytest.mark.integration
def test_short_song_fails_duration_and_is_not_padded(tmp_path: Path) -> None:
    src = tmp_path / "short.wav"
    synth_song(src, bpm=80.0, seconds=50.0)
    job = {
        "cell": "T2D2", "task_index_in_cell": 2, "attempt_index": 2, "motive": "m", "motive_index": 1,
        "prompt": "p", "model": "V5_5", "dynamics_intent": "large",
    }
    res = pp.process_candidate(src, job, 2, {"task_id": "zzzz9999aaaa", "n_returned": 2, "credits_spent": 12.0},
                               "unittest", out_root=tmp_path / "suno")
    assert res["master"]["fail_reason"] == "duration_out_of_range"
    assert res["master"]["trim"]["status"] == "too_short"
    assert res["plays"] == [] and res["pairs"] == []
