"""Tests for the pool de-duplication, cell selection and pairing logic (no audio)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "suno_bench"))
import suno_pool as pool  # noqa: E402
import suno_prepare_select as sel  # noqa: E402

pytestmark = pytest.mark.unit


def play(i: int, cond: str, passed: bool = True, master: str | None = None, p: float = 10.0) -> dict:
    return {
        "file_id": f"f{i}_{cond}", "master_id": master or f"m{i}", "condition": cond, "t_label": cond[:2], "d_label": cond[2:],
        "tech_pass": passed, "seed_token": f"h{i:02d}", "p90_p10_final": p,
    }


def test_copy_rank_prefers_raw_over_normalised() -> None:
    raw = "data/exp2_v2_music/raw_generated/a.mp3"
    assert pool.copy_rank(raw) < pool.copy_rank("data/exp2_v2_music/normalized/a.mp3") < pool.copy_rank("data/exp2_v2_music/pool_normalized/a.mp3")


def test_unique_merges_normalised_copies() -> None:
    inv = [
        {"md5": "a", "paths": ["data/exp2_v2_music/pool_normalized/x.mp3"], "duration_sec": 70.04, "p90_p10": 9.13, "bpm": 81.5},
        {"md5": "b", "paths": ["data/exp2_v2_music/raw_generated/T2R1B1D1_r1_xx_1.mp3"], "duration_sec": 70.02, "p90_p10": 9.11, "bpm": 81.5},
        {"md5": "c", "paths": ["data/exp2_v2_music/raw_generated/T1R1B1D1_r1_yy_1.mp3"], "duration_sec": 90.0, "p90_p10": 12.0, "bpm": 60.0},
    ]
    songs = pool.build_unique(inv)
    assert len(songs) == 2
    merged = next(s for s in songs if s["n_copies"] == 2)
    assert "raw_generated" in merged["source_path"] and merged["label"]["t_requested"] == "T2"


def test_label_parse_and_tempo_class() -> None:
    assert pool.parse_label(["a/T1R3B2D3_r6_x.mp3"])["t_requested"] == "T1"
    assert pool.parse_label(["a/abcdef.mp3"]) is None
    assert pool.tempo_class(60.3, "T1") == "in_box"
    assert pool.tempo_class(120.0, "T1") == "double"
    assert pool.tempo_class(80.0, "T1") == "other_T_box"
    assert pool.tempo_class(80.0, None) == "unknown_request"


def test_prescreen_rules() -> None:
    ok = pool.prescreen({"bpm": 80.4, "duration_sec": 70.0, "model": "V5_5_or_unrecorded"})
    assert ok["candidate"] and ok["t_guess"] == "T2"
    short = pool.prescreen({"bpm": 80.4, "duration_sec": 58.0, "model": "V5_5_or_unrecorded"})
    assert short["candidate"] and short["needs_loop"]  # short songs may be looped (user decision 2026-12-01)
    assert ok["needs_loop"] is False
    assert pool.prescreen({"bpm": 80.4, "duration_sec": 20.0, "model": "V5_5_or_unrecorded"})["reject_reason"] == "too_short_to_loop"
    unmeasured = pool.prescreen({"bpm": None, "duration_sec": 58.0, "model": "V5_5_or_unrecorded", "t_hint": "T1"})
    assert unmeasured["candidate"] and unmeasured["t_guess"] == "T1"
    assert pool.prescreen({"bpm": 120.0, "duration_sec": 70.0, "model": "V5_5_or_unrecorded"})["candidate"] is False
    assert pool.prescreen({"bpm": 80.4, "duration_sec": 70.0, "model": "V6_series"})["reject_reason"] == "model_not_V5_5"


def test_d_class() -> None:
    assert pool.d_class(8.0) == "D1_box" and pool.d_class(22.0) == "D2_box" and pool.d_class(30.0) == "above_D2" and pool.d_class(3.0) == "below_D1"


def test_select_cells_takes_first_six_passes_in_master_order_only() -> None:
    plays = [play(i, "T1D1", passed=(i != 2)) for i in range(1, 10)]
    chosen = sel.select_cells(plays)
    ids = [p["master_id"] for p in chosen["T1D1"]]
    assert ids == ["m1", "m3", "m4", "m5", "m6", "m7"]  # m2 failed; selection never looks at outcomes beyond pass
    assert chosen["T2D2"] == []


def test_one_file_per_master_per_cell() -> None:
    plays = [play(1, "T1D1", master="mA"), play(2, "T1D1", master="mA"), play(3, "T1D1", master="mB")]
    assert [p["master_id"] for p in sel.select_cells(plays)["T1D1"]] == ["mA", "mB"]


def test_same_source_pairs_need_both_passing() -> None:
    rows = [
        {**play(1, "T1D1", master="mA"), "t_label": "T1"}, {**play(2, "T1D2", master="mA"), "t_label": "T1"},
        {**play(3, "T2D1", master="mB"), "t_label": "T2"}, {**play(4, "T2D2", passed=False, master="mB"), "t_label": "T2"},
    ]
    out = sel.same_source_pairs(rows)
    assert [x["master_id"] for x in out["T1"]] == ["mA"] and out["T2"] == []


def test_near_envelope_pairs_use_each_file_once_and_respect_limit() -> None:
    files = [play(1, "T1D1", p=10.0), play(2, "T1D1", p=14.0), play(3, "T2D1", p=10.5), play(4, "T2D1", p=20.0), play(5, "T2D1", p=13.0)]
    out = sel.near_envelope_pairs(files, limit_db=2.0)["D1"]
    assert len(out) == 2
    assert {(o["T1"], o["T2"]) for o in out} == {("f1_T1D1", "f3_T2D1"), ("f2_T1D1", "f5_T2D1")}
    assert all(o["abs_diff_db"] <= 2.0 for o in out)
    assert sel.near_envelope_pairs(files, limit_db=0.1)["D1"] == []
