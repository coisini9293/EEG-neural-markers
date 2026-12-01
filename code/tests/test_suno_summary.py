"""Tests for suno_summary with hand-made records (no audio)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "suno_bench"))
import suno_summary as ss  # noqa: E402

pytestmark = pytest.mark.unit


def master(i: int, cell: str, *, d_path, raw_t=True, credits=6.0, fail=None, pairs_ok=True) -> dict:
    return {
        "master_id": f"m{i}", "task_id": f"task{i // 2}", "cell": cell, "raw_t_hit": raw_t, "d_path": d_path,
        "t_qualified": raw_t, "fail_reason": fail, "credits_attempt_share": credits, "homologous_pair_ok": pairs_ok,
    }


def play(i: int, cell: str, d_path: str, passed: bool, centroid: float = 1000.0, fail=None) -> dict:
    return {
        "file_id": f"f{i}", "master_id": f"m{i}", "cell_prompted": cell, "role": "cell", "d_path": d_path,
        "tech_pass": passed, "fail_reason": fail, "final_measure": {"centroid_median": centroid},
    }


def records() -> dict:
    masters = [
        master(0, "T1D1", d_path="prompt_only"),
        master(1, "T1D1", d_path="envelope"),
        master(2, "T1D1", d_path=None, raw_t=False, fail="bpm_out_of_band"),
        master(3, "T2D2", d_path=None, raw_t=False, fail="duration_out_of_range", credits=None),
    ]
    plays = [
        play(0, "T1D1", "prompt_only", True),
        play(1, "T1D1", "envelope", False, fail="lufs_out_of_band"),
    ]
    return {"stage": "t", "masters": masters, "plays": plays, "pairs": []}


def test_six_items_keep_cell_denominators() -> None:
    s = ss.build_summary(records())
    c = s["cells"]["T1D1"]
    assert c["n_candidates"] == 3
    assert c["raw_hit"] == {**c["raw_hit"], "num": 1, "den": 3}
    assert c["d_path"] == {"prompt_only": 1, "envelope": 1, "none": 1}
    assert c["final_pass"] == {"num": 1, "den": 3}
    assert c["final_pass_by_d_path"] == {"prompt_only": 1, "envelope": 0}
    assert c["fail_reasons"] == {"lufs_out_of_band": 1, "bpm_out_of_band": 1}
    assert c["unit_candidate_cost"] == 6.0 and c["unit_pass_cost"] == 18.0
    assert c["retries"]["failed_candidates"] == 2 and c["retries"]["attempts_per_pass"] == 3.0


def test_empty_cell_and_unknown_credits_are_none_not_zero() -> None:
    s = ss.build_summary(records())
    empty = s["cells"]["T1D2"]
    assert empty["n_candidates"] == 0 and empty["unit_candidate_cost"] is None and empty["final_pass"]["den"] == 0
    t2d2 = s["cells"]["T2D2"]
    assert t2d2["credits_total"] is None and t2d2["unit_pass_cost"] is None
    assert t2d2["fail_reasons"] == {"duration_out_of_range": 1}


def test_total_is_sum_of_cells_not_mixed_with_other_backends() -> None:
    s = ss.build_summary(records())
    assert s["all_cells"]["n_candidates"] == sum(c["n_candidates"] for c in s["cells"].values()) == 4


def test_usd_only_with_price() -> None:
    assert "unit_pass_cost_usd" not in ss.build_summary(records())["cells"]["T1D1"]
    s = ss.build_summary(records(), credit_usd=0.01)
    assert s["cells"]["T1D1"]["unit_pass_cost_usd"] == pytest.approx(0.18)


def test_drift_band_small_n_is_mean_pm_2sd() -> None:
    b = ss.drift_bands([1.0, 2.0, 3.0])
    assert b["band"]["rule"].startswith("mean+/-2SD")
    assert b["band"]["low"] == pytest.approx(2.0 - 2.0) and b["band"]["high"] == pytest.approx(4.0)
    assert ss.drift_bands([1.0, 2.0])["band"]["low"] is None
    assert ss.drift_bands([])["n"] == 0


def test_drift_outlier_listed() -> None:
    plays = [play(i, "T1D1", "prompt_only", True, centroid=c) for i, c in enumerate([1000, 1010, 990, 1005, 995, 1000, 5000])]
    d = ss.drift_table(plays)["T1D1"]
    assert d["n_pass_files"] == 7
    assert any(o["metric"] == "centroid_median" and o["value"] == 5000 for o in d["outliers"])


def test_render_md_runs() -> None:
    md = ss.render_md(ss.build_summary(records()))
    assert "六项" in md and "T1D1" in md and "点数兑美元" in md
