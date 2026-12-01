"""Suno prompt must stay aligned with the frozen ACE-Step caption (spec V2.1, clauses 2 and 7)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1] / "suno_bench"
sys.path.insert(0, str(BENCH))

import suno_prompt as sp  # noqa: E402
from expa_constants import CAPTION_TEMPLATE, INSTRUMENTATION, MOTIVE_LIBRARY  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("motive", MOTIVE_LIBRARY)
@pytest.mark.parametrize("bpm,dyn", [(60, "small"), (60, "large"), (80, "small"), (80, "large")])
def test_prompt_starts_with_ace_caption_verbatim(bpm: int, dyn: str, motive: str) -> None:
    caption = CAPTION_TEMPLATE.format(instrumentation=INSTRUMENTATION, motive=motive)
    prompt = sp.build_prompt(bpm, motive, dyn)
    assert prompt.startswith(caption + " ")


@pytest.mark.parametrize("bpm,dyn", [(60, "small"), (80, "large")])
def test_prompt_appends_only_tempo_key_and_dynamics(bpm: int, dyn: str) -> None:
    motive = MOTIVE_LIBRARY[0]
    caption = CAPTION_TEMPLATE.format(instrumentation=INSTRUMENTATION, motive=motive)
    tail = sp.build_prompt(bpm, motive, dyn)[len(caption):].strip()
    assert tail == f"Tempo: {bpm} BPM, 4/4 time, key of A minor. Dynamics: {dyn} dynamic undulation."


def test_prompt_has_no_forbidden_words() -> None:
    for job in sp.plan(2):
        low = job["prompt"].lower()
        for word in sp.FORBIDDEN_WORDS:
            assert word not in low, (job["cell"], word)


def test_prompt_single_key_spelling() -> None:
    prompt = sp.build_prompt(60, MOTIVE_LIBRARY[0], "small")
    assert "A minor" in prompt
    assert "Am " not in prompt


def test_plan_shape_and_shared_motives() -> None:
    jobs = sp.plan(2)
    assert len(jobs) == 8
    by_cell: dict[str, list[str]] = {}
    for j in jobs:
        by_cell.setdefault(j["cell"], []).append(j["motive"])
    assert set(by_cell) == {"T1D1", "T1D2", "T2D1", "T2D2"}
    # every cell uses the same motive slots, so T and D pairs are comparable
    assert len({tuple(v) for v in by_cell.values()}) == 1
    assert by_cell["T1D1"] == MOTIVE_LIBRARY[:2]


def test_plan_bpm_matches_cell() -> None:
    for j in sp.plan(2):
        assert j["bpm_target"] == (60 if j["cell"].startswith("T1") else 80)
        assert f"{j['bpm_target']} BPM" in j["prompt"]
        assert j["dynamics_intent"] in j["prompt"]


def test_plan_cells_filter() -> None:
    jobs = sp.plan(2, ["T1D1"])
    assert {j["cell"] for j in jobs} == {"T1D1"} and len(jobs) == 2


def test_invalid_dynamics_rejected() -> None:
    with pytest.raises(ValueError):
        sp.build_prompt(60, MOTIVE_LIBRARY[0], "medium")


# ---------------------------------------------------------------------------
# prompt v2 (steady pulse + dark/low register), used for the T1 follow-up test
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bpm,dyn", [(60, "small"), (60, "large"), (80, "small"), (80, "large")])
def test_v2_prompt_keeps_ace_caption_and_has_no_forbidden_words(bpm: int, dyn: str) -> None:
    motive = MOTIVE_LIBRARY[0]
    text = sp.build_prompt(bpm, motive, dyn, "v2")
    assert text.startswith(sp.ace_caption(motive))
    assert f"strictly {bpm} BPM" in text and "steady, regular, evenly spaced pulse" in text and "low register" in text
    lowered = text.lower()
    assert not any(w in lowered for w in sp.FORBIDDEN_WORDS)
    assert len(text) < 1000


def test_v2_differs_from_v1_only_by_added_wording_and_plan_records_version() -> None:
    v1 = sp.build_prompt(60, MOTIVE_LIBRARY[0], "small", "v1")
    v2 = sp.build_prompt(60, MOTIVE_LIBRARY[0], "small", "v2")
    assert v1 != v2 and v2.startswith(sp.ace_caption(MOTIVE_LIBRARY[0]))
    jobs = sp.plan(2, ["T1D1"], version="v2")
    assert [j["prompt_version"] for j in jobs] == ["v2", "v2"]
    with pytest.raises(ValueError):
        sp.build_prompt(60, MOTIVE_LIBRARY[0], "small", "v9")
