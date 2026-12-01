"""Suno prompt for Experiment A, aligned with the frozen ACE-Step caption.

Spec V2.1, clause 7: both backends share one task definition. ACE-Step receives
this caption plus ``bpm`` / ``keyscale`` / ``timesignature`` as parameters.
Suno has no such parameters, so it gets the SAME sentence block and, appended
after it, the three controls as text plus the dynamics intent (small / large
undulation) that clause 7 requires for Suno.

This module has no network or audio dependencies so tests can import it.
"""
from __future__ import annotations

from typing import Any

from _paths import ensure_paths

ensure_paths()

from expa_constants import (  # noqa: E402
    CALL,
    CAPTION_TEMPLATE,
    INSTRUMENTATION,
    MOTIVE_FAMILY,
    MOTIVE_LIBRARY,
)

# (cell, bpm, dynamics label in Chinese, dynamics phrase for Suno)
CELLS: list[tuple[str, int, str, str]] = [
    ("T1D1", 60, "小起伏", "small"),
    ("T1D2", 60, "大起伏", "large"),
    ("T2D1", 80, "小起伏", "small"),
    ("T2D2", 80, "大起伏", "large"),
]

KEYSCALE = CALL["keyscale"]  # "A minor"; one spelling only (clause 7)

# Words that must not appear in the Suno prompt (clause 7: no conflicting speed words,
# no sudden style words; drums are not part of the shared task and are decided after the probe).
FORBIDDEN_WORDS = (
    "slow", "slowly", "fast", "quick", "sudden", "suddenly", "drum", "drums",
    "percussion", "crescendo", "decrescendo", "diminuendo", "chord progression",
    "tension",
)


def ace_caption(motive: str) -> str:
    """The frozen ACE-Step caption for one motive (same format string as run_expa.caption_for)."""
    return CAPTION_TEMPLATE.format(instrumentation=INSTRUMENTATION, motive=motive)


PROMPT_VERSIONS = ("v1", "v2")


def build_prompt(bpm: int, motive: str, dyn_phrase: str, version: str = "v1") -> str:
    """Suno style text: ACE caption verbatim + tempo/meter/key text + dynamics intent.

    v1 = the probe-batch prompt (no rhythm or timbre words).
    v2 = v1 plus the two features shared by the only historical prompts that ever produced 60 BPM
         songs (T1R3B1D3: 6 of 28 in the T1 box, against 0 of 34 for the other T1 recipes):
         a steady, regular, evenly spaced repeating pulse, and a dark, warm, low-register sound.
         "strictly" mirrors the old wording "速度严格保持 60 BPM". No speed words such as "slow" (clause 52).
    """
    if dyn_phrase not in ("small", "large"):
        raise ValueError(f"dyn_phrase must be 'small' or 'large', got {dyn_phrase!r}")
    if version == "v1":
        return (
            f"{ace_caption(motive)} "
            f"Tempo: {bpm} BPM, 4/4 time, key of {KEYSCALE}. "
            f"Dynamics: {dyn_phrase} dynamic undulation."
        )
    if version == "v2":
        return (
            f"{ace_caption(motive)} "
            f"Tempo: strictly {bpm} BPM, 4/4 time, key of {KEYSCALE}. "
            f"Rhythm: a steady, regular, evenly spaced pulse in a repeating pattern. "
            f"Timbre: dark and warm, low register. "
            f"Dynamics: {dyn_phrase} dynamic undulation."
        )
    raise ValueError(f"unknown prompt version {version!r}")


def plan(tasks_per_cell: int, cells: list[str] | None = None, model: str = "V5_5", version: str = "v1") -> list[dict[str, Any]]:
    """One job per Suno submission. Motive slot k is shared by all four cells."""
    jobs: list[dict[str, Any]] = []
    for cell, bpm, dyn_zh, dyn_en in CELLS:
        if cells and cell not in cells:
            continue
        for k in range(tasks_per_cell):
            motive = MOTIVE_LIBRARY[k % len(MOTIVE_LIBRARY)]
            jobs.append({
                "cell": cell,
                "bpm_target": bpm,
                "dynamics_zh": dyn_zh,
                "dynamics_intent": dyn_en,
                "task_index_in_cell": k + 1,
                "attempt_index": k + 1,  # one Suno submission = one attempt (clause 4)
                "motive_family": MOTIVE_FAMILY,
                "motive_index": k % len(MOTIVE_LIBRARY),
                "motive": motive,
                "prompt": build_prompt(bpm, motive, dyn_en, version),
                "prompt_version": version,
                "title": f"{cell}-{k + 1}",
                "model": model,
                "duration_requested": 60,
            })
    return jobs
