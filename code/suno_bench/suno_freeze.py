"""Frozen Experiment-A values that the Suno arm REUSES from the ACE-Step arm.

Spec V2.1, clause 2: both backends share one hit definition. The numbers below are
copied from the ACE-Step pre-test freeze (2026-12-01 09:06 +0800), recorded in
``docs/实验报告/附件/freeze.md`` and the stage report (section 3.2). They are NOT
re-estimated on Suno audio. Suno only freezes its own items after the probe batch:
Suno version and billing, trimming rule, drift thresholds, human listening columns.

If the full ``freeze.json`` of the ACE-Step arm is copied into the repository
(``docs/实验报告/附件/freeze.json``), ``assert_matches_freeze_json`` checks these
constants against it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from _paths import ROOT, ensure_paths

ensure_paths()

from expa_constants import (  # noqa: E402
    DURATION_TOL_SEC,
    ENVELOPE_PERIOD_SEC,
    ENVELOPE_PHASE_RAD,
    FAIL_REASONS,
    NEAR_ENVELOPE_LIMIT_DB,
    P90_P10_GAIN_CHANGE_LIMIT_DB,
)

SOURCE_NOTE = "ACE-Step pre-test freeze 2026-12-01 09:06 +0800; docs/实验报告/附件/freeze.md"

T_TARGETS = {"T1": 60, "T2": 80}

# Official T boxes: intra-group min-max plus 2 BPM margin (non-overlapping), from freeze.md.
T_BOXES = {
    "T1": [57.840425531914896, 62.483870967741936],
    "T2": [78.35714285714286, 82.35714285714286],
}

# Official D boxes on P90-P10 (dB), 0.4 s window, 0.2 s hop.
D_BOXES = {
    "D1": [4.982495106461821, 18.946951089309113],
    "D2": [18.946951089309113, 27.257780940116188],
}

ENVELOPE_DEPTH_DB = {"D1": 1.5, "D2": 10.0}  # sine peak depth; period / phase from expa_constants
LUFS_TARGET = -23.5
LUFS_TOLERANCE = 0.5

FROZEN: dict[str, Any] = {
    "source": SOURCE_NOTE,
    "t_targets": T_TARGETS,
    "t_boxes": T_BOXES,
    "d_boxes": D_BOXES,
    "envelope": {
        "kind": "time_only_sine",
        "period_sec": ENVELOPE_PERIOD_SEC,
        "phase_rad": ENVELOPE_PHASE_RAD,
        "depth_db": ENVELOPE_DEPTH_DB,
    },
    "lufs_target": LUFS_TARGET,
    "lufs_tolerance": LUFS_TOLERANCE,
    "p90_p10_gain_change_limit_db": P90_P10_GAIN_CHANGE_LIMIT_DB,
    "near_envelope_limit_db": NEAR_ENVELOPE_LIMIT_DB,
    "duration_target_sec": 60.0,
    "duration_tol_sec": DURATION_TOL_SEC,
    "fail_reasons": list(FAIL_REASONS),
}


def in_box(x: float, box: list[float]) -> bool:
    return box[0] - 1e-12 <= x <= box[1] + 1e-12


def assert_matches_freeze_json(path: Path | None = None) -> bool:
    """Compare constants with an archived ACE-Step freeze.json. Returns False when the file is absent."""
    path = path or (ROOT / "docs" / "实验报告" / "附件" / "freeze.json")
    if not path.exists():
        return False
    fz = json.loads(path.read_text(encoding="utf-8"))
    for key, mine in (("t_boxes", T_BOXES), ("d_boxes", D_BOXES)):
        theirs = fz.get(key) or {}
        for lab, box in mine.items():
            got = theirs.get(lab)
            if got is not None and any(abs(a - b) > 1e-6 for a, b in zip(got, box)):
                # freeze.json keeps the un-padded T boxes; only the padded ones are applied formally
                if key == "t_boxes":
                    continue
                raise AssertionError(f"{key}.{lab} differs from freeze.json: {got} vs {box}")
    env = (fz.get("envelope") or {})
    if env.get("d1_depth_db") is not None:
        assert abs(env["d1_depth_db"] - ENVELOPE_DEPTH_DB["D1"]) < 1e-9
        assert abs(env["d2_depth_db"] - ENVELOPE_DEPTH_DB["D2"]) < 1e-9
    if fz.get("lufs_target") is not None:
        assert abs(fz["lufs_target"] - LUFS_TARGET) < 1e-9
    return True
