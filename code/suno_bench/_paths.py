"""Shared path setup for the Suno arm of Experiment A.

The Suno arm reuses the ACE-Step bench's measurement and envelope modules
(``expa_measure``, ``expa_envelope``, ``expa_constants``) so both backends are
measured by the same code (spec V2.1, clause 2). Those modules live inside this
repository under ``ace_step/scripts``; this file puts that folder (and the
existing Suno client folder) on ``sys.path`` in one place instead of scattering
temporary-folder paths across scripts.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ACE_SCRIPTS = ROOT / "ace_step" / "scripts"
STUDENT_MUSIC = ROOT / "code" / "student" / "1-music"
SUNO_OUT = ROOT / "suno"


def ensure_paths(*, student: bool = False) -> None:
    """Add the ACE-Step scripts folder (and optionally the Suno client folder) to sys.path."""
    if not ACE_SCRIPTS.is_dir():
        raise SystemExit(f"ACE-Step scripts folder not found: {ACE_SCRIPTS}")
    targets = [ACE_SCRIPTS] + ([STUDENT_MUSIC] if student else [])
    for p in targets:
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
