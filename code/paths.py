"""项目统一路径（整理后目录）。

根目录下仍保留若干软链接（如 ``学生代码``、``results_*``），旧脚本可继续用旧路径。
新代码请优先从本模块引用。
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DOCS_DIR: Path = PROJECT_ROOT / "docs"
MATERIALS_DIR: Path = PROJECT_ROOT / "materials"
CODE_DIR: Path = PROJECT_ROOT / "code"
DATA_DIR: Path = PROJECT_ROOT / "data"
RESULTS_DIR: Path = PROJECT_ROOT / "results"

DATA_STAGE1: Path = DATA_DIR / "stage1"
DATA_STAGE2: Path = DATA_DIR / "stage2"
DATA_FACED: Path = DATA_DIR / "faced"
DATA_ARCHIVES: Path = DATA_DIR / "archives"

CODE_ANALYSIS: Path = CODE_DIR / "analysis"
CODE_STUDENT: Path = CODE_DIR / "student"
CODE_FACED: Path = CODE_DIR / "faced"
CODE_SELF_NETWORK: Path = CODE_DIR / "self_network_states"
