"""绘制九类情绪下三项神经标志图（薄封装，主分析请用 run_emotion_analysis.py）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent
_FACED = _PKG.parent
if str(_FACED) not in sys.path:
    sys.path.insert(0, str(_FACED))

from neuro_markers.run_emotion_analysis import main as run_main  # noqa: E402


def main() -> None:
    """兼容旧入口：转发到九情绪主分析。"""
    parser = argparse.ArgumentParser(
        description="绘制九类情绪神经标志图（完整统计见 run_emotion_analysis.py）"
    )
    parser.add_argument("--feature", choices=["de", "psd"], default="de")
    parser.add_argument("--n-channels", type=int, default=30)
    parser.add_argument("--max-subjects", type=int, default=None)
    args = parser.parse_args()
    sys.argv = [
        "run_emotion_analysis.py",
        "--feature",
        args.feature,
        "--n-channels",
        str(args.n_channels),
    ]
    if args.max_subjects is not None:
        sys.argv.extend(["--max-subjects", str(args.max_subjects)])
    run_main()


if __name__ == "__main__":
    main()
