"""FACED 三项神经标志分析。

主分析：九类真实情绪标签下的标志差异（run_emotion_analysis.py）。
旧四梯度代理：run_validation.py（仅兼容保留）。
"""

from .data import build_emotion_tables, build_subject_tables

__all__ = ["build_emotion_tables", "build_subject_tables"]
