"""FACED DE 频带功率共波动状态分析。"""

from .connectivity import ConnectivityConfig, extract_window_features
from .metrics import summarize_state_sequence

__all__ = [
    "ConnectivityConfig",
    "extract_window_features",
    "summarize_state_sequence",
]
