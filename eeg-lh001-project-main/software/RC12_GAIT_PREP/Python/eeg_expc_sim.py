"""实验C · 软件演练与自动化测试模拟 IO（继承实验B虚拟时钟与合成帧）。

严格约束：合成数据只用于无硬件演练与 pytest，payload 恒为 simulated_data=True、valid_for_analysis=False。
"""
from __future__ import annotations

from typing import Any, Mapping

import eeg_expb_sim as expb_sim

default_answers = expb_sim.default_answers
synth_codes = expb_sim.synth_codes
FRAME_INTERVAL_US = expb_sim.FRAME_INTERVAL_US


class SimIO(expb_sim.SimIO):
    """在实验B SimIO 基础上补充实验C 的定曲回调记录。"""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.decisions_locked: list[str] = []

    def on_decision_locked(self, rnd: Mapping[str, Any]) -> None:
        self.decisions_locked.append(rnd["round_id"])
