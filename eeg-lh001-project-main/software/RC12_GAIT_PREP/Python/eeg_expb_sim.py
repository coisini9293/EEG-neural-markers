"""实验B · 软件演练用的模拟 IO（虚拟时钟 + 合成脑电帧）。

仅用于：1) 在没有设备的电脑上演练整套流程；2) 自动化测试。
严格约束（AGENTS.md：禁止伪造脑电/验证）
- 合成数据只进入内存帧缓存与演练输出，payload 恒为 simulated_data=True、valid_for_analysis=False；
- 界面在「模拟」模式下强制使用演练时长且禁止正式模式（见 eeg_expb_protocol.validate_settings 的调用方）。
"""
from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

import eeg_expb_protocol as proto
from eeg_expb_features import FrameStore, N_CH, FULL_SCALE
from eeg_expb_session import wall_iso

FRAME_INTERVAL_US = 4386            # 约 228 Hz，与真实设备实测速率同量级
SLOT_STEP_US = 500


def synth_codes(starts: np.ndarray, offsets: np.ndarray, alpha_uv: float, rng: np.random.Generator,
                gain: float) -> np.ndarray:
    """向量化合成 (n,16) ADC 码：10 Hz alpha + 6 Hz theta + 高斯噪声 + 300 µV 直流（仅演练/测试用）。"""
    t = (starts[:, None] + offsets[:, np.arange(N_CH) % 8]) / 1e6
    ch = np.arange(N_CH)[None, :]
    uv = (alpha_uv * np.sin(2 * np.pi * 10 * t + ch) + 8.0 * np.sin(2 * np.pi * 6 * t + 2 * ch)
          + rng.normal(0, 6.0, size=t.shape) + 300.0)
    return np.rint(uv * gain * FULL_SCALE / 2.5e6).astype(np.int64)


def default_answers(kind: str, rnd: Mapping[str, Any]) -> dict[int, int]:
    """确定性的演练答案（STAI-S 20 题）：听前全部选 2（总分 50），听后“平静类”题选 3、其余选 2（总分 40，y=10）。"""
    if kind == "pre":
        return {int(i["id"]): 2 for i in proto.STAI_ITEMS}
    return {int(i["id"]): 3 if i["reverse"] else 2 for i in proto.STAI_ITEMS}


class SimIO:
    """实现 SessionIO。时间由 wait_until 直接推进，不真实等待（realtime_factor>0 时才睡眠）。"""

    def __init__(self, *, gain: float = 12, seed: int = 7, realtime_factor: float = 0.0,
                 answerer: Callable[[str, Mapping[str, Any]], dict[int, int]] = default_answers,
                 drop_frames: Callable[[int], bool] | None = None) -> None:
        self.store = FrameStore()
        self.gain, self.rng = gain, np.random.default_rng(seed)
        self.now_us = 1_000_000
        self._gen_us = self.now_us
        self.realtime_factor = realtime_factor
        self.answerer, self.drop_frames = answerer, drop_frames
        self.events: list[dict[str, Any]] = []
        self.logs: list[tuple[str, str]] = []
        self.shown: list[tuple[str, str | None]] = []
        self.played: list[str] = []
        self.gates: list[str] = []
        self.locked: list[str] = []
        self.scored: list[str] = []
        self._music_on = False
        self.skip_phases: set[str] = set()
        self.stai_orders: list[tuple[str, str, list[int]]] = []
        self.makeup_offers: list[tuple[str, list[str]]] = []
        self.makeup_chooser: Callable[[str, Sequence[Mapping[str, Any]]], Sequence[str]] | None = None
        self.stop_at_phase: str | None = None
        self._host0 = time.perf_counter_ns()

    # ---- 合成帧：alpha 10 Hz + theta 6 Hz + 噪声；音乐时 alpha 略增（仅供流程演练）
    def _generate(self, until_us: int) -> None:
        while self._gen_us < until_us:
            end = min(until_us, self._gen_us + 2000 * FRAME_INTERVAL_US)
            starts = np.arange(self._gen_us, end, FRAME_INTERVAL_US, dtype=np.int64)
            if starts.size == 0:
                break
            offsets = np.tile(np.arange(8, dtype=np.int64) * SLOT_STEP_US, (starts.size, 1))
            codes = synth_codes(starts, offsets, 12.0 if self._music_on else 9.0, self.rng, self.gain)
            for i, s in enumerate(starts):
                if self.drop_frames and self.drop_frames(int(s)):
                    continue
                self.store.append(int(s), offsets[i].tolist(), codes[i].tolist())
            self._gen_us = int(starts[-1]) + FRAME_INTERVAL_US

    # ---- SessionIO
    def stamp(self) -> dict[str, Any]:
        return {"device_us": int(self.now_us), "host_ns": time.perf_counter_ns() - self._host0, "wall_iso": wall_iso()}

    def show(self, phase: str, rnd: Mapping[str, Any] | None, duration_sec: float | None) -> None:
        self.shown.append((phase, rnd["round_id"] if rnd else None))

    def wait_until(self, target_us: int, phase: str) -> bool:
        if self.stop_at_phase == phase:
            raise InterruptedError("模拟：用户停止")
        if phase in self.skip_phases:
            target_us = self.now_us + 1_000_000      # 被跳过的阶段只前进 1 s
            self._advance(target_us)
            return False
        self._advance(target_us)
        return True

    def _advance(self, target_us: int) -> None:
        if self.realtime_factor > 0:
            time.sleep(max(0.0, (target_us - self.now_us) / 1e6 * self.realtime_factor))
        self.now_us = max(self.now_us, int(target_us))
        self._generate(self.now_us + 100_000)          # 多生成一点，保证窗口两端被帧覆盖

    def operator_gate(self, name: str, rnd: Mapping[str, Any]) -> None:
        self.gates.append(f"{rnd['round_id']}:{name}")
        self._advance(self.now_us + 1_000_000)

    def ask_stai(self, kind: str, rnd: Mapping[str, Any], item_order: Sequence[int]) -> dict[int, int]:
        self.stai_orders.append((rnd["round_id"], kind, list(item_order)))
        self._advance(self.now_us + 5_000_000)
        return self.answerer(kind, rnd)

    def choose_makeup(self, block: str, candidates: Sequence[Mapping[str, Any]]) -> list[str]:
        """演练/测试：默认全部不补做；测试可设置 makeup_chooser(block, candidates) -> [round_id]。"""
        self.makeup_offers.append((block, [c["round_id"] for c in candidates]))
        return list(self.makeup_chooser(block, candidates)) if self.makeup_chooser else []

    def play(self, track: Mapping[str, Any]) -> None:
        self.played.append(track["file_id"])
        self._music_on = True

    def stop_music(self) -> None:
        self._music_on = False

    def cue(self) -> None:
        pass

    def on_predictions_locked(self, rnd: Mapping[str, Any]) -> None:
        self.locked.append(rnd["round_id"])

    def on_round_scored(self, rnd: Mapping[str, Any]) -> None:
        self.scored.append(rnd["round_id"])

    def event(self, ev: Mapping[str, Any]) -> None:
        self.events.append(dict(ev))

    def log(self, text: str, level: str = "info") -> None:
        self.logs.append((level, text))
