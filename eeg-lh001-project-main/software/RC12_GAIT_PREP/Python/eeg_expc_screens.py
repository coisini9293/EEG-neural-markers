"""实验C · 受试者画面与本轮揭示卡文案（直接复用实验B ParticipantScreen）。"""
from __future__ import annotations

from typing import Any, Mapping

from eeg_expb_screens import ParticipantScreen


def format_expc_reveal(rnd: Mapping[str, Any]) -> str:
    """将实验C 音乐轮次的实际 y* 与刺激前锁定选曲预测整理为简洁揭示卡文案。"""
    def fmt(v: Any) -> str:
        return "—" if v is None else f"{v:+.1f}"

    lines = [
        f"{rnd['round_id']}（{rnd.get('stage')} · {rnd.get('arm') or '共同校准'}）揭示：",
        f"条件格：{rnd.get('selected_cell') or rnd.get('cell') or '—'}    曲目：{rnd.get('file_id') or '未获得合格曲'}",
        f"实际（静默校正后）主观改善 y* = {fmt(rnd.get('y_star'))}",
        f"实际（静默校正后）θ/α 指标 z* = {fmt(rnd.get('z_star'))}",
    ]
    d = rnd.get("decision") or {}
    if d:
        chosen = next((c for c in d.get("candidates", []) if c["cell"] == d.get("selected_cell")), None)
        sc = d.get("score") or {}
        if chosen is not None:
            mark = "" if sc.get("in_interval") is None else ("  ✓区间内" if sc["in_interval"] else "  ✗区间外")
            lines.append("")
            lines.append(
                f"刺激前（{d.get('arm')}·实测特征）预测：{fmt(chosen.get('mean'))}"
                f"（{fmt(chosen.get('lo'))} ~ {fmt(chosen.get('hi'))}）{mark}"
            )
    return "\n".join(lines)


__all__ = ["ParticipantScreen", "format_expc_reveal"]
