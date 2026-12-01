"""详细中文报告生成。"""

from __future__ import annotations

import json
from pathlib import Path

from self_network_states.config import MUSIC_CN, STAGE_CN
from self_network_states.clustering import StabilityResult


def write_report(
    path: Path,
    *,
    mode: str,
    stability: StabilityResult,
    stage_rows: list[dict[str, object]],
    pair_rows: list[dict[str, object]],
    quality_rows: list[dict[str, object]],
    sensitivity_summary: dict[str, object],
    primary_metric: str,
    config_dict: dict[str, object],
    fixed_channels: list[str] | None = None,
    fixed_electrodes: list[str] | None = None,
    n_stages_analyzed: int | None = None,
) -> None:
    """写入 Markdown 报告。"""
    lines: list[str] = []
    lines.append("# 自采 EEG 频带功率共波动网络状态分析报告")
    lines.append("")
    lines.append("## 1. 研究问题与边界")
    lines.append("")
    lines.append(
        "本研究在 4 名被试的固定顺序范式中，检验音乐阶段相对其前一段游戏诱发阶段，"
        "频带功率共波动网络指标是否出现方向一致的变化。"
    )
    lines.append("")
    lines.append("明确边界：")
    lines.append("")
    lines.append("- 指标是 **θ/α/β 频带功率共波动状态/轴**，不是相位同步、源空间连接或因果网络。")
    lines.append("- n=4 仅支持探索性试点与方向一致性，**不能**宣称总体疗效或生物标志。")
    lines.append("- 音乐顺序固定，风格与时间顺序/疲劳/残留效应混杂，**不能**做“哪种风格最好”的因果结论。")
    lines.append("- 有效结果定义为质控通过且状态/连续轴可复现，**不以显著 p 值为成功标准**。")
    lines.append("")
    lines.append("## 2. 数据与阶段设计")
    lines.append("")
    lines.append("每位被试仅使用 8 段连续 `label=1`，顺序固定为：")
    lines.append("")
    for index, stage in enumerate(
        [
            "game_1",
            "music_pop",
            "game_2",
            "music_lofi",
            "game_3",
            "music_classical",
            "game_4",
            "music_meditation",
        ],
        start=1,
    ):
        lines.append(f"{index}. {STAGE_CN[stage]} (`{stage}`)")
    lines.append("")
    lines.append("通道映射：CSV `CH01` = 图中 `CH0`（C3），依次至 `CH16` = O2。")
    if fixed_channels and fixed_electrodes:
        joined = ", ".join(
            f"{channel}={electrode}"
            for channel, electrode in zip(fixed_channels, fixed_electrodes)
        )
        lines.append(f"最终固定分析通道（{len(fixed_channels)}）：{joined}。")
    if n_stages_analyzed is not None:
        lines.append(
            f"在通道塌缩剔除与配对完整性约束后，实际纳入分析阶段数 = {n_stages_analyzed}。"
        )
    lines.append(
        "先剔除结构性重复通道，再按阶段近重复裁剪并选择固定分析通道；"
        "仅保留通道可分且游戏—音乐配对完整的阶段。"
    )
    lines.append("")
    lines.append("## 3. 质控摘要")
    lines.append("")
    n_pass = sum(1 for row in quality_rows if row["pass_qc"])
    n_included = sum(1 for row in quality_rows if row["included_in_analysis"])
    lines.append(f"- 纳入分析阶段：{n_included}/{len(quality_rows)}")
    lines.append(f"- 质控通过：{n_pass}/{len(quality_rows)}")
    for subject in sorted({str(row['subject_id']) for row in quality_rows}):
        subject_rows = [row for row in quality_rows if row["subject_id"] == subject]
        included = [row for row in subject_rows if row["included_in_analysis"]]
        fails = [row for row in subject_rows if not row["pass_qc"]]
        alpha = sum(float(row["alpha_rel_power"]) for row in subject_rows) / len(subject_rows)
        lines.append(
            f"- {subject}: 纳入 {len(included)}/{len(subject_rows)}；"
            f"未通过 {len(fails)}/{len(subject_rows)}；"
            f"平均 α 相对功率={alpha:.3f}"
        )
    lines.append("")
    lines.append("## 4. 方法")
    lines.append("")
    lines.append("1. 去边缘 5 s → 1–40 Hz 带通 + 50 Hz 陷波。")
    lines.append("2. 1 秒非重叠窗计算 θ/α/β 差分熵（DE）。")
    lines.append("3. 阶段内 15 秒窗、5 秒步长，Ledoit–Wolf 收缩相关 → Fisher-z 边特征。")
    lines.append("4. 预先固定 K=2；聚类不读取游戏/音乐标签。")
    lines.append("5. 多种子、分半、替代检验评估稳定性；不达标则降级为连续共波动轴。")
    lines.append("6. 统计单位是被试×完整阶段，不用重叠窗口充当样本量。")
    lines.append("")
    lines.append("### 4.1 稳定性结果")
    lines.append("")
    lines.append(f"- 最终模式：**{mode}**")
    lines.append(f"- 质心相关均值/最小：{stability.mean_centroid_correlation:.3f} / {stability.min_centroid_correlation:.3f}")
    lines.append(f"- 标签 ARI 均值：{stability.mean_ari:.3f}")
    lines.append(f"- 占比稳定性：{stability.occupancy_stability:.3f}")
    lines.append(f"- 分半质心相关：{stability.half_split_correlation:.3f}")
    lines.append(f"- 替代超过观测分离度的比例：{stability.surrogate_exceedance:.3f}")
    lines.append("")
    lines.append("## 5. 主要结果")
    lines.append("")
    lines.append(f"主指标：`{primary_metric}`（音乐 − 前段游戏诱发）。")
    lines.append("")
    musics = list(dict.fromkeys(str(row["music"]) for row in pair_rows))
    for music in musics:
        deltas = [
            float(row[f"delta_{primary_metric}"])
            for row in pair_rows
            if row["music"] == music
        ]
        pos = sum(value > 0 for value in deltas)
        mean = sum(deltas) / len(deltas)
        lines.append(
            f"- {MUSIC_CN.get(music, music)}: 均值Δ={mean:.4f}；"
            f"正向 {pos}/{len(deltas)} 名被试"
        )
    lines.append("")
    lines.append("### 5.1 频谱神经标志一致性（探索）")
    lines.append("")
    for marker in ("beta_alpha", "theta_alpha", "alpha_log"):
        lines.append(f"**{marker}**")
        for music in musics:
            deltas = [
                float(row[f"delta_{marker}"])
                for row in pair_rows
                if row["music"] == music
            ]
            pos = sum(value > 0 for value in deltas)
            mean = sum(deltas) / len(deltas)
            lines.append(
                f"- {MUSIC_CN.get(music, music)}: 均值Δ={mean:.4f}；正向 {pos}/{len(deltas)}"
            )
        lines.append("")
    lines.append("## 6. 敏感性分析")
    lines.append("")
    lines.append(json.dumps(sensitivity_summary, ensure_ascii=False, indent=2))
    lines.append("")
    lines.append("## 7. 结论")
    lines.append("")
    if mode == "discrete":
        lines.append(
            "离散共波动状态在预设稳定性标准下可保留，可作为后续正式实验的候选动态指标。"
        )
    else:
        lines.append(
            "离散状态未达到稳定性标准，已自动降级为连续共波动轴；"
            "后者仍可用于描述阶段间共波动强度变化，但不能命名为稳定“脑网络状态”。"
        )
    lines.append("")
    lines.append(
        "当前数据支持的是：**方法可行 + 被试内方向描述**。"
        "要把“音乐风格安抚效应”写成可检验结论，需要随机化顺序、静息对照、更大样本与独立验证。"
    )
    lines.append("")
    lines.append("## 8. 后续正式实验建议")
    lines.append("")
    lines.append("1. 拉丁方平衡 4 种音乐顺序。")
    lines.append("2. 增加静息/无音乐对照与逐段主观放松评分。")
    lines.append("3. 发现组冻结状态模板，独立验证组只做映射与检验。")
    lines.append("4. 继续记录准确事件标记与电极接触质控。")
    lines.append("")
    lines.append("## 附录：运行配置")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(config_dict, ensure_ascii=False, indent=2, default=str))
    lines.append("```")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
