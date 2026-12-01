"""阶段级数据质量控制。"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import signal

from self_network_states.config import AnalysisConfig
from self_network_states.io import StageSegment, SubjectRecording


@dataclass(frozen=True)
class QualityRow:
    """单阶段质控指标。"""

    subject_id: str
    stage_name: str
    n_channels: int
    duration_s: float
    rail_rate: float
    flat_rate: float
    abs_p99: float
    delta_rel_power: float
    alpha_rel_power: float
    beta_rel_power: float
    max_channel_corr: float
    near_duplicate_pairs: int
    unique_enough: bool
    included_in_analysis: bool
    pass_qc: bool
    fail_reasons: str
    warnings: str


def _relative_band_power(x: np.ndarray, fs: int) -> tuple[float, float, float]:
    """全通道平均相对频带功率。"""
    freqs, psd = signal.welch(x, fs=fs, nperseg=min(fs * 4, x.shape[-1]))
    integrate = getattr(np, "trapezoid", np.trapz)
    total = integrate(psd, freqs, axis=-1) + 1e-12

    def band(lo: float, hi: float) -> float:
        mask = (freqs >= lo) & (freqs < hi)
        return float(np.mean(integrate(psd[..., mask], freqs[mask], axis=-1) / total))

    return band(1.0, 4.0), band(8.0, 13.0), band(13.0, 30.0)


def assess_stage(
    stage: StageSegment,
    config: AnalysisConfig,
    included_in_analysis: bool,
) -> QualityRow:
    """评估单个阶段是否可用于网络状态分析。"""
    data = stage.data_uv_proxy
    duration = data.shape[1] / config.sample_rate
    rail = float(np.mean(np.abs(data) >= (config.rail_adc / 8_388_608.0) * 0.98))
    diffs = np.diff(data, axis=1)
    flat = float(np.mean(np.abs(diffs) < 1e-12)) if diffs.size else 1.0
    abs_p99 = float(np.quantile(np.abs(data), 0.99))
    delta_p, alpha_p, beta_p = _relative_band_power(data, config.sample_rate)

    corr = np.corrcoef(data)
    n_ch = data.shape[0]
    upper = corr[np.triu_indices(n_ch, k=1)]
    max_corr = float(np.nanmax(np.abs(upper))) if upper.size else 1.0
    near_dups = int(np.sum(np.abs(upper) >= config.channel_corr_threshold))
    unique_enough = bool(n_ch >= config.min_unique_channels and near_dups == 0)

    reasons: list[str] = []
    warnings: list[str] = []
    if duration < config.min_stage_seconds_after_trim:
        reasons.append("duration_short")
    if rail > 0.02:
        reasons.append("rail_high")
    if flat > 0.05:
        reasons.append("flat_high")
    if abs_p99 < 1e-6:
        reasons.append("near_zero_signal")
    if not unique_enough:
        reasons.append("channel_collapse")
    if alpha_p < 0.03:
        warnings.append("low_alpha_power")
    if max_corr > 0.95:
        warnings.append("high_channel_corr")
    if not included_in_analysis and "channel_collapse" not in reasons:
        warnings.append("excluded_by_pair_completeness")

    return QualityRow(
        subject_id=stage.subject_id,
        stage_name=stage.stage_name,
        n_channels=n_ch,
        duration_s=float(duration),
        rail_rate=rail,
        flat_rate=flat,
        abs_p99=abs_p99,
        delta_rel_power=delta_p,
        alpha_rel_power=alpha_p,
        beta_rel_power=beta_p,
        max_channel_corr=max_corr,
        near_duplicate_pairs=near_dups,
        unique_enough=unique_enough,
        included_in_analysis=included_in_analysis,
        pass_qc=not reasons and included_in_analysis,
        fail_reasons=";".join(reasons),
        warnings=";".join(warnings),
    )


def assess_recording(recording: SubjectRecording) -> dict[str, object]:
    """记录级摘要。"""
    return {
        "subject_id": recording.subject_id,
        "n_samples": int(recording.data.shape[1]),
        "duration_s": float(recording.data.shape[1] / 250.0),
        "leading_zero_samples": recording.leading_zero_samples,
        "path": str(recording.path),
    }


def quality_rows_to_dicts(rows: list[QualityRow]) -> list[dict[str, object]]:
    """转为可写 CSV 的字典。"""
    return [asdict(row) for row in rows]
