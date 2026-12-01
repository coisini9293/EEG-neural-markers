"""重复测量 ANOVA / GG 校正 / Pearson / G*Power 近似。"""

from __future__ import annotations

import numpy as np
from scipy import stats


def repeated_measures_anova(data: np.ndarray) -> dict:
    """功能：单因素重复测量方差分析。data shape = (n_subjects, n_conditions)。"""
    n, k = data.shape
    grand = data.mean()
    subject_means = data.mean(axis=1, keepdims=True)
    cond_means = data.mean(axis=0, keepdims=True)
    ss_cond = n * np.sum((cond_means - grand) ** 2)
    ss_error = np.sum((data - subject_means - cond_means + grand) ** 2)
    df_cond = k - 1
    df_error = (k - 1) * (n - 1)
    ms_cond = ss_cond / df_cond
    ms_error = ss_error / max(df_error, 1)
    f_stat = ms_cond / max(ms_error, 1e-12)
    p_value = float(1 - stats.f.cdf(f_stat, df_cond, df_error))
    partial_eta2 = float(ss_cond / (ss_cond + ss_error + 1e-12))
    return {
        "F": float(f_stat),
        "df_condition": int(df_cond),
        "df_error": int(df_error),
        "p": p_value,
        "partial_eta_squared": partial_eta2,
    }


def greenhouse_geisser_epsilon(data: np.ndarray) -> float:
    """功能：估计 Greenhouse-Geisser ε。"""
    _, k = data.shape
    centered = np.asarray(data, dtype=np.float64) - data.mean(axis=1, keepdims=True)
    covariance = np.cov(centered, rowvar=False)
    # 在差分对比空间估计球形性，避免直接用奇异对比矩阵连乘
    contrast = np.eye(k) - np.ones((k, k)) / k
    q, _ = np.linalg.qr(contrast)
    basis = q[:, : k - 1]
    s_star = basis.T @ covariance @ basis
    tr = float(np.trace(s_star))
    tr2 = float(np.trace(s_star @ s_star))
    eps = (tr**2) / ((k - 1) * tr2 + 1e-12)
    return float(np.clip(eps, 1.0 / (k - 1), 1.0))


def apply_gg_correction(anova: dict, epsilon: float) -> dict:
    """功能：对自由度做 GG 校正并重算 p。"""
    df1 = anova["df_condition"] * epsilon
    df2 = anova["df_error"] * epsilon
    return {
        "epsilon": float(epsilon),
        "df_condition_corr": float(df1),
        "df_error_corr": float(df2),
        "p_gg": float(1 - stats.f.cdf(anova["F"], df1, df2)),
        "partial_eta_squared": anova["partial_eta_squared"],
        "F": anova["F"],
    }


def pearson_with_ci(x: np.ndarray, y: np.ndarray, alpha: float = 0.05) -> dict:
    """功能：Pearson 相关及近似 95% 置信区间。"""
    r, p = stats.pearsonr(x, y)
    n = len(x)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    se = 1 / np.sqrt(max(n - 3, 1))
    zcrit = stats.norm.ppf(1 - alpha / 2)
    lo, hi = np.tanh(z - zcrit * se), np.tanh(z + zcrit * se)
    return {"r": float(r), "p": float(p), "ci95": [float(lo), float(hi)], "n": int(n)}


def holm_adjust(p_values: list[float]) -> list[float]:
    """功能：Holm 校正，返回与输入同序的校正 p。"""
    values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(values)
    adjusted_sorted = np.maximum.accumulate(
        (len(values) - np.arange(len(values))) * values[order]
    )
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted.tolist()


def mauchly_sphericity(data: np.ndarray) -> dict[str, float]:
    """功能：Mauchly 球形性检验。data shape = (n_subjects, n_conditions)。"""
    n, k = data.shape
    d = k - 1
    if d < 2:
        return {"W": 1.0, "chi_square": 0.0, "df": 0.0, "p": 1.0}
    q, _ = np.linalg.qr(np.eye(k) - np.ones((k, k)) / k)
    basis = q[:, :d]
    covariance = np.cov(data, rowvar=False)
    projected = basis.T @ covariance @ basis
    w = float(np.linalg.det(projected) / ((np.trace(projected) / d) ** d))
    correction = 1.0 - (2.0 * d * d + d + 2.0) / (6.0 * d * (n - 1))
    chi_square = float(-(n - 1) * correction * np.log(max(w, 1e-300)))
    df = d * (d + 1) / 2.0 - 1.0
    p_value = float(stats.chi2.sf(chi_square, df))
    return {"W": w, "chi_square": chi_square, "df": float(df), "p": p_value}


def gpower_required_n(
    effect_f: float = 0.25,
    alpha: float = 0.05,
    power: float = 0.80,
    n_measurements: int = 4,
    corr: float = 0.5,
    epsilon: float = 0.75,
) -> dict:
    """功能：被试内 RM-ANOVA 先验样本量近似。"""
    df_num = (n_measurements - 1) * epsilon
    best_n = None
    for n in range(n_measurements + 2, 200):
        df_den = (n - 1) * (n_measurements - 1) * epsilon
        f_eff = effect_f * np.sqrt(n_measurements / (1 - corr))
        nc = n * (f_eff**2) * n_measurements
        fcrit = stats.f.ppf(1 - alpha, df_num, df_den)
        pow_est = float(1 - stats.ncf.cdf(fcrit, df_num, df_den, nc))
        if pow_est >= power:
            best_n = n
            break
    return {
        "effect_size_f": effect_f,
        "alpha": alpha,
        "power_target": power,
        "n_measurements": n_measurements,
        "corr_among_rm": corr,
        "epsilon": epsilon,
        "required_n": int(best_n) if best_n is not None else None,
    }
