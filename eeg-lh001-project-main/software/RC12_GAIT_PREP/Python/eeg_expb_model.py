"""实验B · 双输出贝叶斯响应模型（规定 §七），V1/V2 × 实测/提示词输入。

    y* = φ(x,c)ᵀ(βy + b_iy) + εy        主观改善（静默校正后）
    z* = φ(x,c)ᵀ(βz + b_iz) + εz        θ/α 方向化改善（静默校正后）

实现：把 (y 系数, z 系数) 拼成 2p 维高斯参数 θ，先验 N(μ0, Σ0)；每条观测是 θ 的线性观测，
用逐个标量观测的卡尔曼式更新（不需要矩阵求逆）。
- V1：Σ0 中 y、z 系数无相关（跨输出共享关闭）→ z 观测不影响 y 预测；
- V2：Σ0 中同位系数有相关 ρ_i（跨输出共享打开）→ z 观测可调整 y 系数。

超参（先验、相关、噪声、标准化）全部来自冻结配置 model 段，本文件不含数值常数。
开发集尚未估计时它们是占位草案（见 expb_freeze.json）。

前瞻约束（§五）：预测第 k 轮只允许使用 order < k 的历史；assert_no_future 强制检查。
"""
from __future__ import annotations

import hashlib
import json
import math
from statistics import NormalDist
from typing import Any, Mapping, Sequence

import numpy as np

VARIANTS: tuple[str, ...] = ("V1", "V2")
INPUT_VERSIONS: tuple[str, ...] = ("measured", "prompt")


def canonical_json(value: Any) -> str:
    """规范化 JSON：键排序、浮点保留 12 位有效数字，保证相同内容得到相同哈希。"""
    def norm(v: Any) -> Any:
        if v is None or isinstance(v, bool):
            return v
        if isinstance(v, (int, np.integer)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            return float(f"{float(v):.12g}") if math.isfinite(float(v)) else None
        if isinstance(v, np.ndarray):
            return [norm(x) for x in v.tolist()]
        if isinstance(v, Mapping):
            return {str(k): norm(v[k]) for k in sorted(v, key=str)}
        if isinstance(v, (list, tuple)):
            return [norm(x) for x in v]
        return v
    return json.dumps(norm(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def hash_object(obj: Any) -> str:
    """'sha256:<hex>'，对规范化 JSON 取哈希。"""
    return "sha256:" + hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def normal_quantile(p: float) -> float:
    """标准正态分位数（标准库 NormalDist，确定且精确）。"""
    if not 0.0 < p < 1.0:
        raise ValueError(f"normal_quantile: p 必须在 (0,1)，得到 {p}")
    return NormalDist().inv_cdf(p)


def validate_model(model: Mapping[str, Any]) -> None:
    """模型配置不合法直接抛错（正式运行前就应暴露）。"""
    p = len(model["features"])
    lens = [model["prior_mean"]["y"], model["prior_mean"]["z"], model["prior_sd"]["y"],
            model["prior_sd"]["z"], model["cross_corr"]["V1"], model["cross_corr"]["V2"]]
    if any(len(a) != p for a in lens):
        raise ValueError("模型配置：先验/相关系数长度必须等于特征数")
    if any(not s > 0 for s in [*model["prior_sd"]["y"], *model["prior_sd"]["z"]]):
        raise ValueError("模型配置：prior_sd 必须为正")
    if any(not abs(r) < 1 for r in [*model["cross_corr"]["V1"], *model["cross_corr"]["V2"]]):
        raise ValueError("模型配置：cross_corr 必须在 (-1,1)")
    if not (model["noise_sd"]["y"] > 0 and model["noise_sd"]["z"] > 0):
        raise ValueError("模型配置：noise_sd 必须为正")
    if not 0 < model["interval_mass"] < 1:
        raise ValueError("模型配置：interval_mass 必须在 (0,1)")
    expected = 5 if model.get("include_TxD_interaction") else 4
    if p != expected:
        raise ValueError(f"模型配置：特征数应为 {expected}（interaction={model.get('include_TxD_interaction')}）")


def build_features(model: Mapping[str, Any], input_version: str, x: Mapping[str, Any], pre_score: float) -> list[float]:
    """φ(x,c)：截距 + 标准化 x_T、x_D + 标准化听前评分（可选 T×D 交互）。"""
    std = model["standardization"]
    xs = x.get(input_version)
    if not xs:
        raise ValueError(f"缺少输入版本 {input_version} 的 x")
    z_t = (xs["T"] - std[input_version]["x_T"]["mean"]) / std[input_version]["x_T"]["sd"]
    z_d = (xs["D"] - std[input_version]["x_D"]["mean"]) / std[input_version]["x_D"]["sd"]
    z_pre = (pre_score - std["pre_score"]["mean"]) / std["pre_score"]["sd"]
    phi = [1.0, z_t, z_d, z_pre]
    if model.get("include_TxD_interaction"):
        phi.append(z_t * z_d)
    return phi


def _prior_state(model: Mapping[str, Any], variant: str) -> tuple[np.ndarray, np.ndarray]:
    p = len(model["features"])
    m = np.array([*model["prior_mean"]["y"], *model["prior_mean"]["z"]], dtype=float)
    cov = np.zeros((2 * p, 2 * p))
    rho = model["cross_corr"][variant]
    for i in range(p):
        sy, sz = model["prior_sd"]["y"][i], model["prior_sd"]["z"][i]
        cov[i, i] = sy * sy
        cov[p + i, p + i] = sz * sz
        cov[i, p + i] = cov[p + i, i] = rho[i] * sy * sz
    return m, cov


def _update_scalar(m: np.ndarray, cov: np.ndarray, h: np.ndarray, obs: float, noise_var: float):
    """一条标量观测 obs = hᵀθ + ε，ε~N(0, noise_var) 的卡尔曼式更新；返回新数组，不改原数组。"""
    ph = cov @ h
    s = noise_var + float(h @ ph)
    resid = obs - float(h @ m)
    return m + ph / s * resid, cov - np.outer(ph, ph) / s


def assert_no_future(history: Sequence[Mapping[str, Any]], candidate_order: int) -> None:
    """历史中不得出现 order ≥ 候选轮的记录（§五、§十五）。"""
    bad = [h for h in history if not h["order"] < candidate_order]
    if bad:
        raise ValueError(f"前瞻违规：历史包含 order ≥ {candidate_order} 的轮次 " + ",".join(b["round_id"] for b in bad))


def fit_posterior(model: Mapping[str, Any], variant: str, input_version: str,
                  history: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """用历史观测得到后验。y_star 为 None → 该轮问卷缺失不更新；z_star 为 None → EEG 不可用跳过。"""
    p = len(model["features"])
    m, cov = _prior_state(model, variant)
    n_y = n_z = 0
    zeros = np.zeros(p)
    for h in history:
        phi = np.array(build_features(model, input_version, h["x"], h["pre_score"]))
        if h.get("y_star") is not None and math.isfinite(h["y_star"]):
            m, cov = _update_scalar(m, cov, np.concatenate([phi, zeros]), float(h["y_star"]), model["noise_sd"]["y"] ** 2)
            n_y += 1
        if h.get("z_star") is not None and math.isfinite(h["z_star"]) and h.get("z_weight", 0) > 0:
            m, cov = _update_scalar(m, cov, np.concatenate([zeros, phi]), float(h["z_star"]),
                                    model["noise_sd"]["z"] ** 2 / h["z_weight"])
            n_z += 1
    return {"m": m, "P": cov, "n_y_obs": n_y, "n_z_obs": n_z}


def predict_y(model: Mapping[str, Any], variant: str, input_version: str,
              history: Sequence[Mapping[str, Any]], candidate: Mapping[str, Any]) -> dict[str, Any]:
    """对候选轮做前瞻预测：均值、标准差与中心分位区间。"""
    assert_no_future(history, candidate["order"])
    p = len(model["features"])
    post = fit_posterior(model, variant, input_version, history)
    phi = np.array(build_features(model, input_version, candidate["x"], candidate["pre_score"]))
    mean = float(phi @ post["m"][:p])
    sd = math.sqrt(float(phi @ post["P"][:p, :p] @ phi) + model["noise_sd"]["y"] ** 2)
    zq = normal_quantile(0.5 + model["interval_mass"] / 2)
    return {
        "variant": variant, "input_version": input_version, "mean": mean, "sd": sd,
        "lo": mean - zq * sd, "hi": mean + zq * sd, "mass": model["interval_mass"],
        "n_history_rounds": len(history), "n_y_obs": post["n_y_obs"], "n_z_obs": post["n_z_obs"],
        "history_round_ids": [h["round_id"] for h in history],
        "coef_y": post["m"][:p].tolist(), "coef_z": post["m"][p:].tolist(),
    }


def predict_all(model: Mapping[str, Any], model_version: str, history: Sequence[Mapping[str, Any]],
                candidate: Mapping[str, Any], silence_ref: Mapping[str, Any]) -> list[dict[str, Any]]:
    """同一候选轮同时给出 V1/V2 × measured/prompt 四路预测，并附模型快照哈希。

    silence_ref 仅用于把 y* 还原到原始 y 刻度（两个变体共用同一静默参照，§十五）。
    """
    assert_no_future(history, candidate["order"])
    params_hash = hash_object(model)
    results: list[dict[str, Any]] = []
    for variant in VARIANTS:
        for input_version in INPUT_VERSIONS:
            pred = predict_y(model, variant, input_version, history, candidate)
            snapshot = {
                "model_version": model_version, "params_hash": params_hash, "variant": variant,
                "input_version": input_version, "candidate_round_id": candidate["round_id"],
                "history_round_ids": pred["history_round_ids"], "silence_ref": dict(silence_ref),
                "coef_y": pred["coef_y"], "coef_z": pred["coef_z"],
            }
            results.append({
                **pred,
                "raw_mean": pred["mean"] + silence_ref["y"],
                "raw_lo": pred["lo"] + silence_ref["y"],
                "raw_hi": pred["hi"] + silence_ref["y"],
                "model_version": model_version,
                "snapshot_hash": hash_object(snapshot),
            })
    return results


def score_prediction(pred: Mapping[str, Any], y_star_actual: float | None) -> dict[str, Any]:
    """揭示实际 y* 后计分；标签缺失时不伪造。"""
    if y_star_actual is None or not math.isfinite(y_star_actual):
        return {"y_star_actual": None, "signed_error": None, "abs_error": None, "in_interval": None}
    signed = y_star_actual - pred["mean"]
    return {
        "y_star_actual": y_star_actual, "signed_error": signed, "abs_error": abs(signed),
        "in_interval": pred["lo"] <= y_star_actual <= pred["hi"],
    }
