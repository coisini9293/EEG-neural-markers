"""补充实验（L9）按实验二的口径重算，并与实验二做趋势一致性比较。

口径差异（写在这里，避免误读）：
- 实验二的听前段是整段游戏诱发（约 3 分钟）；后段是整段音乐。
- 补充实验的基线改为诱发段（induce，去掉首尾各 1 秒），与实验二的「游戏段」对齐；
  后段取刺激段 0–60 秒（full_0_60），并同时保留 10–40 秒（prim_10_40）作参考。
- 补充实验的 9 人在 27 个音乐轮和 9 个静默轮上计算，实验二是 1 人 54 个条件。

输出：
- results/self_eeg_20261125/l9_induce_baseline_rounds.csv：逐轮结果（新口径）
- results/self_eeg_20261125/trend_check_direction.csv：方向比例对比
- results/self_eeg_20261125/trend_check_factors.csv：T/R/B/D 各水平的综合分均值
- results/self_eeg_20261125/trend_check_tracks.csv：9 首歌的排序对比

描述性比较，不做显著性检验；多重比较问题见 exp3_multiple_comparison.py。
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "analysis"))

import rerun_unified_20261125 as rr  # noqa: E402
from l9_full_analysis import maybe_swap_int24_endian, score_round_from_markers  # noqa: E402

OUT = ROOT / "results" / "self_eeg_20261125"
DATA = ROOT / "data"

MARKERS = ["beta_alpha", "theta_alpha", "alpha_rel", "gamma_alpha", "gamma_beta", "alpha_db"]
WINDOWS = {"full_0_60": (0.0, 60.0), "prim_10_40": (10.0, 40.0)}
CODE_RE = re.compile(r"T(\d)R(\d)B(\d)D(\d)")
# 与 L9 排班表对应的 9 首代表曲（条件码 → 曲目编号），来自补充实验设计方案第 2.2 节
TRACK_CODES = {
    "M1": "T2R1B1D2", "M2": "T1R1B2D3", "M3": "T1R1B3D1",
    "M4": "T2R2B1D3", "M5": "T2R2B2D1", "M6": "T1R2B3D2",
    "M7": "T1R3B1D1", "M8": "T1R3B2D2", "M9": "T2R3B3D3",
}


def parse_code(code: str) -> dict[str, int]:
    """把条件码（如 T1R3B1D2）拆成四个参数的水平。"""
    m = CODE_RE.search(code)
    if m is None:
        raise ValueError(f"无法解析条件码：{code}")
    t, r, b, d = (int(x) for x in m.groups())
    return {"T": t, "R": r, "B": b, "D": d}


def compute_l9_rounds() -> pd.DataFrame:
    """用实验二的基线口径（诱发段）重算 9 人 × 4 轮。"""
    rows: list[dict] = []
    for sid, run_name in rr.L9_RUNS.items():
        run_dir = DATA / sid / run_name
        df = pd.read_csv(run_dir / "eeg_raw16ch.csv")
        ts = df["t_wall_ms"].to_numpy(dtype=np.float64)
        fs = float(len(df) / max((ts[-1] - ts[0]) / 1000.0, 1e-6))
        raw_int = df[[f"CH{i}" for i in range(1, 17)]].to_numpy(dtype=np.int64)
        raw, _swapped = maybe_swap_int24_endian(raw_int)
        cleaned, keep, _info = rr.preprocess(raw, fs)
        if len(keep) < 2:
            print(f"[{sid}] 好通道不足，跳过")
            continue

        sess = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
        lookup = {r["round_index"]: r for r in sess["rounds"]}
        for r_idx, r_meta in sorted(lookup.items()):
            g_ind = df[(df["round_index"] == r_idx) & (df["phase"] == "induce")]
            g_stim = df[(df["round_index"] == r_idx) & (df["phase"] == "stimulus")]
            if g_ind.empty or g_stim.empty:
                print(f"[{sid}] 第 {r_idx} 轮缺少诱发段或刺激段，跳过")
                continue

            t_ind = (g_ind["t_perf_ms"].to_numpy(float) - float(g_ind["t_perf_ms"].iloc[0])) / 1000.0
            idx_ind = g_ind.index[(t_ind >= 1.0) & (t_ind <= float(t_ind[-1]) - 1.0)].to_numpy()
            m_pre = rr.band_powers(cleaned[idx_ind], fs)
            t_stim = (g_stim["t_perf_ms"].to_numpy(float) - float(g_stim["t_perf_ms"].iloc[0])) / 1000.0
            stai_pre = (r_meta.get("stai_pre") or {}).get("total")
            stai_post = (r_meta.get("stai_post") or {}).get("total")
            if not m_pre:
                continue

            for wname, (w0, w1) in WINDOWS.items():
                idx_w = g_stim.index[(t_stim >= w0) & (t_stim <= w1)].to_numpy()
                m_post = rr.band_powers(cleaned[idx_w], fs)
                if not m_post:
                    continue
                scored = score_round_from_markers(m_pre, m_post, stai_pre, stai_post)
                if r_meta["condition_type"] == "music":
                    factors = parse_code(r_meta["condition_code"])
                else:  # 静默轮（条件码为 SIL）不带参数水平
                    factors = {"T": None, "R": None, "B": None, "D": None}
                row = {
                    "subject_id": sid,
                    "window": wname,
                    "round_index": int(r_idx),
                    "slot_id": r_meta["slot_id"],
                    "condition_code": r_meta["condition_code"],
                    "condition_type": r_meta["condition_type"],
                    **{f"f_{k}": v for k, v in factors.items()},
                    "stai_delta": scored["stai_delta"],
                    "eeg_core4_score": scored["eeg_core4_score"],
                }
                for m in MARKERS:
                    row[f"{m}_dir_log"] = scored[f"{m}_dir_log"]
                rows.append(row)
    return pd.DataFrame(rows)


def direction_table(l9: pd.DataFrame, exp2: pd.DataFrame) -> pd.DataFrame:
    """各标志朝安抚方向（dir_log > 0）的比例：实验二 vs 补充实验音乐轮 vs 静默轮。"""
    rows = []
    for m in MARKERS:
        col = f"{m}_dir_log"
        n2 = int(exp2[col].notna().sum())
        k2 = int((exp2[col] > 0).sum())
        for wname in WINDOWS:
            w = l9[l9["window"] == wname]
            mus = w[w["condition_type"] == "music"][col].dropna()
            sil = w[w["condition_type"] == "silence"][col].dropna()
            rows.append(
                {
                    "marker": m,
                    "window": wname,
                    "exp2_soothing": k2,
                    "exp2_n": n2,
                    "exp2_prop": round(k2 / n2, 3),
                    "l9_music_soothing": int((mus > 0).sum()),
                    "l9_music_n": int(len(mus)),
                    "l9_music_prop": round(float((mus > 0).mean()), 3),
                    "l9_silence_soothing": int((sil > 0).sum()),
                    "l9_silence_n": int(len(sil)),
                    "l9_silence_prop": round(float((sil > 0).mean()), 3),
                }
            )
    return pd.DataFrame(rows)


def factor_table(l9: pd.DataFrame, exp2: pd.DataFrame) -> pd.DataFrame:
    """T/R/B/D 各水平的综合分（eeg_core4_score）均值。

    L9 同时给出原始均值和被试内去均值（每人减去自己音乐轮的平均），
    后者与实验二「按条件比较」的含义更接近，且排除了人与人的差异。
    """
    music = l9[(l9["window"] == "full_0_60") & (l9["condition_type"] == "music")].copy()
    music["centered"] = music["eeg_core4_score"] - music.groupby("subject_id")["eeg_core4_score"].transform("mean")

    rows = []
    for factor in ["T", "R", "B", "D"]:
        e2 = exp2.copy()
        e2["lvl"] = e2["cond"].map(lambda c: parse_code(c)[factor])
        for lvl in sorted(e2["lvl"].unique()):
            s2 = e2.loc[e2["lvl"] == lvl, "eeg_core4_score"]
            s9 = music.loc[music[f"f_{factor}"] == lvl]
            rows.append(
                {
                    "factor": factor,
                    "level": int(lvl),
                    "exp2_mean_W1": round(float(s2.mean()), 2),
                    "exp2_n_conditions": int(len(s2)),
                    "l9_mean_raw": round(float(s9["eeg_core4_score"].mean()), 2),
                    "l9_mean_centered": round(float(s9["centered"].mean()), 2),
                    "l9_n_rounds": int(len(s9)),
                }
            )
    return pd.DataFrame(rows)


def track_table(l9: pd.DataFrame, exp2: pd.DataFrame) -> pd.DataFrame:
    """9 首歌：实验二的 W1 vs 补充实验（新口径）的综合分均值，并算 Spearman。"""
    rows = []
    for track, code in TRACK_CODES.items():
        e2 = exp2.loc[exp2["cond"] == code, "eeg_core4_score"]
        row = {"track": track, "code": code, "exp2_W1": round(float(e2.iloc[0]), 2)}
        for wname in WINDOWS:
            s = l9[(l9["window"] == wname) & (l9["condition_code"] == code) & (l9["condition_type"] == "music")]
            row[f"l9_{wname}_mean"] = round(float(s["eeg_core4_score"].mean()), 2)
        rows.append(row)
    out = pd.DataFrame(rows)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    l9 = compute_l9_rounds()
    l9.to_csv(OUT / "l9_induce_baseline_rounds.csv", index=False, encoding="utf-8-sig")

    exp2 = pd.read_csv(OUT / "exp2_conditions.csv")

    direction = direction_table(l9, exp2)
    direction.to_csv(OUT / "trend_check_direction.csv", index=False, encoding="utf-8-sig")

    factors = factor_table(l9, exp2)
    factors.to_csv(OUT / "trend_check_factors.csv", index=False, encoding="utf-8-sig")

    tracks = track_table(l9, exp2)
    tracks.to_csv(OUT / "trend_check_tracks.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)

    print("== 1. 方向比例（dir_log > 0 即朝安抚方向）==")
    print(direction.to_string(index=False))

    print("\n== 2. T/R/B/D 各水平的综合分均值（W1）==")
    print(factors.to_string(index=False))

    print("\n== 3. 9 首歌：实验二 W1 vs 补充实验综合分 ==")
    print(tracks.to_string(index=False))
    for wname in WINDOWS:
        col = f"l9_{wname}_mean"
        rho, p = spearmanr(tracks["exp2_W1"], tracks[col])
        print(f"Spearman（{wname}）：rho = {rho:.2f}，p = {p:.3f}（n = 9，仅作描述）")

    print(f"\n已写入：{OUT}")


if __name__ == "__main__":
    main()
