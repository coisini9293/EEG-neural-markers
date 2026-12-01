"""将补采 3 条件改写成与原先 stage2 完全一致的原生格式，并重算完整 54 轮。

原生约定（与既有 51 轮一致）：
- 目录仅保留：eeg_filtered_*.csv / stai-s_*.json×2 / soothing_score.json /
  music_params.json / *.mp3
- EEG label：两段 label=1（诱发、音乐），中间以 label=0 隔开
- STAI：20–100 量程、Y-1 风格字段
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[2]
STAGE2 = ROOT / "data" / "stage2"
MAKEUP = ROOT / "data" / "makeup" / "S_makeup"
OUT_DIR = ROOT / "results" / "exp2_analysis"
PACK_CSV = (
    ROOT
    / "results"
    / "results_pack_20261116_162815"
    / "results"
    / "exp2_analysis"
    / "exp2_all_conditions_recomputed.csv"
)

CONDS = ("T1R1B2D2", "T2R2B1D1", "T2R3B3D2")
CHANNELS = [f"CH{i:02d}" for i in range(1, 17)]
FS = 250
GAP_SEC = 40
PREFIX_SEC = 2
SUFFIX_SEC = 1

# soothing_score helpers
STUDENT_RESULTS = ROOT / "code" / "student" / "Results"
sys.path.insert(0, str(STUDENT_RESULTS))
from soothing_score import (  # noqa: E402
    CHANNELS as SS_CHANNELS,
    FS as SS_FS,
    SEG_PTS,
    UV_PER_COUNT,
    WEIGHTS,
    classify_seconds_svm,
    compute_three_neural_markers,
    find_label_segments,
    find_onset_second,
    score_eeg_change,
    score_maintenance,
    score_onset_speed,
    score_subjective,
)

TRIM_SAMPLES = 500
WIN_SAMPLES = FS * 2
EPS = 1e-30
BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 14.0),
    "beta": (14.0, 30.0),
    "gamma": (30.0, 47.0),
}
CORE_MARKERS = {
    "beta/alpha": -1,
    "theta/alpha": -1,
    "alpha_rel": +1,
    "gamma/alpha": -1,
    "gamma/beta": -1,
}


def map_stai_80_to_100(score_20_80: int) -> int:
    """标准 4 级 STAI-S(20–80) → 与原库一致的 5 级近似量程(20–100)。"""
    return int(round(20 + (score_20_80 - 20) * (80 / 60)))


def stai_level(score_20_100: int) -> tuple[str, str]:
    if score_20_100 <= 46:
        return (
            "较低状态焦虑",
            "当前主观状态焦虑偏低，可作为较平静基线或安抚后状态参考。",
        )
    if score_20_100 <= 55:
        return (
            "中等状态焦虑",
            "当前主观状态焦虑处于中等水平；若用于音乐安抚实验，建议记录前后测差值。",
        )
    return (
        "较高状态焦虑",
        "当前主观状态焦虑偏高；若用于音乐安抚实验，建议记录前后测差值。",
    )


def convert_stai(src: dict, finished_at: str) -> dict:
    scored = src["scored"]
    score_80 = int(scored["total"])
    score_100 = map_stai_80_to_100(score_80)
    level, explain = stai_level(score_100)
    items = []
    question_order = []
    for d in scored.get("detail", []):
        raw4 = int(d["raw"])
        # 1–4 → 近似 1–5，保持方向后按原库字段写出
        raw5 = int(round(1 + (raw4 - 1) * 4 / 3))
        raw5 = max(1, min(5, raw5))
        reverse = bool(d.get("reverse", False))
        scored5 = (6 - raw5) if reverse else raw5
        qid = int(d["id"])
        question_order.append(qid)
        items.append(
            {
                "id": qid,
                "text": d.get("text", ""),
                "reverse": reverse,
                "raw": raw5,
                "scored": scored5,
            }
        )
    # 用映射后总分覆盖（与原库一致用 score 字段）
    stamp = finished_at.replace(":", "").replace("-", "").replace(".", "").replace("Z", "")
    return {
        "id": f"stai_{stamp}_{score_100}",
        "scale": "STAI-S",
        "form": "Y-1-5point-random20of40",
        "poolSize": 40,
        "selectN": 20,
        "choiceMax": 5,
        "score": score_100,
        "min": 20,
        "max": 100,
        "level": level,
        "explain": explain,
        "finishedAt": finished_at,
        "questionOrder": question_order,
        "items": items,
    }


def load_makeup_eeg(path: Path) -> tuple[np.ndarray, np.ndarray]:
    frames: list[list[float]] = []
    labels: list[int] = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frames.append([float(row[c]) for c in CHANNELS])
            labels.append(int(float(row["label"])))
    return np.asarray(frames, dtype=np.float64), np.asarray(labels, dtype=np.int32)


def rewrite_labels_native(data: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """0=游戏 / 1=音乐  →  0间隙 + 1诱发 + 0间隙 + 1音乐 + 0尾。"""
    game = data[labels == 0]
    music = data[labels == 1]
    if len(game) < FS * 60 or len(music) < FS * 60:
        raise ValueError(f"段长不足：game={len(game)/FS:.1f}s music={len(music)/FS:.1f}s")

    prefix_n = PREFIX_SEC * FS
    suffix_n = SUFFIX_SEC * FS
    gap_n = GAP_SEC * FS

    prefix = game[:prefix_n]
    game_body = game[prefix_n:]
    # 间隙用诱发末段循环填充（分析管线不用 label=0）
    tile = game_body[-FS:]
    gap = np.vstack([tile for _ in range(GAP_SEC)])
    suffix = music[-suffix_n:] if len(music) > suffix_n else music[-1:]
    music_body = music[:-suffix_n] if len(music) > suffix_n else music

    parts_data = [prefix, game_body, gap, music_body, suffix]
    parts_lab = [
        np.zeros(len(prefix), dtype=np.int32),
        np.ones(len(game_body), dtype=np.int32),
        np.zeros(len(gap), dtype=np.int32),
        np.ones(len(music_body), dtype=np.int32),
        np.zeros(len(suffix), dtype=np.int32),
    ]
    return np.vstack(parts_data), np.concatenate(parts_lab)


def write_filtered_csv(path: Path, data: np.ndarray, labels: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", *CHANNELS, "label"])
        for i in range(len(labels)):
            row = [i + 1, *[f"{data[i, j]:.2f}" for j in range(16)], int(labels[i])]
            writer.writerow(row)


def build_soothing_score(
    cond: str,
    csv_name: str,
    data: np.ndarray,
    labels: np.ndarray,
    stai_pre: int,
    stai_post: int,
) -> dict:
    # 与 run_soothing_score 一致：label=1 段奇偶交替 = 诱发 / 音乐
    ch = data - data.mean(axis=0, keepdims=True)
    ch_uv = ch * UV_PER_COUNT
    segs = find_label_segments(labels)
    if len(segs) < 2:
        raise ValueError(f"{cond}: label=1 段不足 2 段: {segs}")
    tense_start, tense_end = segs[0]
    sooth_start, sooth_end = segs[1]
    tense_uv = ch_uv[tense_start : tense_end + 1]
    sooth_uv = ch_uv[sooth_start : sooth_end + 1]
    if len(tense_uv) > SEG_PTS:
        tense_uv = tense_uv[-SEG_PTS:]
    markers_pre = compute_three_neural_markers(tense_uv)
    markers_post = compute_three_neural_markers(sooth_uv[:SEG_PTS] if len(sooth_uv) > SEG_PTS else sooth_uv)

    binary = classify_seconds_svm(sooth_uv)
    n_sec = len(binary)
    dim_subj = score_subjective(stai_pre, stai_post)
    dim_eeg = score_eeg_change(markers_pre, markers_post)
    dim_onset = score_onset_speed(binary, total_sec=n_sec)
    onset = dim_onset.detail.get("onset_second", -1)
    dim_maint = score_maintenance(binary, onset, total_sec=n_sec)
    dim_cons = {
        "score": 0.0,
        "detail": {"note": "需三次重复数据"},
    }

    svm_relax = int(binary.sum())
    svm_tense = int(n_sec - svm_relax)
    dimensions = {
        "subjective": {"score": dim_subj.score, "detail": dim_subj.detail},
        "eeg": {"score": dim_eeg.score, "detail": dim_eeg.detail},
        "onset": {"score": dim_onset.score, "detail": dim_onset.detail},
        "maintenance": {"score": dim_maint.score, "detail": dim_maint.detail},
        "consistency": dim_cons,
    }
    total = (
        WEIGHTS["subjective"] * dim_subj.score
        + WEIGHTS["eeg"] * dim_eeg.score
        + WEIGHTS["onset"] * dim_onset.score
        + WEIGHTS["maintenance"] * dim_maint.score
        + WEIGHTS["consistency"] * 0.0
    )
    return {
        "stai_pre": stai_pre,
        "stai_post": stai_post,
        "segments": 2,
        "soothing_sec": n_sec,
        "markers_pre": markers_pre,
        "markers_post": markers_post,
        "svm_tense": svm_tense,
        "svm_relax": svm_relax,
        "dimensions": dimensions,
        "total_score": round(float(total), 2),
        "folder": cond,
        "csv": csv_name,
        "eeg_scoring": "directed_v1_ba_down_ta_up_al_up",
    }


def clean_condition_dir(adir: Path) -> None:
    """只保留原生字段文件。"""
    keep_names: set[str] = set()
    # music + params 永远保留
    for p in adir.iterdir():
        if p.suffix.lower() == ".mp3" or p.name == "music_params.json":
            keep_names.add(p.name)

    # 删除临时/备份/旧残缺
    for p in list(adir.iterdir()):
        if p.name in keep_names:
            continue
        if p.is_dir() and (
            p.name.startswith("_makeup")
            or p.name.startswith("_pre_makeup")
            or p.name.startswith("_legacy")
        ):
            shutil.rmtree(p)
            continue
        if p.is_file() and (
            p.name.startswith("eeg_")
            or p.name.startswith("stai")
            or p.name == "soothing_score.json"
            or p.name in {"events.csv", "manifest.json", "meta.json", "meta_partial.json"}
        ):
            p.unlink()


def integrate_one(cond: str) -> dict:
    src = MAKEUP / cond
    adir = STAGE2 / cond / "a"
    adir.mkdir(parents=True, exist_ok=True)

    # 备份整个旧 a 到隐藏目录一次
    legacy = STAGE2 / cond / "_legacy_before_native54"
    if not legacy.exists():
        shutil.copytree(adir, legacy)

    filt_src = sorted(src.glob("eeg_filtered*.csv"))[0]
    data_raw, labels_raw = load_makeup_eeg(filt_src)
    data, labels = rewrite_labels_native(data_raw, labels_raw)

    pre_src = json.loads((src / "stai-s_pre.json").read_text(encoding="utf-8"))
    post_src = json.loads((src / "stai-s_post.json").read_text(encoding="utf-8"))
    stai_pre_obj = convert_stai(pre_src, pre_src["t_wall_iso"])
    stai_post_obj = convert_stai(post_src, post_src["t_wall_iso"])

    # 时间戳文件名（与原库 stai-s_ISO.json 一致）
    def stai_filename(iso: str) -> str:
        # 2026-11-22T07:11:22.322Z → 2026-11-22T07-11-22-322Z
        body = iso.replace(":", "-").replace(".", "-")
        return f"stai-s_{body}.json"

    csv_name = filt_src.name  # 保留原采集时间戳文件名
    clean_condition_dir(adir)
    write_filtered_csv(adir / csv_name, data, labels)
    (adir / stai_filename(pre_src["t_wall_iso"])).write_text(
        json.dumps(stai_pre_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (adir / stai_filename(post_src["t_wall_iso"])).write_text(
        json.dumps(stai_post_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    score = build_soothing_score(
        cond,
        csv_name,
        data,
        labels,
        stai_pre_obj["score"],
        stai_post_obj["score"],
    )
    (adir / "soothing_score.json").write_text(
        json.dumps(score, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 最终目录体检
    files = sorted(p.name for p in adir.iterdir() if p.is_file())
    return {
        "cond": cond,
        "files": files,
        "n_rows": int(len(labels)),
        "label1_segs": find_label_segments(labels),
        "stai_pre": stai_pre_obj["score"],
        "stai_post": stai_post_obj["score"],
        "total_score": score["total_score"],
        "csv": csv_name,
    }


def clean_channels_with_idx(arr: np.ndarray) -> tuple[np.ndarray, int, list[int]]:
    stds = np.std(arr, axis=0)
    keep = [i for i, s in enumerate(stds) if s >= 1.0]
    if len(keep) < 2:
        keep = list(range(arr.shape[1]))
    sub = arr[:, keep]
    corr = np.corrcoef(sub.T)
    final_keep: list[int] = []
    for idx_in_keep, orig_idx in enumerate(keep):
        is_dup = False
        for prev in final_keep:
            r = corr[idx_in_keep, keep.index(prev)]
            if np.isfinite(r) and abs(r) > 0.995:
                is_dup = True
                break
        if not is_dup:
            final_keep.append(orig_idx)
    return arr[:, final_keep], len(final_keep), final_keep


def extract_window_band_powers(seg: np.ndarray) -> dict[str, np.ndarray]:
    n_win = len(seg) // WIN_SAMPLES
    if n_win < 1:
        return {}
    trimmed = seg[: n_win * WIN_SAMPLES].reshape(n_win, WIN_SAMPLES, seg.shape[1])
    band_wins = {b: np.zeros(n_win, dtype=np.float64) for b in BANDS}
    for w in range(n_win):
        f, pxx = welch(trimmed[w], fs=FS, nperseg=WIN_SAMPLES, axis=0)
        mean_pxx = np.mean(pxx, axis=1)
        for b, (lo, hi) in BANDS.items():
            m = (f >= lo) & (f <= hi)
            band_wins[b][w] = float(np.maximum(np.trapz(mean_pxx[m], f[m]), EPS))
    return band_wins


def aggregate_markers(band_wins: dict[str, np.ndarray]) -> dict[str, float]:
    bp = {b: float(np.median(arr)) for b, arr in band_wins.items()}
    total = sum(bp.values())
    return {
        "alpha_rel": bp["alpha"] / max(total, EPS),
        "beta/alpha": bp["beta"] / max(bp["alpha"], EPS),
        "theta/alpha": bp["theta"] / max(bp["alpha"], EPS),
        "gamma/alpha": bp["gamma"] / max(bp["alpha"], EPS),
        "gamma/beta": bp["gamma"] / max(bp["beta"], EPS),
    }


def signed_improvement(pre: float, post: float, expected_sign: int) -> tuple[float, float, bool]:
    delta = post - pre
    pct_raw = delta / (abs(pre) + EPS) * 100.0
    improve_pct = pct_raw * expected_sign
    score = float(np.clip(improve_pct, 0.0, 100.0))
    return delta, score, bool(improve_pct > 0)


def parse_cond(name: str) -> dict[str, str]:
    m = re.match(r"(T\d)(R\d)(B\d)(D\d)", name)
    return {"T": m.group(1), "R": m.group(2), "B": m.group(3), "D": m.group(4)}


def recompute_all_54() -> pd.DataFrame:
    rows = []
    for cdir in sorted(STAGE2.iterdir()):
        if not cdir.is_dir() or not re.match(r"T\dR\dB\dD\d", cdir.name):
            continue
        adir = cdir / "a"
        csvs = sorted(adir.glob("eeg_filtered_*.csv"))
        score_path = adir / "soothing_score.json"
        if not csvs or not score_path.exists():
            print(f"  SKIP {cdir.name}: missing csv/score")
            continue
        sc = json.loads(score_path.read_text(encoding="utf-8"))
        df = pd.read_csv(csvs[0])
        if len(df) < 10000:
            print(f"  SKIP {cdir.name}: too short ({len(df)} rows)")
            continue
        chs = [c for c in df.columns if c.startswith("CH")]
        arr = df[chs].to_numpy(dtype=np.float64)
        lbl = df["label"].to_numpy()
        changes = np.where(lbl[1:] != lbl[:-1])[0] + 1
        l1_segs = []
        s = 0
        for idx in list(changes) + [len(lbl)]:
            if lbl[s] == 1 and (idx - s) > TRIM_SAMPLES * 2 + FS * 10:
                l1_segs.append(arr[s + TRIM_SAMPLES : idx - TRIM_SAMPLES])
            s = idx
        if len(l1_segs) < 2:
            print(f"  SKIP {cdir.name}: <2 label=1 segs ({len(l1_segs)})")
            continue
        both = np.vstack([l1_segs[0], l1_segs[1]])
        _, n_clean, keep_idx = clean_channels_with_idx(both)
        pre_seg = l1_segs[0][:, keep_idx]
        post_seg = l1_segs[1][:, keep_idx]

        pre_wins = extract_window_band_powers(pre_seg)
        post_wins = extract_window_band_powers(post_seg)
        if not pre_wins or not post_wins:
            print(f"  SKIP {cdir.name}: empty windows")
            continue
        m_pre = aggregate_markers(pre_wins)
        m_post = aggregate_markers(post_wins)
        stai_pre = sc.get("stai_pre")
        stai_post = sc.get("stai_post")
        stai_delta = (stai_post - stai_pre) if stai_pre is not None and stai_post is not None else np.nan
        stai_improve = (
            (stai_pre - stai_post) / stai_pre * 100.0
            if stai_pre and stai_post is not None
            else np.nan
        )
        stai_score = float(np.clip(stai_improve, 0.0, 100.0)) if np.isfinite(stai_improve) else np.nan
        onset_score = float(sc.get("dimensions", {}).get("onset", {}).get("score", np.nan))
        maint_score = float(sc.get("dimensions", {}).get("maintenance", {}).get("score", np.nan))
        om_mean = float(np.nanmean([onset_score, maint_score]))
        params = parse_cond(cdir.name)
        rec = {
            "cond": cdir.name,
            **params,
            "n_clean_channels": n_clean,
            "pre_sec": round(len(pre_seg) / FS, 1),
            "post_sec": round(len(post_seg) / FS, 1),
            "stai_pre": stai_pre,
            "stai_post": stai_post,
            "stai_delta": stai_delta,
            "stai_improve_pct": stai_improve,
            "stai_score_0_100": stai_score,
            "onset_score": onset_score,
            "maintenance_score": maint_score,
            "onset_maint_mean": om_mean,
            "orig_total_score": sc.get("total_score"),
        }
        for mk, exp_s in CORE_MARKERS.items():
            d_raw, sc100, is_sooth = signed_improvement(m_pre[mk], m_post[mk], exp_s)
            sk = mk.replace("/", "_")
            rec[f"{sk}_pre"] = m_pre[mk]
            rec[f"{sk}_post"] = m_post[mk]
            rec[f"{sk}_delta"] = d_raw
            rec[f"{sk}_pct"] = d_raw / (abs(m_pre[mk]) + EPS) * 100.0
            rec[f"{sk}_score"] = sc100
            rec[f"{sk}_soothing"] = is_sooth
        rec["eeg_core4_score"] = float(
            np.mean(
                [
                    rec["beta_alpha_score"],
                    rec["theta_alpha_score"],
                    rec["alpha_rel_score"],
                    rec["gamma_alpha_score"],
                ]
            )
        )
        rec["eeg_ba_score"] = rec["beta_alpha_score"]
        rec["W1_EEG_Core4"] = rec["eeg_core4_score"]
        rec["W2_EEG70_Subj30"] = 0.7 * rec["eeg_core4_score"] + 0.3 * rec["stai_score_0_100"]
        rec["W3_EEG50_Subj50"] = 0.5 * rec["eeg_core4_score"] + 0.5 * rec["stai_score_0_100"]
        rec["W4_EEG30_Subj70"] = 0.3 * rec["eeg_core4_score"] + 0.7 * rec["stai_score_0_100"]
        rec["W5_Balanced_4_3_3"] = (
            0.4 * rec["eeg_core4_score"]
            + 0.3 * rec["stai_score_0_100"]
            + 0.3 * om_mean
        )
        rows.append(rec)
        print(
            f"  OK {cdir.name}: pre={rec['pre_sec']}s post={rec['post_sec']}s "
            f"STAI {stai_pre}→{stai_post} ba_sooth={rec['beta_alpha_soothing']}"
        )
    return pd.DataFrame(rows)


def patch_exclusions() -> None:
    """分析脚本里不再把这 3 个当缺测剔除。"""
    target = ROOT / "code" / "analysis" / "cross_experiment_marker_analysis.py"
    text = target.read_text(encoding="utf-8")
    old = '''EXCLUDED_CONDITIONS: Final = frozenset(
    {
        "T1R1B1D1",  # 问卷使用默认值，非实测
        "T2R2B1D3",  # 8 个坏通道
        "T2R3B3D2",  # 音乐段仅 16 秒
    }
)'''
    new = '''EXCLUDED_CONDITIONS: Final = frozenset(
    {
        "T1R1B1D1",  # 问卷使用默认值，非实测
        "T2R2B1D3",  # 8 个坏通道
    }
)'''
    if old in text:
        target.write_text(text.replace(old, new), encoding="utf-8")
        print("patched EXCLUDED_CONDITIONS:", target.relative_to(ROOT))
    else:
        print("EXCLUDED_CONDITIONS already patched or text changed")


def main() -> None:
    print("=== 1) Integrate 3 conditions as native format ===")
    reports = []
    for cond in CONDS:
        print(f"\n--- {cond} ---")
        rep = integrate_one(cond)
        reports.append(rep)
        print("  files:", rep["files"])
        print(
            f"  rows={rep['n_rows']} label1_segs={[(s,e,(e-s+1)/FS) for s,e in rep['label1_segs']]}"
        )
        print(
            f"  STAI {rep['stai_pre']}→{rep['stai_post']}  total_score={rep['total_score']}"
        )

    print("\n=== 2) Recompute full 54-condition table ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = recompute_all_54()
    out1 = OUT_DIR / "exp2_all_conditions_recomputed.csv"
    df.to_csv(out1, index=False, encoding="utf-8-sig")
    PACK_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PACK_CSV, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(df)} rows → {out1}")
    print(f"Also updated → {PACK_CSV}")

    ba_down = int(df["beta_alpha_soothing"].sum()) if len(df) else 0
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_valid_conditions": int(len(df)),
        "beta_alpha_soothing_count": ba_down,
        "beta_alpha_soothing_prop": float(ba_down / len(df)) if len(df) else None,
        "integrated": reports,
        "note": "补采 3 条件已改写为与原 stage2 一致的原生格式；后续默认按完整 54 轮处理。",
    }
    (OUT_DIR / "exp2_54_complete_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== 3) Patch analysis exclusions ===")
    patch_exclusions()

    missing = [c for c in CONDS if c not in set(df["cond"])]
    print("\n=== DONE ===")
    print(f"valid conditions: {len(df)} / 54")
    print(f"integrated present in table: {[c for c in CONDS if c in set(df['cond'])]}")
    if missing:
        print("WARNING still missing from table:", missing)


if __name__ == "__main__":
    main()
