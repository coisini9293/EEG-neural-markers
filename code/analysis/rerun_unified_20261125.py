"""2026-11-25 自采三项实验的统一重算。

预处理与实验一原 ICA 规则对齐：50 Hz 陷波、1–47 Hz 带通、坏道、
FastICA 去除眼电/心电/40 Hz 以上能量占比超过 70% 的成分，再做平均参考。
频段为 δ 1–4、θ 4–8、α 8–14、β 14–30、γ 30–47 Hz。

实验三使用墙钟时间得到的实测采样率。实验一、实验二的 CSV 只有帧号，
没有采样时钟，仍用采集时的 250 Hz。
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import wilcoxon
from sklearn.decomposition import FastICA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "analysis"))

from l9_full_analysis import (  # noqa: E402
    WINDOWS,
    maybe_swap_int24_endian,
    parse_factors,
    score_round_from_markers,
)

OUT_DIR = ROOT / "results" / "self_eeg_20261125"
DATA = ROOT / "data"
BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 14.0),
    "beta": (14.0, 30.0),
    "gamma": (30.0, 47.0),
}
EPS = 1e-30
NOMINAL_FS = 250.0
STAGE1_FILES = (
    ("S02", "eeg_filtered_20260723_151742.csv"),
    ("S03", "eeg_filtered_20260725_100920.csv"),
    ("S04", "eeg_filtered_20260725_142309.csv"),
)
STAGE1_MUSIC = ("激进流行", "轻电子", "古典钢琴", "正念冥想")
L9_RUNS = {
    "S01": "l9-S01-20261122-110253-ebh41",
    "S02": "l9-S02-20261122-135100-80fi4",
    "S03": "l9-S03-20261122-142044-kgi5a",
    "S04": "l9-S04-20261122-145125-v66zx",
    "S05": "l9-S05-20261122-153439-g1q45",
    "S06": "l9-S06-20261122-160026-ihrfk",
    "S07": "l9-S07-20261123-111244-opm15",
    "S08": "l9-S08-20261123-132728-p8fc3",
    "S09": "l9-S09-20261123-135648-aclo8",
}
# 与 code/student/Pre-processing/eeg_preprocess.py 的通道顺序一致，Fz 在第 10 路。
FZ_INDEX = 9


def trapz(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(y, x))


def filter_notch_bandpass(x: np.ndarray, fs: float) -> np.ndarray:
    """x: (n_samples, n_channels)."""
    b_notch, a_notch = signal.iirnotch(50.0, 30.0, fs)
    sos = signal.butter(4, [1.0, 47.0], btype="bandpass", fs=fs, output="sos")
    out = np.empty_like(x, dtype=np.float64)
    for c in range(x.shape[1]):
        xc = x[:, c] - float(np.mean(x[:, c]))
        out[:, c] = signal.sosfiltfilt(sos, signal.filtfilt(b_notch, a_notch, xc))
    return out


def good_channel_indices(x: np.ndarray) -> list[int]:
    keep: list[int] = []
    for c in range(x.shape[1]):
        col = x[:, c]
        if float(np.mean(np.abs(col) >= 8_388_600)) > 0.05:
            continue
        if float(np.std(col)) <= 1e-3:
            continue
        keep.append(c)
    if len(keep) < 2:
        return []
    sub = x[:, keep]
    corr = np.corrcoef(sub.T)
    final: list[int] = []
    for local, orig in enumerate(keep):
        duplicated = False
        for prev in final:
            j = keep.index(prev)
            r = corr[local, j]
            if np.isfinite(r) and abs(float(r)) > 0.995:
                duplicated = True
                break
        if not duplicated:
            final.append(orig)
    return final


def _ecg_autocorr(sig: np.ndarray, fs: float) -> np.ndarray:
    """心跳周期性只看中间最多 60 秒。整段 np.correlate 是平方复杂度，长记录算不完。

    峰的判定仍是滞后 0.4–2.0 秒、高度 0.15、突出度 0.1。
    """
    cap = int(fs * 60)
    if sig.size > cap:
        start = (sig.size - cap) // 2
        sig = sig[start : start + cap]
    sig = sig - float(sig.mean())
    acorr = signal.correlate(sig, sig, mode="full", method="fft")
    acorr = acorr[sig.size - 1 :]
    return acorr / (acorr[0] + 1e-12)


def _exclude_components(sources: np.ndarray, fz: np.ndarray, fs: float) -> list[int]:
    n_comp = sources.shape[1]
    exclude: set[int] = set()
    corrs = np.array([np.corrcoef(sources[:, i], fz)[0, 1] for i in range(n_comp)], dtype=float)
    corrs = np.nan_to_num(corrs, nan=0.0)
    if float(np.std(np.abs(corrs))) > 0:
        z = (np.abs(corrs) - np.mean(np.abs(corrs))) / (float(np.std(np.abs(corrs))) + 1e-12)
        exclude.update(int(i) for i in np.where(z > 3.0)[0])

    min_lag = int(fs * 0.4)
    max_lag = int(fs * 2.0)
    for i in range(n_comp):
        acorr = _ecg_autocorr(sources[:, i], fs)
        search = acorr[min_lag:max_lag]
        if len(search) == 0:
            continue
        peaks, _ = signal.find_peaks(search, height=0.15, prominence=0.1)
        if len(peaks) >= 2:
            intervals = np.diff(peaks) / fs
            mean_iv = float(np.mean(intervals))
            cv = float(np.std(intervals) / mean_iv) if mean_iv > 0 else 999.0
            if cv < 0.15:
                exclude.add(i)

    for i in range(n_comp):
        spec = np.abs(np.fft.rfft(sources[:, i]))
        freqs = np.fft.rfftfreq(sources.shape[0], d=1.0 / fs)
        energy = float(np.sum(spec**2))
        high = float(np.sum(spec[freqs > 40] ** 2))
        if energy > 0 and high / energy > 0.7:
            exclude.add(i)
    return sorted(exclude)


def apply_ica(x_good: np.ndarray, fs: float, fz_local: int) -> tuple[np.ndarray, dict]:
    n_comp = min(15, x_good.shape[1] - 1)
    if n_comp < 1:
        return x_good, {"n_components": 0, "excluded": [], "fit_samples": 0}
    fit_n = min(x_good.shape[0], int(fs * 180))
    step = max(1, x_good.shape[0] // fit_n)
    fit_x = np.ascontiguousarray(x_good[::step][:fit_n])
    ica = FastICA(n_components=n_comp, random_state=42, max_iter=400, whiten="unit-variance")
    try:
        ica.fit(fit_x)
        sources = ica.transform(x_good)
    except Exception as exc:  # noqa: BLE001
        return x_good, {"n_components": 0, "excluded": [], "error": str(exc), "fit_samples": int(fit_x.shape[0])}
    excluded = _exclude_components(sources, x_good[:, fz_local], fs)
    if excluded:
        sources[:, excluded] = 0.0
    cleaned = sources @ ica.mixing_.T + ica.mean_
    return cleaned, {"n_components": n_comp, "excluded": excluded, "fit_samples": int(fit_x.shape[0])}


def preprocess(x: np.ndarray, fs: float) -> tuple[np.ndarray, list[int], dict]:
    t0 = time.perf_counter()
    filtered = filter_notch_bandpass(x, fs)
    keep = good_channel_indices(filtered)
    info: dict = {"fs_hz": round(float(fs), 2), "n_good_channels": len(keep), "good_channels": keep}
    print(f"    filter {time.perf_counter() - t0:.1f}s n={x.shape[0]} good={len(keep)}", flush=True)
    if len(keep) < 2:
        info["ica"] = {"n_components": 0, "excluded": []}
        return filtered, keep, info
    fz_local = keep.index(FZ_INDEX) if FZ_INDEX in keep else 0
    t1 = time.perf_counter()
    cleaned, ica_info = apply_ica(filtered[:, keep], fs, fz_local)
    print(f"    ica {time.perf_counter() - t1:.1f}s excluded={ica_info.get('excluded')}", flush=True)
    cleaned = cleaned - np.mean(cleaned, axis=1, keepdims=True)
    info["ica"] = ica_info
    info["fz_used"] = bool(FZ_INDEX in keep)
    return cleaned, keep, info


def band_powers(seg: np.ndarray, fs: float) -> dict[str, float]:
    win = max(16, int(round(fs * 2)))
    n_win = len(seg) // win
    if n_win < 1 or seg.ndim != 2 or seg.shape[1] < 1:
        return {}
    acc = {name: [] for name in BANDS}
    for w in range(n_win):
        chunk = seg[w * win : (w + 1) * win]
        freqs, pxx = signal.welch(chunk, fs=fs, nperseg=win, axis=0)
        mean_p = np.mean(pxx, axis=1)
        for name, (lo, hi) in BANDS.items():
            mask = (freqs >= lo) & (freqs <= hi)
            acc[name].append(max(trapz(mean_p[mask], freqs[mask]), EPS))
    bp = {name: float(np.median(vals)) for name, vals in acc.items()}
    total = sum(bp.values()) + EPS
    return {
        **bp,
        "alpha_rel": bp["alpha"] / total,
        "alpha_db": float(10.0 * np.log10(max(bp["alpha"], EPS))),
        "beta/alpha": bp["beta"] / max(bp["alpha"], EPS),
        "theta/alpha": bp["theta"] / max(bp["alpha"], EPS),
        "gamma/alpha": bp["gamma"] / max(bp["alpha"], EPS),
        "gamma/beta": bp["gamma"] / max(bp["beta"], EPS),
    }


def label_runs(labels: np.ndarray) -> list[tuple[int, int, int]]:
    runs: list[tuple[int, int, int]] = []
    start = 0
    for i in range(1, len(labels)):
        if labels[i] != labels[i - 1]:
            runs.append((int(labels[start]), start, i))
            start = i
    runs.append((int(labels[start]), start, len(labels)))
    return runs


def run_exp3(subjects: list[str] | None = None) -> None:
    rows: list[dict] = []
    qc_rows: list[dict] = []
    chosen = subjects or list(L9_RUNS)
    for sid in chosen:
        run_dir = DATA / sid / L9_RUNS[sid]
        print(f"[exp3] {sid} {run_dir.name}", flush=True)
        try:
            df = pd.read_csv(run_dir / "eeg_raw16ch.csv")
            ts = df["t_wall_ms"].to_numpy(dtype=np.float64)
            fs = float(len(df) / max((ts[-1] - ts[0]) / 1000.0, 1e-6))
            raw_int = df[[f"CH{i}" for i in range(1, 17)]].to_numpy(dtype=np.int64)
            raw, _swapped = maybe_swap_int24_endian(raw_int)
            cleaned, keep, info = preprocess(raw, fs)
        except Exception:
            traceback.print_exc()
            continue
        info["subject_id"] = sid
        info["fs_source"] = "wall_clock"
        qc_rows.append(info)
        if len(keep) < 2:
            print(f"  skip: only {len(keep)} good channels", flush=True)
            continue
        sess = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
        lookup = {r["round_index"]: r for r in sess["rounds"]}
        for r_idx, r_meta in sorted(lookup.items()):
            g_base = df[(df["round_index"] == r_idx) & (df["phase"] == "pre_baseline")]
            g_stim = df[(df["round_index"] == r_idx) & (df["phase"] == "stimulus")]
            if g_base.empty or g_stim.empty:
                continue
            t_base = (g_base["t_perf_ms"].to_numpy() - float(g_base["t_perf_ms"].iloc[0])) / 1000.0
            idx_base = g_base.index[(t_base >= 1.0) & (t_base <= float(t_base[-1]) - 1.0)].to_numpy()
            m_base = band_powers(cleaned[idx_base], fs)
            if not m_base:
                continue
            t_stim = (g_stim["t_perf_ms"].to_numpy() - float(g_stim["t_perf_ms"].iloc[0])) / 1000.0
            stai_pre = (r_meta.get("stai_pre") or {}).get("total")
            stai_post = (r_meta.get("stai_post") or {}).get("total")
            factors = parse_factors(r_meta["condition_code"])
            for wname, (w0, w1) in WINDOWS.items():
                idx_w = g_stim.index[(t_stim >= w0) & (t_stim <= w1)].to_numpy()
                m_post = band_powers(cleaned[idx_w], fs)
                if not m_post:
                    continue
                scored = score_round_from_markers(m_base, m_post, stai_pre, stai_post)
                rows.append(
                    {
                        "subject_id": sid,
                        "window": wname,
                        "round_index": int(r_idx),
                        "slot_id": r_meta["slot_id"],
                        "condition_code": r_meta["condition_code"],
                        "condition_type": r_meta["condition_type"],
                        "fs_hz": round(fs, 2),
                        "T": factors["T"],
                        "R": factors["R"],
                        "B": factors["B"],
                        "D": factors["D"],
                        "stai_pre": stai_pre,
                        "stai_post": stai_post,
                        **scored,
                    }
                )
        print(f"  fs={fs:.2f} good={len(keep)} ica_ex={info['ica'].get('excluded')}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "exp3_rounds.csv", index=False)
    (OUT_DIR / "exp3_qc.json").write_text(json.dumps(qc_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_exp3_summary(pd.DataFrame(rows))


def _write_exp3_summary(df: pd.DataFrame) -> None:
    if df.empty:
        return
    prim = df[df["window"] == "prim_10_40"].copy()
    metrics = [
        "beta_alpha_dir_log",
        "theta_alpha_dir_log",
        "alpha_rel_dir_log",
        "gamma_alpha_dir_log",
        "gamma_beta_dir_log",
        "alpha_db_dir_log",
        "eeg_core4_dir_log",
        "stai_delta",
    ]
    rows = []
    for col in metrics:
        diffs = []
        for _sid, g in prim.groupby("subject_id"):
            music = g[g["condition_type"] == "music"][col].dropna()
            silence = g[g["condition_type"] == "silence"][col].dropna()
            if music.empty or silence.empty:
                continue
            diffs.append(float(music.mean()) - float(silence.mean()))
        arr = np.asarray(diffs, dtype=float)
        p_value = None
        if arr.size >= 5 and np.any(arr != 0):
            try:
                p_value = float(wilcoxon(arr, alternative="two-sided").pvalue)
            except ValueError:
                p_value = None
        rows.append(
            {
                "metric": col,
                "n_subjects": int(arr.size),
                "mean_diff_music_minus_silence": float(np.mean(arr)) if arr.size else None,
                "median_diff": float(np.median(arr)) if arr.size else None,
                "n_music_higher": int(np.sum(arr > 0)) if arr.size else 0,
                "wilcoxon_p": p_value,
            }
        )
    pd.DataFrame(rows).to_csv(OUT_DIR / "exp3_paired_prim_10_40.csv", index=False)


def _stai_pair(adir: Path) -> tuple[float | None, float | None]:
    files = sorted(adir.glob("stai-s_*.json"))
    if len(files) < 2:
        return None, None
    scores = []
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        scores.append((str(payload.get("finishedAt", "")), float(payload["score"])))
    scores.sort()
    return scores[0][1], scores[-1][1]


def run_exp2() -> None:
    rows: list[dict] = []
    prompts: list[dict] = []
    stage2 = DATA / "stage2"
    for cdir in sorted(p for p in stage2.iterdir() if p.is_dir() and p.name.startswith("T")):
        adir = cdir / "a"
        csvs = sorted(adir.glob("eeg_filtered_*.csv")) if adir.exists() else []
        if not csvs:
            continue
        print(f"[exp2] {cdir.name}", flush=True)
        try:
            df = pd.read_csv(csvs[-1])
        except Exception:
            traceback.print_exc()
            continue
        if len(df) < 10000:
            print("  skip short file", flush=True)
            continue
        params_path = adir / "music_params.json"
        if params_path.exists():
            params = json.loads(params_path.read_text(encoding="utf-8"))
            prompts.append(
                {
                    "condition": cdir.name,
                    **{
                        k: params.get(k)
                        for k in (
                            "tempo",
                            "rhythmic_regularity",
                            "timbre_brightness",
                            "dynamic_variation",
                            "theme",
                            "title",
                            "task_id",
                        )
                    },
                }
            )
        labels = df["label"].to_numpy()
        runs = [run for run in label_runs(labels) if run[0] == 1 and (run[2] - run[1]) > int(NOMINAL_FS * 10)]
        if len(runs) < 2:
            print("  skip: fewer than 2 label=1 segments", flush=True)
            continue
        trim = 500
        pre_sl = df.iloc[runs[0][1] + trim : runs[0][2] - trim]
        post_sl = df.iloc[runs[1][1] + trim : runs[1][2] - trim]
        chs = [c for c in df.columns if str(c).startswith("CH")]
        raw = np.vstack([pre_sl[chs].to_numpy(dtype=np.float64), post_sl[chs].to_numpy(dtype=np.float64)])
        cleaned, keep, info = preprocess(raw, NOMINAL_FS)
        if len(keep) < 2:
            print("  skip: too few channels", flush=True)
            continue
        n_pre = len(pre_sl)
        m_pre = band_powers(cleaned[:n_pre], NOMINAL_FS)
        m_post = band_powers(cleaned[n_pre:], NOMINAL_FS)
        if not m_pre or not m_post:
            continue
        stai_pre, stai_post = _stai_pair(adir)
        scored = score_round_from_markers(m_pre, m_post, stai_pre, stai_post)
        factors = parse_factors(cdir.name)
        rows.append(
            {
                "cond": cdir.name,
                "fs_hz": NOMINAL_FS,
                "fs_source": "nominal_no_clock",
                "n_good_channels": info["n_good_channels"],
                "ica_excluded": json.dumps(info["ica"].get("excluded", [])),
                "pre_sec": round(len(pre_sl) / NOMINAL_FS, 1),
                "post_sec": round(len(post_sl) / NOMINAL_FS, 1),
                **factors,
                "stai_pre": stai_pre,
                "stai_post": stai_post,
                **scored,
            }
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "exp2_conditions.csv", index=False)
    pd.DataFrame(prompts).to_csv(OUT_DIR / "exp2_prompts.csv", index=False)


def run_exp1() -> None:
    rows: list[dict] = []
    for sid, filename in STAGE1_FILES:
        path = DATA / "stage1" / filename
        print(f"[exp1] {sid} {filename}", flush=True)
        df = pd.read_csv(path)
        labels = df["label"].to_numpy()
        runs = [run for run in label_runs(labels) if run[0] == 1 and (run[2] - run[1]) > int(NOMINAL_FS * 20)]
        durations = [round((b - a) / NOMINAL_FS, 1) for _lab, a, b in runs]
        print(f"  label=1 segments: {len(runs)} durations_s={durations}", flush=True)
        if len(runs) < 8:
            print("  skip: expected 4 game + 4 music segments", flush=True)
            continue
        chs = [c for c in df.columns if str(c).startswith("CH")]
        raw = df[chs].to_numpy(dtype=np.float64)
        cleaned, keep, info = preprocess(raw, NOMINAL_FS)
        if len(keep) < 2:
            print("  skip: too few channels", flush=True)
            continue
        pairs = list(zip(runs[0::2], runs[1::2]))
        for i, ((_lg, _g0, g1), (_lm, _m0, m1)) in enumerate(pairs[:4]):
            game = cleaned[g1 - int(NOMINAL_FS * 30) : g1]
            music = cleaned[m1 - int(NOMINAL_FS * 30) : m1]
            m_game = band_powers(game, NOMINAL_FS)
            m_music = band_powers(music, NOMINAL_FS)
            if not m_game or not m_music:
                continue
            scored = score_round_from_markers(m_game, m_music, None, None)
            rows.append(
                {
                    "subject_id": sid,
                    "file": filename,
                    "music": STAGE1_MUSIC[i],
                    "fs_hz": NOMINAL_FS,
                    "fs_source": "nominal_no_clock",
                    "n_good_channels": info["n_good_channels"],
                    "ica_excluded": json.dumps(info["ica"].get("excluded", [])),
                    **scored,
                }
            )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "exp1_contrasts.csv", index=False)


def main() -> None:
    which = sys.argv[1:] or ["exp3", "exp2", "exp1"]
    if "exp3" in which:
        only = [a.split("=", 1)[1] for a in which if a.startswith("subject=")]
        run_exp3(only or None)
    if "exp2" in which:
        run_exp2()
    if "exp1" in which:
        run_exp1()
    print(f"done -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
