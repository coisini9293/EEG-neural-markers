"""Suno arm summary: six-item table per cell, d_path split, drift table, cost table.

Reads  suno/logs/<stage>_records.json  (written by suno_postprocess.py)
Writes suno/logs/<stage>_summary.json and suno/logs/<stage>_summary.md

Rules (spec V2.1 clauses 9, 11, 12, 15):
  * Every rate carries its own denominator; nothing is merged with the ACE-Step arm.
  * One candidate song = one attempt. A cell counts only the file that follows its prompt intent
    (role == "cell"); forced D1/D2 attribution pairs are counted separately.
  * Cost is in credits. USD only appears if --credit-usd is given (the price is not assumed).
  * Drift thresholds: n < 8 per cell -> mean +/- 2 SD (informational until frozen after the probe).
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional

from _paths import SUNO_OUT

CELL_ORDER = ("T1D1", "T1D2", "T2D1", "T2D2")
DRIFT_KEYS = (
    "centroid_median",
    "register_hz",
    "percussion_ratio",
    "onsets_per_sec",
    "onsets_per_beat",
    "beat_interval_cv",
    "syncopation_score",
)
SMALL_N = 8  # clause 15: below this the drift band is mean +/- 2 SD


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def ratio(num: int, den: int) -> Optional[float]:
    return None if den == 0 else num / den


def fmt_ratio(num: int, den: int) -> str:
    return "-" if den == 0 else f"{num}/{den} ({100.0 * num / den:.0f}%)"


def _num(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v and abs(v) != float("inf") else None


# ---------------------------------------------------------------------------
# six items
# ---------------------------------------------------------------------------
def six_items(masters: list[dict[str, Any]], cell_plays: list[dict[str, Any]]) -> dict[str, Any]:
    """Six reported items for one group of candidates (a cell or all cells)."""
    n_cand = len(masters)
    n_tasks = len({m["task_id"] for m in masters})
    n_t_hit = sum(1 for m in masters if m.get("raw_t_hit"))
    n_raw_hit = sum(1 for m in masters if m.get("d_path") == "prompt_only")
    n_env = sum(1 for m in masters if m.get("d_path") == "envelope")
    n_pass = sum(1 for p in cell_plays if p.get("tech_pass"))
    pass_by_path = Counter(p["d_path"] for p in cell_plays if p.get("tech_pass"))

    reasons: Counter[str] = Counter()
    played = {p["master_id"]: p for p in cell_plays}
    for m in masters:
        p = played.get(m["master_id"])
        reason = p.get("fail_reason") if p else m.get("fail_reason")
        if reason:
            reasons[reason] += 1

    credits = [c for c in (_num(m.get("credits_attempt_share")) for m in masters)]
    known = [c for c in credits if c is not None]
    credits_total = sum(known) if known else None
    return {
        "n_tasks": n_tasks,
        "n_candidates": n_cand,
        "raw_t_hit": {"num": n_t_hit, "den": n_cand},
        "raw_hit": {"num": n_raw_hit, "den": n_cand, "note": "duration ok, T hit and D hit before any dynamics post-processing"},
        "d_path": {"prompt_only": n_raw_hit, "envelope": n_env, "none": n_cand - n_raw_hit - n_env},
        "final_pass": {"num": n_pass, "den": n_cand},
        "final_pass_by_d_path": {"prompt_only": pass_by_path.get("prompt_only", 0), "envelope": pass_by_path.get("envelope", 0)},
        "retries": {
            "failed_candidates": n_cand - n_pass,
            "attempts_per_pass": ratio(n_cand, n_pass),
            "note": "failed candidates before/around each accepted file; attempts_per_pass = candidates / passes",
        },
        "credits_total": credits_total,
        "credits_known_for": len(known),
        "unit_candidate_cost": (credits_total / len(known)) if known else None,
        "unit_pass_cost": (credits_total / n_pass) if known and n_pass else None,
        "fail_reasons": dict(reasons),
        "homologous_pairs_ok": sum(1 for m in masters if m.get("homologous_pair_ok")),
        "homologous_pairs_den": sum(1 for m in masters if m.get("t_qualified")),
    }


# ---------------------------------------------------------------------------
# drift
# ---------------------------------------------------------------------------
def drift_bands(values: Iterable[float]) -> dict[str, Any]:
    vs = [v for v in values if v is not None]
    n = len(vs)
    if n == 0:
        return {"n": 0}
    out: dict[str, Any] = {"n": n, "mean": st.mean(vs), "median": st.median(vs), "min": min(vs), "max": max(vs)}
    if n >= 3:
        sd = st.stdev(vs)
        out["sd"] = sd
        if n < SMALL_N:
            out["band"] = {"rule": "mean+/-2SD (n<8)", "low": out["mean"] - 2 * sd, "high": out["mean"] + 2 * sd}
        else:
            out["band"] = {"rule": "n>=8: percentile rule pending freeze", "low": None, "high": None}
    else:
        out["band"] = {"rule": "n<3: no band", "low": None, "high": None}
    return out


def drift_table(cell_plays: list[dict[str, Any]]) -> dict[str, Any]:
    """Drift statistics on technically passing cell files, per cell, plus the out-of-band files."""
    table: dict[str, Any] = {}
    for cell in CELL_ORDER:
        rows = [p for p in cell_plays if p["cell_prompted"] == cell and p.get("tech_pass")]
        cell_out: dict[str, Any] = {"n_pass_files": len(rows), "metrics": {}, "outliers": []}
        for key in DRIFT_KEYS:
            vals = [_num(p["final_measure"].get(key)) for p in rows]
            bands = drift_bands(vals)
            cell_out["metrics"][key] = bands
            band = bands.get("band") or {}
            lo, hi = band.get("low"), band.get("high")
            if lo is None or hi is None:
                continue
            for p, v in zip(rows, vals):
                if v is not None and (v < lo or v > hi):
                    cell_out["outliers"].append({"file_id": p["file_id"], "metric": key, "value": v, "low": lo, "high": hi})
        table[cell] = cell_out
    return table


# ---------------------------------------------------------------------------
# build + render
# ---------------------------------------------------------------------------
def build_summary(records: dict[str, Any], credit_usd: Optional[float] = None) -> dict[str, Any]:
    masters = records["masters"]
    cell_plays = [p for p in records["plays"] if p.get("role") == "cell"]
    pairs = records.get("pairs", [])
    cells: dict[str, Any] = {}
    for cell in CELL_ORDER:
        ms = [m for m in masters if m["cell"] == cell]
        ps = [p for p in cell_plays if p["cell_prompted"] == cell]
        cells[cell] = six_items(ms, ps)
    total = six_items(masters, cell_plays)
    if credit_usd is not None:
        for item in (*cells.values(), total):
            for k in ("credits_total", "unit_candidate_cost", "unit_pass_cost"):
                item[f"{k}_usd"] = None if item[k] is None else item[k] * credit_usd
    pair_stats = {
        "n_pair_files": len(pairs),
        "n_pair_tech_pass": sum(1 for p in pairs if p.get("tech_pass")),
        "pair_fail_reasons": dict(Counter(p["fail_reason"] for p in pairs if p.get("fail_reason"))),
    }
    return {
        "stage": records.get("stage"),
        "script_version": records.get("script_version"),
        "credit_usd": credit_usd,
        "cells": cells,
        "all_cells": total,
        "pairs": pair_stats,
        "drift": drift_table(cell_plays),
        "caveats": [
            "Denominators are Suno candidates only; do not merge with ACE-Step counts.",
            "Probe stage: not counted in the formal 6 per cell.",
            "Vocal / instrumentation human checks are still pending; tech_pass excludes them.",
            "Drift bands are informational until frozen after the probe.",
        ],
    }


def _f(x: Any, nd: int = 1) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def render_md(s: dict[str, Any]) -> str:
    lines = [f"# Suno 臂汇总（stage={s['stage']}）", ""]
    lines += ["## 六项（每格独立分母）", ""]
    lines += ["| 格 | 任务 | 候选 | 原始T | 原始命中(无后处理) | 终判通过 | 失败候选 | 单候选成本(点) | 单通过成本(点) |", "|---|---|---|---|---|---|---|---|---|"]
    for name, it in [*s["cells"].items(), ("合计", s["all_cells"])]:
        lines.append(
            f"| {name} | {it['n_tasks']} | {it['n_candidates']} | {fmt_ratio(it['raw_t_hit']['num'], it['raw_t_hit']['den'])} | "
            f"{fmt_ratio(it['raw_hit']['num'], it['raw_hit']['den'])} | {fmt_ratio(it['final_pass']['num'], it['final_pass']['den'])} | "
            f"{it['retries']['failed_candidates']} | {_f(it['unit_candidate_cost'])} | {_f(it['unit_pass_cost'])} |"
        )
    lines += ["", "## d_path 分列", "", "| 格 | prompt_only | envelope | 无(T 或时长失败) | 通过·prompt_only | 通过·envelope |", "|---|---|---|---|---|---|"]
    for name, it in [*s["cells"].items(), ("合计", s["all_cells"])]:
        lines.append(
            f"| {name} | {it['d_path']['prompt_only']} | {it['d_path']['envelope']} | {it['d_path']['none']} | "
            f"{it['final_pass_by_d_path']['prompt_only']} | {it['final_pass_by_d_path']['envelope']} |"
        )
    lines += ["", "## 失败原因（词表内）", ""]
    for name, it in [*s["cells"].items(), ("合计", s["all_cells"])]:
        lines.append(f"- {name}: {it['fail_reasons'] or '无'}")
    pr = s["pairs"]
    lines += ["", "## 同源 D1/D2 配对", "",
              f"- 配对文件 {pr['n_pair_files']} 个，技术通过 {pr['n_pair_tech_pass']} 个；失败原因 {pr['pair_fail_reasons'] or '无'}",
              f"- 同源配对两件都过的母带：{fmt_ratio(s['all_cells']['homologous_pairs_ok'], s['all_cells']['homologous_pairs_den'])}（分母=T 合格母带）"]
    lines += ["", "## 漂移（技术通过文件；n<8 用 均值±2SD，仅供参考）", ""]
    for cell, d in s["drift"].items():
        lines.append(f"### {cell}（n={d['n_pass_files']}）")
        if d["n_pass_files"] == 0:
            lines += ["无通过文件。", ""]
            continue
        lines += ["| 指标 | 均值 | 中位 | SD | 区间 |", "|---|---|---|---|---|"]
        for k, v in d["metrics"].items():
            if v["n"] == 0:
                continue
            b = v.get("band") or {}
            band = f"[{_f(b.get('low'), 3)}, {_f(b.get('high'), 3)}]" if b.get("low") is not None else b.get("rule", "-")
            lines.append(f"| {k} | {_f(v['mean'], 3)} | {_f(v['median'], 3)} | {_f(v.get('sd'), 3)} | {band} |")
        if d["outliers"]:
            lines.append("")
            lines.append("区间外：" + "；".join(f"{o['file_id']}·{o['metric']}={o['value']:.3f}" for o in d["outliers"]))
        lines.append("")
    lines += ["## 注意", ""] + [f"- {c}" for c in s["caveats"]]
    if s["credit_usd"] is None:
        lines.append("- 成本只给点数：点数兑美元价格尚未提供。")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="probe")
    ap.add_argument("--credit-usd", type=float, default=None, help="USD per credit; omit if unknown")
    args = ap.parse_args()
    src = SUNO_OUT / "logs" / f"{args.stage}_records.json"
    records = json.loads(src.read_text(encoding="utf-8"))
    summary = build_summary(records, args.credit_usd)
    out_json = SUNO_OUT / "logs" / f"{args.stage}_summary.json"
    out_md = SUNO_OUT / "logs" / f"{args.stage}_summary.md"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(render_md(summary), encoding="utf-8")
    print(render_md(summary))
    print("wrote", out_json, out_md)


if __name__ == "__main__":
    main()
