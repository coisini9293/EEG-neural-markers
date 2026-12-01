"""Refresh drift_summary.json and report_metrics.json under docs/实验报告/附件."""

from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ATTACH = ROOT / "docs" / "实验报告" / "附件"
MEAS = ROOT / "zzz" / "ace_step" / "measures"
LOGS = ROOT / "zzz" / "ace_step" / "logs"
PASS = json.loads((ATTACH / "official_tech_pass.json").read_text(encoding="utf-8"))


def main() -> None:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in PASS:
        d = json.loads((MEAS / f"{r['file_id']}.json").read_text(encoding="utf-8"))
        item = {
            "condition": r["condition"],
            "bpm": d["bpm"],
            "p90_p10": d["p90_p10"],
            "lufs": d["lufs_integrated"],
            "centroid_median": d["centroid_median"],
            "register_hz": d["register_hz"],
            "percussion_ratio": d["percussion_ratio"],
            "onsets_per_sec": d["onsets_per_sec"],
            "onsets_per_beat": d["onsets_per_beat"],
            "beat_interval_cv": d["beat_interval_cv"],
            "syncopation_score": d["syncopation_score"],
            "key_match": d["key_match"],
        }
        by[r["condition"]].append(item)

    summary: dict = {}
    for cond, items in by.items():

        def stats(key: str) -> dict:
            vs = [x[key] for x in items]
            return {
                "n": len(vs),
                "median": st.median(vs),
                "mean": st.mean(vs),
                "p25": st.quantiles(vs, n=4)[0] if len(vs) >= 4 else min(vs),
                "p75": st.quantiles(vs, n=4)[-1] if len(vs) >= 4 else max(vs),
                "min": min(vs),
                "max": max(vs),
            }

        summary[cond] = {
            k: stats(k)
            for k in (
                "bpm",
                "p90_p10",
                "lufs",
                "centroid_median",
                "register_hz",
                "percussion_ratio",
                "onsets_per_sec",
                "onsets_per_beat",
                "beat_interval_cv",
                "syncopation_score",
            )
        }
        summary[cond]["key_match_rate"] = sum(1 for x in items if x["key_match"]) / len(items)

    (ATTACH / "drift_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    gens: list[float] = []
    for p in LOGS.glob("Mformal_*_master.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        seed = d.get("seed")
        if seed is None or int(seed) < 3100:
            continue
        g = d.get("generation", {}).get("gen_wall_time_sec")
        if g is not None:
            gens.append(float(g))
    metrics = {
        "gen_wall": {
            "n": len(gens),
            "sum_sec": sum(gens),
            "median": st.median(gens),
            "min": min(gens),
            "max": max(gens),
        }
    }
    (ATTACH / "report_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote", ATTACH / "drift_summary.json")
    print("wrote", ATTACH / "report_metrics.json")


if __name__ == "__main__":
    main()
