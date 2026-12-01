"""生成论文用阶段三（L9）配图：不标注 p 值，输出到 docs/论文稿件/LaTeX/figures/。

依赖 l9_full_analysis.py 已生成的 results/l9_full_analysis/*.csv 与 summary.json。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_l9_report_docx import (  # noqa: E402
    RES_DIR,
    ROOT,
    build_acoustic_eeg,
    make_fig1_music_vs_silence,
    make_fig2_replication_and_factors,
    make_fig3_acoustic_vs_eeg,
)

FIG_DIR = ROOT / "docs" / "论文稿件" / "LaTeX" / "figures"


def main() -> None:
    required = ["summary.json", "music_vs_silence_full_0_60.csv", "rounds_full_0_60.csv",
                "rounds_prim_10_40.csv", "track_summary_prim_10_40.csv", "factor_effects_prim_10_40.csv"]
    missing = [f for f in required if not (RES_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"缺少分析结果，请先运行 l9_full_analysis.py：{missing}")

    summary = json.loads((RES_DIR / "summary.json").read_text(encoding="utf-8"))
    pms_full = pd.read_csv(RES_DIR / "music_vs_silence_full_0_60.csv")
    df_full = pd.read_csv(RES_DIR / "rounds_full_0_60.csv")
    df_prim = pd.read_csv(RES_DIR / "rounds_prim_10_40.csv")
    cond_prim = pd.read_csv(RES_DIR / "track_summary_prim_10_40.csv")
    fme_prim = pd.read_csv(RES_DIR / "factor_effects_prim_10_40.csv")
    seeds_prim = summary["seeds_20_prim_10_40"]

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out1 = FIG_DIR / "fig_l9_music_vs_silence.png"
    out2 = FIG_DIR / "fig_l9_replication_factors.png"
    out3 = FIG_DIR / "fig_l9_acoustic.png"

    make_fig1_music_vs_silence(pms_full, df_full, df_prim, out1, paper=True)
    make_fig2_replication_and_factors(cond_prim, fme_prim, seeds_prim, out2, paper=True)
    sil_core4 = float(cond_prim.loc[cond_prim["slot_id"] == "SIL", "eeg_core4_dir_log"].iloc[0])
    make_fig3_acoustic_vs_eeg(build_acoustic_eeg(cond_prim), sil_core4, out3, paper=True)
    for f in (out1, out2, out3):
        print(f"Saved {f}")


if __name__ == "__main__":
    main()
