"""Figures for the Suno stage report: what the prompt controlled (tempo, dynamics) and what post-processing did.

Writes PNGs under docs/实验报告/附件/ (Suno_*.png). Uses only the logs written by the pool and prepare scripts.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from _paths import ROOT, SUNO_OUT, ensure_paths  # noqa: E402

ensure_paths()
from suno_freeze import D_BOXES, T_BOXES  # noqa: E402

OUT = ROOT / "docs" / "实验报告" / "附件"
LOGS = SUNO_OUT / "logs"


def pick_font() -> None:
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("PingFang SC", "Heiti SC", "Arial Unicode MS", "STHeiti", "Songti SC"):
        if name in have:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def tempo_fig(songs: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    for ax, req in zip(axes, ("T1", "T2")):
        vals = [float(s["bpm_scan"]) for s in songs if s.get("bpm_scan") and (s.get("label") or {}).get("t_requested") == req]
        ax.hist(vals, bins=range(40, 200, 4), color="#888", edgecolor="white")
        for t, (lo, hi) in T_BOXES.items():
            ax.axvspan(lo, hi, color="#2a9d8f" if t == req else "#e9c46a", alpha=0.35, label=f"{t}目标框" if t == req else f"{t}框")
        ax.set_title(f"请求 {req}（{60 if req == 'T1' else 80} BPM）实测速度，n={len(vals)}")
        ax.set_xlabel("实测 BPM")
        ax.set_ylabel("曲目数")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "Suno_速度实测分布.png", dpi=160)
    plt.close(fig)


def dynamics_fig(songs: list[dict], ready: dict) -> None:
    raw = [float(s["p90_p10_scan"]) for s in songs if s.get("p90_p10_scan")]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(raw, bins=[x * 1.0 for x in range(0, 32)], color="#888", edgecolor="white", label=f"提示词生成的原始曲目 n={len(raw)}")
    ax.axvspan(*D_BOXES["D1"], color="#2a9d8f", alpha=0.25, label="D1框")
    ax.axvspan(*D_BOXES["D2"], color="#e76f51", alpha=0.25, label="D2框")
    final = [f["p90_p10_final"] for f in ready["files"] if f["group"] in ("T1D2", "T2D2")]
    ax.hist(final, bins=[x * 1.0 for x in range(0, 32)], color="#e76f51", alpha=0.8, label=f"包络后的D2成品 n={len(final)}")
    ax.set_xlabel("P90−P10 (dB)")
    ax.set_ylabel("曲目数")
    ax.set_title("力度（P90−P10）：提示词没有把力度推到D2，包络可以")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "Suno_力度分布与包络效果.png", dpi=160)
    plt.close(fig)


def main() -> None:
    pick_font()
    songs = json.loads((LOGS / "pool_unique.json").read_text(encoding="utf-8"))
    ready = json.loads((SUNO_OUT / "ready" / "ready_manifest.json").read_text(encoding="utf-8"))
    tempo_fig(songs)
    dynamics_fig(songs, ready)
    print("wrote figures to", OUT)


if __name__ == "__main__":
    main()
