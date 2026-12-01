"""实验C · 离线重算 θ/α（正式口径）：对会话文件夹 raw_eg23.bin 按设备时标重算，不改原始帧。

用法：  python eeg_expc_analysis.py <实验C会话文件夹>
复用 eeg_expb_analysis 的 raw_eg23.bin CRC 校验读取与 eeg_expb_features 特征提取。
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import eeg_expb_analysis as expb_ana
import eeg_expc_export as export
from eeg_expb_features import compute_epochs, round_eeg

SCRIPT = Path(__file__).resolve()


def analyze_folder(folder: Path | str) -> dict[str, Any]:
    """对实验C 会话目录的 raw_eg23.bin 离线重算全部本地采集轮次的 θ/α。"""
    folder = Path(folder)
    session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    if session.get("schema") != "expc_session_v1":
        raise ValueError(f"不是有效的实验C 会话文件（schema={session.get('schema')!r}）")
    if session.get("simulated_data"):
        raise ValueError("这是画面演练（模拟数据），没有原始脑电可重算。")
    cfg, dur = session["freeze"]["eeg"], session["durations_sec"]
    store = expb_ana.load_store(folder / "capture" / "raw_eg23.bin")
    out = folder / ("offline_analysis_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir()
    epoch_rows: list[dict[str, Any]] = []
    round_rows: list[dict[str, Any]] = []
    for r in session["rounds"]:
        flags = {
            "stage": r.get("stage"), "arm": r.get("arm"), "invalid": r.get("invalid"),
            "makeup_of": r.get("makeup_of"), "superseded_by": r.get("superseded_by"),
        }
        if r.get("imported_from_expb"):
            round_rows.append({"round_id": r["round_id"], "note": "来自实验B交接包的C0轮（原始帧在实验B目录）", **flags})
            continue
        ts = r.get("timestamps") or {}
        if not all(k in ts for k in ("baseline_start", "baseline_end", "stimulus_start", "stimulus_end")):
            round_rows.append({"round_id": r["round_id"], "note": "本轮时标不完整，未重算", **flags})
            continue
        base = compute_epochs(store, ts["baseline_start"]["device_us"], ts["baseline_end"]["device_us"], cfg)
        stim = compute_epochs(store, ts["stimulus_start"]["device_us"], ts["stimulus_end"]["device_us"], cfg)
        res = round_eeg(base, stim, float(dur["pre_baseline"]), dur["sensitivity_windows"], dur["primary_window"], cfg)
        for stage, eps in (("baseline", base), ("stimulus", stim)):
            epoch_rows.extend({"round_id": r["round_id"], "stage": stage, **e} for e in eps)
        online = (r.get("eeg") or {}).get("z")
        row: dict[str, Any] = {
            "round_id": r["round_id"], "z_offline_primary": res["z"], "z_online_primary": online,
            "z_diff": None if res["z"] is None or online is None else res["z"] - online,
            "baseline_valid_ratio": res["baseline"]["valid_ratio"], **flags,
        }
        for w in res["windows"]:
            row[f"z_offline_{w['window'][0]:g}_{w['window'][1]:g}"] = w["z"]
        round_rows.append(row)

    fields = sorted({k for row in round_rows for k in row}, key=lambda k: (k != "round_id", k))
    export.write_csv(out / "theta_alpha_epochs.csv", export.EPOCH_FIELDS, epoch_rows)
    export.write_csv(out / "rounds_offline.csv", fields, round_rows)
    report = {
        "script": SCRIPT.name, "script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
        "eeg_config": cfg, "rounds": len(round_rows), "raw_modified": False,
        "note": "离线重算只读原始帧；在线值仅为近似，主分析以本输出为准。",
    }
    export.write_json(out / "offline_report.json", report)
    return {"output_dir": str(out), **report}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    print(json.dumps(analyze_folder(argv[1]), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
